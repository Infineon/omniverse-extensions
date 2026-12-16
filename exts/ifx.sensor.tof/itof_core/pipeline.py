# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import math
import numpy as np
import warp as wp
from . import aot
from . import kernels as K
from .config import STRAY_LIGHT_REF_EXPOSURE_S, ToFSensorConfig
from .hardware import DEFAULT_HARDWARE_PROFILE
_WAVEFORM_IDS = {'cosine': 0, 'triangle': 1, 'trapezoid': 2}
_GAUSSIAN_TRUNCATE = 4.0

def _gaussian_weights(sigma: float) -> np.ndarray:
    radius = int(_GAUSSIAN_TRUNCATE * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)

class ITofPipeline:

    def __init__(self, config: ToFSensorConfig, device: str='cuda:0', seed: int=0, transient: bool=False) -> None:
        aot.ensure_loaded(K, device)
        self.config = config
        self.device = device
        self.transient = transient
        self._seed = seed
        self._graph = None
        w, h = (config.width, config.height)
        h_raw = config.raw_height
        ws, hs = config.ss_resolution
        binning = config.row_binning
        f32 = wp.float32
        alloc_ss = lambda: wp.zeros((hs, ws), dtype=f32, device=device)
        alloc = lambda: wp.zeros((h, w), dtype=f32, device=device)
        alloc_raw = lambda: wp.zeros((h_raw, w), dtype=f32, device=device)
        self.hdr_composite = None
        self.hdr_ambient = None
        self.taps_i = None
        self.taps_q = None
        self.pedestal_in = None
        if transient:
            self.taps_i = [alloc_ss(), alloc_ss()]
            self.taps_q = [alloc_ss(), alloc_ss()]
            self.pedestal_in = alloc_ss()
        else:
            self.hdr_composite = wp.zeros((hs, ws, 4), dtype=wp.float16, device=device)
            self.hdr_ambient = wp.zeros((hs, ws, 4), dtype=wp.float16, device=device)
        self.depth = alloc_ss()
        self._amplitude_ss = alloc_ss()
        self._pedestal_ss = alloc_ss()
        self._phasor_i_ss = alloc_ss()
        self._phasor_q_ss = alloc_ss()
        self._blur_ss = alloc_ss()
        self._phasor_i = alloc_raw()
        self._phasor_q = alloc_raw()
        self._pedestal_native = alloc_raw()
        self._i_raw = alloc_raw() if binning else None
        self._q_raw = alloc_raw() if binning else None
        self._gray_raw = alloc_raw() if binning else None
        self._i = [alloc(), alloc()]
        self._q = [alloc(), alloc()]
        self._amp_per_freq = [alloc(), alloc()]
        self.depth_itof = alloc()
        self.amplitude = alloc()
        self.grayscale = alloc()
        self.phase = [alloc(), alloc()]
        if config.psf_sigma > 0.0:
            weights = _gaussian_weights(config.psf_sigma_ss)
            self._psf_weights = wp.array(weights, dtype=f32, device=device)
            self._psf_radius = (len(weights) - 1) // 2
            weights = _gaussian_weights(config.psf_sigma_ss_rows)
            self._psf_weights_v = wp.array(weights, dtype=f32, device=device)
            self._psf_radius_v = (len(weights) - 1) // 2
        else:
            self._psf_weights = None
            self._psf_radius = 0
            self._psf_weights_v = None
            self._psf_radius_v = 0
        self._lut_distance = None
        self._lut_error = None
        if config.depth_error_lut:
            from .depth_lut import load_depth_error_lut
            dist, err = load_depth_error_lut(config.depth_error_lut)
            self._lut_distance = wp.array(dist, dtype=f32, device=device)
            self._lut_error = wp.array(err, dtype=f32, device=device)
        self._ss_dim = (hs, ws)
        self._dim = (h, w)
        self._dim_raw = (h_raw, w)
        self._waveform = _WAVEFORM_IDS[config.waveform]
        self._ae_exposure_s: float | None = None
        self._ae_map = None
        self.frame_exposure_s = config.depth_exp_s
        self.ae_metric = float('nan')

    def _record(self, frame_index: int) -> None:
        cfg = self.config
        ss = cfg.supersample
        if self.transient:
            self._filter(self.pedestal_in, self._pedestal_ss, self._pedestal_native, ss)
            photons = cfg.lum_to_photon * self.exposure_s
            wp.launch(K.scale_2d, dim=self._dim_raw, inputs=[self._pedestal_native, self._gray_raw_or_out, 2.0 / photons if photons > 0.0 else 0.0], device=self.device)
            self._upscale_grayscale()
        else:
            self._record_hdr_front(ss)
        r_max = cfg.r_max
        adc_code_max = float(cfg.adc_code_max)
        stray = self._stray_args()
        for group in range(cfg.n_freq):
            if self.transient:
                self._filter(self.taps_i[group], self._phasor_i_ss, self._phasor_i, ss)
                self._filter(self.taps_q[group], self._phasor_q_ss, self._phasor_q, ss)
            else:
                wp.launch(K.compute_phasor, dim=self._ss_dim, inputs=[self._amplitude_ss, self.depth, self._phasor_i_ss, self._phasor_q_ss, r_max[group], self._waveform, cfg.trapezoid_rise], device=self.device)
                self._blur(self._phasor_i_ss)
                self._blur(self._phasor_q_ss)
                self._downsample(self._phasor_i_ss, self._phasor_i, ss)
                self._downsample(self._phasor_q_ss, self._phasor_q, ss)
            binning = cfg.row_binning
            i_dst = self._i_raw if binning else self._i[group]
            q_dst = self._q_raw if binning else self._q[group]
            wp.launch(K.taps_to_iq, dim=self._dim_raw, inputs=[self._pedestal_native, self._phasor_i, self._phasor_q, i_dst, q_dst, cfg.shot_noise_level, cfg.read_noise_level, self._seed + frame_index * 1013 + group + 1, adc_code_max, float(cfg.adc_pedestal), math.sqrt(2.0) if binning else 1.0, *stray], device=self.device)
            if binning:
                wp.launch(K.upscale_rows_iq, dim=self._dim, inputs=[self._i_raw, self._q_raw, self._i[group], self._q[group]], device=self.device)
            wp.launch(K.amplitude_from_iq, dim=self._dim, inputs=[self._i[group], self._q[group], self._amp_per_freq[group]], device=self.device)
        amp_a = self._amp_per_freq[0]
        amp_b = self._amp_per_freq[cfg.n_freq - 1]
        wp.launch(K.mean_of_two, dim=self._dim, inputs=[amp_a, amp_b, self.amplitude], device=self.device)
        if cfg.single_frequency:
            wp.launch(K.single_freq_depth, dim=self._dim, inputs=[self._i[0], self._q[0], self.depth_itof, self.phase[0], self.phase[1], r_max[0]], device=self.device)
        else:
            self._launch_crt_unwrap()
        if self._lut_distance is not None:
            wp.launch(K.apply_depth_error_lut, dim=self._dim, inputs=[self.depth_itof, self._lut_distance, self._lut_error], device=self.device)

    def _stray_args(self) -> tuple[float, ...]:
        cfg = self.config
        if not cfg.stray_light_enabled:
            return (0.0,) * 8
        hw = DEFAULT_HARDWARE_PROFILE
        gain = cfg.stray_light_scale * self.exposure_s / STRAY_LIGHT_REF_EXPOSURE_S
        return (gain * cfg.stray_light_dc, gain * cfg.stray_light_grad_x / hw.fx, gain * cfg.stray_light_grad_y / hw.fy, hw.cx, hw.cy, hw.image_size[0] / cfg.width, cfg.row_factor * hw.image_size[1] / cfg.height, 1.0 / cfg.demod_contrast if cfg.demod_contrast > 0.0 else 0.0)

    def _launch_crt_unwrap(self) -> None:
        cfg = self.config
        if K.CRT_UNWRAP_PAIRS:
            beat_integer = round(cfg.m_beat)
            if beat_integer < 3 or beat_integer % 2 != 1 or abs(cfg.m_beat - beat_integer) > 1e-06:
                raise ValueError('Pair unwrapping requires odd integer m_beat >= 3')
        wp.launch(K.crt_unwrap_pairs if K.CRT_UNWRAP_PAIRS else K.crt_unwrap, dim=self._dim, inputs=[self._i[0], self._q[0], self._i[1], self._q[1], self.depth_itof, self.phase[0], self.phase[1], cfg.l_fine, cfg.m_beat, cfg.crt_sign, cfg.r_beat], device=self.device)

    def _record_hdr_front(self, ss: int) -> None:
        cfg = self.config
        wp.launch(K.bt709_grayscale, dim=self._ss_dim, inputs=[self.hdr_ambient, self._blur_ss, 1.0], device=self.device)
        self._downsample(self._blur_ss, self._gray_raw_or_out, ss)
        self._upscale_grayscale()
        wp.launch(K.prep_amplitude_pedestal, dim=self._ss_dim, inputs=[self.hdr_composite, self.hdr_ambient, self._amplitude_ss, self._pedestal_ss, cfg.lum_to_photon * self.exposure_s, cfg.demod_contrast], device=self.device)
        self._blur(self._pedestal_ss)
        self._downsample(self._pedestal_ss, self._pedestal_native, ss)

    def _filter(self, src: wp.array, scratch: wp.array, dst: wp.array, ss: int) -> None:
        if self._psf_weights is not None:
            self._blur_into(src, scratch)
            src = scratch
        self._downsample(src, dst, ss)

    def _blur(self, src: wp.array) -> None:
        self._blur_into(src, src)

    def _blur_into(self, src: wp.array, dst: wp.array) -> None:
        if self._psf_weights is None:
            return
        wp.launch(K.blur_rows, dim=self._ss_dim, inputs=[src, self._blur_ss, self._psf_weights, self._psf_radius], device=self.device)
        wp.launch(K.blur_cols, dim=self._ss_dim, inputs=[self._blur_ss, dst, self._psf_weights_v, self._psf_radius_v], device=self.device)

    def _downsample(self, src, dst, ss: int) -> None:
        wp.launch(K.box_downsample, dim=dst.shape, inputs=[src, dst, ss], device=self.device)

    @property
    def _gray_raw_or_out(self) -> wp.array:
        return self._gray_raw if self._gray_raw is not None else self.grayscale

    def _upscale_grayscale(self) -> None:
        if self._gray_raw is not None:
            wp.launch(K.upscale_rows, dim=self._dim, inputs=[self._gray_raw, self.grayscale], device=self.device)

    def run(self, frame_index: int=0, use_graph: bool=True) -> None:
        self.frame_exposure_s = self.exposure_s
        if not use_graph or not self.supports_graph:
            self._record(frame_index)
        else:
            if self._graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._record(frame_index)
                self._graph = capture.graph
            wp.capture_launch(self._graph)
        if self.config.auto_exposure:
            self._auto_expose()

    @property
    def exposure_s(self) -> float:
        cfg = self.config
        if not cfg.auto_exposure or self._ae_exposure_s is None:
            return cfg.depth_exp_s
        return min(self._ae_exposure_s, cfg.depth_exp_s)

    def reset_auto_exposure(self) -> None:
        if self._ae_exposure_s is not None:
            self._ae_exposure_s = None
            self._graph = None

    def _auto_expose(self) -> None:
        cfg = self.config
        if self._ae_map is None:
            self._ae_map = wp.zeros(self._dim, dtype=wp.float32, device=self.device)
        group = cfg.auto_exposure_group
        offset = cfg.auto_exposure_phase_offset_rad
        wp.launch(K.peak_tap_deviation, dim=self._dim, inputs=[self._i[group], self._q[group], math.cos(offset), math.sin(offset), self._ae_map], device=self.device)
        wp.synchronize_stream(wp.get_stream(self.device))
        values = self._ae_map.numpy()
        values = values[np.isfinite(values)]
        metric = float(np.quantile(values, cfg.auto_exposure_quantile)) if values.size else 0.0
        self.ae_metric = metric
        t = self.exposure_s
        wanted = t * cfg.auto_exposure_set_value / metric if metric > 0.0 else cfg.depth_exp_s
        new = min(max(wanted, cfg.auto_exposure_min_s), cfg.depth_exp_s)
        if new != t:
            self._ae_exposure_s = new
            self._graph = None

    @property
    def supports_graph(self) -> bool:
        return wp.get_device(self.device).is_cuda

    @property
    def noise_is_static(self) -> bool:
        return self.config.shot_noise_level > 0.0 or self.config.read_noise_level > 0.0

    def outputs(self) -> dict[str, wp.array]:
        return {'DepthIToF': self.depth_itof, 'Amplitude': self.amplitude, 'Amp1': self._amp_per_freq[0], 'Amp2': self._amp_per_freq[1], 'Grayscale': self.grayscale, 'Phase0': self.phase[0], 'Phase1': self.phase[1]}

    def to_output_grid(self, buffer: np.ndarray, reduce=np.mean) -> np.ndarray:
        s = self.config.supersample
        h, w = (buffer.shape[0] // s, buffer.shape[1] // s)
        blocks = buffer.reshape(h, s, w, s, *buffer.shape[2:])
        return np.repeat(reduce(blocks, axis=(1, 3)), self.config.row_factor, axis=0)

    def invalidate_graph(self) -> None:
        self._graph = None
        self._waveform = _WAVEFORM_IDS[self.config.waveform]
