# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import dataclasses
import math
import sys
import numpy as np
import warp as wp
from . import aot
from .config import SPEED_OF_LIGHT_MPS, ToFSensorConfig
from .hardware import DEFAULT_HARDWARE_PROFILE, HardwareProfile
wp.set_module_options({'enable_backward': False})
_TWO_PI = wp.constant(6.283185307179586)
FLAG_INPUT = wp.constant(1)
FLAG_SATURATED = wp.constant(2)
FLAG_LOW_AMPLITUDE = wp.constant(4)
FLAG_WRAPPING = wp.constant(8)
FLAG_MPI = wp.constant(16)
FLAG_FLYING_PIXEL = wp.constant(32)
_FLAGS_BEFORE_FILTER = wp.constant(1 | 2 | 4)
_FLAGS_RAW_INVALID = wp.constant(1 | 2)
_ADC_HALF_RANGE = float(1 << ToFSensorConfig.adc_bits - 1)

def _default_saturation_fraction() -> float:
    return (_ADC_HALF_RANGE - 1.0) / _ADC_HALF_RANGE
_NOISE_READ_DU2 = 0.5 * ToFSensorConfig.read_noise_level ** 2
_NOISE_SHOT_DU = 0.5 * ToFSensorConfig.shot_noise_level ** 2
MAX_FILTER_LEVELS = 4
_DEFAULT_FREQS = (ToFSensorConfig.mod_freq_0_hz, ToFSensorConfig.mod_freq_1_hz)

@dataclasses.dataclass
class PostProcessParams:
    bypass: bool = False
    zero_invalid: bool = True
    saturation_fraction: float = _default_saturation_fraction()
    temporal_alpha: float = 0.4
    temporal_reset_sigma: float = 3.0
    min_amplitude: float = 2.3
    filter_levels: int = 2
    filter_sigma_phase: float = 2.0
    filter_sigma_amplitude: float = 1.0
    wrapping_min_reflectivity: float = 0.0
    mpi_amplitude_check: bool = False
    mpi_distance_check: bool = False
    mpi_amplitude_tolerance: float = 0.3
    mpi_distance_tolerance: float = 0.1
    mpi_distance_sigma: float = 3.0
    flying_pixel_angle: float = 0.15
    flying_pixel_min_neighbors: int = 3
    flying_pixel_min_step: float = 0.02

@wp.func
def _wrap(x: float, period: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def _crt_depth(phi0: float, phi1: float, l_fine: float, m_beat: float, crt_sign: float, r_beat: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def _phasor_var(amp: float, noise_read: float, noise_shot: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def _phase_var(amp: float, noise_read: float, noise_shot: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def _relative_angle(ar: float, ai: float, br: float, bi: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def _b_spline_weight(offset: int) -> float:
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_ingest(depth: wp.array2d(dtype=wp.float32), amp0: wp.array2d(dtype=wp.float32), amp1: wp.array2d(dtype=wp.float32), phase0: wp.array2d(dtype=wp.float32), phase1: wp.array2d(dtype=wp.float32), have_phase: int, r0: float, r1: float, sample_limit: float, z_out: wp.array2d(dtype=wp.vec4), flags_out: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_temporal(z_io: wp.array2d(dtype=wp.vec4), history: wp.array2d(dtype=wp.vec4), flags: wp.array2d(dtype=wp.int32), alpha: float, gate2: float, innovation_scale: float, noise_read: float, noise_shot: float, has_history: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_amplitude(z: wp.array2d(dtype=wp.vec4), flags: wp.array2d(dtype=wp.int32), amp_out: wp.array2d(dtype=wp.vec2), min_amplitude: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_atrous(z_in: wp.array2d(dtype=wp.vec4), amp: wp.array2d(dtype=wp.vec2), flags: wp.array2d(dtype=wp.int32), z_out: wp.array2d(dtype=wp.vec4), step: int, inv_sigma_phase2: float, inv_sigma_amp2: float, noise_read: float, noise_shot: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_reconstruct(z: wp.array2d(dtype=wp.vec4), amp: wp.array2d(dtype=wp.vec2), flags: wp.array2d(dtype=wp.int32), depth_out: wp.array2d(dtype=wp.float32), r0: float, r1: float, l_fine: float, m_beat: float, crt_sign: float, r_beat: float, single: int, inv_exposure_ms: float, min_reflectivity: float, mpi_amplitude_check: int, mpi_amplitude_tolerance: float, mpi_distance_check: int, mpi_distance_tolerance: float, mpi_distance_sigma: float, noise_read: float, noise_shot: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_flying_pixel(depth: wp.array2d(dtype=wp.float32), flags_in: wp.array2d(dtype=wp.int32), flags_out: wp.array2d(dtype=wp.int32), tolerance_per_m: float, min_step: float, min_neighbors: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_input_flags(depth: wp.array2d(dtype=wp.float32), flags_out: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_finalize(depth_io: wp.array2d(dtype=wp.float32), flags: wp.array2d(dtype=wp.int32), valid_out: wp.array2d(dtype=wp.uint8), zero_invalid: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def _k_project_z(depth_io: wp.array2d(dtype=wp.float32), ray_z: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

def _pixel_pitch_rad(width: int) -> float:
    hw = DEFAULT_HARDWARE_PROFILE
    return hw.image_size[0] / (hw.fx * width)

def _ray_z_factors(camera: HardwareProfile, height: int, width: int):
    sx, sy = (camera.image_size[0] / width, camera.image_size[1] / height)
    xd, yd = np.meshgrid(((np.arange(width) + 0.5) * sx - camera.cx) / camera.fx, ((np.arange(height) + 0.5) * sy - camera.cy) / camera.fy)
    x, y = (xd, yd)
    for _ in range(24):
        r2 = x * x + y * y
        radial = (1.0 + camera.k1 * r2 + camera.k2 * r2 * r2 + camera.k3 * r2 * r2 * r2) / (1.0 + camera.k4 * r2 + camera.k5 * r2 * r2 + camera.k6 * r2 * r2 * r2)
        dx = 2.0 * camera.p1 * x * y + camera.p2 * (r2 + 2.0 * x * x)
        dy = camera.p1 * (r2 + 2.0 * y * y) + 2.0 * camera.p2 * x * y
        x, y = ((xd - dx) / radial, (yd - dy) / radial)
    return (1.0 / np.sqrt(1.0 + x * x + y * y)).astype(np.float32)

def _validate(params: PostProcessParams) -> None:
    if not 0.0 <= float(params.temporal_alpha) <= 1.0:
        raise ValueError('temporal_alpha must be finite and in [0, 1]')
    if not 0.0 <= float(params.temporal_reset_sigma) < math.inf:
        raise ValueError('temporal_reset_sigma must be finite and >= 0')
    if not 0 <= int(params.filter_levels) <= MAX_FILTER_LEVELS:
        raise ValueError(f'filter_levels must be in [0, {MAX_FILTER_LEVELS}]')

class PostProcessor:

    def __init__(self, camera: HardwareProfile | None=None) -> None:
        self._camera = camera
        self._ray_z: wp.array | None = None
        self._shape: tuple[int, int] | None = None
        self._device_str = ''
        self._history_ready = False
        self._history_key = None
        self._flags: wp.array | None = None

    def reset_temporal(self) -> None:
        self._history_ready = False

    @property
    def flags(self) -> wp.array | None:
        return self._flags

    def _ensure(self, h: int, w: int, device) -> None:
        if ((h, w), str(device)) == (self._shape, self._device_str):
            return
        aot.ensure_loaded(sys.modules[__name__], device)
        self._shape, self._device_str = ((h, w), str(device))
        zeros = lambda dtype: wp.zeros((h, w), dtype=dtype, device=device)
        self._z = [zeros(wp.vec4), zeros(wp.vec4)]
        self._history = zeros(wp.vec4)
        self._amp = zeros(wp.vec2)
        self._flags = zeros(wp.int32)
        self._flags_tmp = zeros(wp.int32)
        self._depth = zeros(wp.float32)
        self._valid = zeros(wp.uint8)
        if self._camera is not None:
            self._ray_z = wp.array(_ray_z_factors(self._camera, h, w), dtype=wp.float32, device=device)
        self.reset_temporal()

    def _project_z(self, h: int, w: int, device) -> None:
        if self._ray_z is not None:
            wp.launch(_k_project_z, dim=(h, w), inputs=[self._depth, self._ray_z], device=device)

    def process(self, depth: wp.array, amplitude: wp.array, params: PostProcessParams, *, freqs: tuple[float, float] | None=None, amp1: wp.array | None=None, amp2: wp.array | None=None, phase0: wp.array | None=None, phase1: wp.array | None=None, exposure_s: float | None=None) -> tuple[wp.array, wp.array]:
        _validate(params)
        alpha = float(params.temporal_alpha)
        reset_sigma = float(params.temporal_reset_sigma)
        h, w = (depth.shape[0], depth.shape[1])
        device = depth.device
        self._ensure(h, w, device)
        f0, f1 = (float(f) for f in (freqs if freqs is not None else _DEFAULT_FREQS))
        key = (dataclasses.astuple(params), f0, f1)
        if key != self._history_key:
            self._history_key = key
            self.reset_temporal()
        if params.bypass:
            self.reset_temporal()
            wp.copy(self._depth, depth)
            wp.launch(_k_input_flags, dim=(h, w), inputs=[depth, self._flags], device=device)
            wp.launch(_k_finalize, dim=(h, w), inputs=[self._depth, self._flags, self._valid, 0], device=device)
            self._project_z(h, w, device)
            return (self._depth, self._valid)
        single = f1 <= 0.0
        r0 = SPEED_OF_LIGHT_MPS / (2.0 * f0)
        if single:
            r1 = r0
            crt = [r0, 1.0, 1.0, r0]
            amp2 = amp1
            phase1 = phase0
        else:
            r1 = SPEED_OF_LIGHT_MPS / (2.0 * f1)
            crt = [SPEED_OF_LIGHT_MPS / (2.0 * (f0 + f1)), (f0 + f1) / abs(f0 - f1), math.copysign(1.0, f0 - f1), SPEED_OF_LIGHT_MPS / (2.0 * abs(f0 - f1))]
        have_phase = phase0 is not None and phase1 is not None
        z, z_other = self._z
        wp.launch(_k_ingest, dim=(h, w), inputs=[depth, amp1 if amp1 is not None else amplitude, amp2 if amp2 is not None else amplitude, phase0 if have_phase else depth, phase1 if have_phase else depth, int(have_phase), r0, r1, max(float(params.saturation_fraction), 0.0) * _ADC_HALF_RANGE, z, self._flags], device=device)
        if 0.0 < alpha < 1.0 and reset_sigma > 0.0:
            wp.launch(_k_temporal, dim=(h, w), inputs=[z, self._history, self._flags, alpha, reset_sigma * reset_sigma, 2.0 / (2.0 - alpha), _NOISE_READ_DU2, _NOISE_SHOT_DU, int(self._history_ready)], device=device)
            self._history_ready = True
        else:
            self.reset_temporal()
        wp.launch(_k_amplitude, dim=(h, w), inputs=[z, self._flags, self._amp, float(params.min_amplitude)], device=device)
        sigma_phase = float(params.filter_sigma_phase)
        sigma_amp = float(params.filter_sigma_amplitude)
        if sigma_phase > 0.0 and sigma_amp > 0.0:
            for level in range(int(params.filter_levels)):
                wp.launch(_k_atrous, dim=(h, w), inputs=[z, self._amp, self._flags, z_other, 1 << level, 1.0 / (sigma_phase * sigma_phase), 1.0 / (sigma_amp * sigma_amp), _NOISE_READ_DU2, _NOISE_SHOT_DU], device=device)
                z, z_other = (z_other, z)
        exposure_ms = float(exposure_s) * 1000.0 if exposure_s else 0.0
        wp.launch(_k_reconstruct, dim=(h, w), inputs=[z, self._amp, self._flags, self._depth, r0, r1, *crt, int(single), 1.0 / exposure_ms if exposure_ms > 0.0 else 0.0, float(params.wrapping_min_reflectivity), int(params.mpi_amplitude_check), float(params.mpi_amplitude_tolerance), int(params.mpi_distance_check), float(params.mpi_distance_tolerance), float(params.mpi_distance_sigma), _NOISE_READ_DU2, _NOISE_SHOT_DU], device=device)
        min_neighbors = min(4, max(0, int(params.flying_pixel_min_neighbors)))
        if min_neighbors > 0:
            limit = min(max(float(params.flying_pixel_angle), 1e-06), 0.5 * math.pi - 1e-06)
            wp.launch(_k_flying_pixel, dim=(h, w), inputs=[self._depth, self._flags, self._flags_tmp, _pixel_pitch_rad(w) / math.tan(limit), max(float(params.flying_pixel_min_step), 0.0), min_neighbors], device=device)
            self._flags, self._flags_tmp = (self._flags_tmp, self._flags)
        wp.launch(_k_finalize, dim=(h, w), inputs=[self._depth, self._flags, self._valid, int(params.zero_invalid)], device=device)
        self._project_z(h, w, device)
        return (self._depth, self._valid)
_default_processors: dict[tuple[int, int, str], PostProcessor] = {}

def process(depth: wp.array, amplitude: wp.array, params: PostProcessParams, **kwargs) -> tuple[wp.array, wp.array]:
    key = (depth.shape[0], depth.shape[1], str(depth.device))
    proc = _default_processors.get(key)
    if proc is None:
        proc = _default_processors[key] = PostProcessor()
    proc.reset_temporal()
    return proc.process(depth, amplitude, params, **kwargs)
