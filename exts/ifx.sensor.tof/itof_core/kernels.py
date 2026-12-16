# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import warp as wp
wp.set_module_options({'enable_backward': False})
TWO_PI = wp.constant(6.283185307179586)
HALF_PI = wp.constant(1.5707963267948966)
PI = wp.constant(3.141592653589793)
WAVEFORM_COSINE = wp.constant(0)
WAVEFORM_TRIANGLE = wp.constant(1)
WAVEFORM_TRAPEZOID = wp.constant(2)

@wp.func
def fmod_pos(x: float, y: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def correlate(phi: float, waveform: int, rise: float) -> float:
    _precompiled_binary_not_loaded()

@wp.kernel
def prep_amplitude_pedestal(hdr_composite: wp.array3d(dtype=wp.float16), hdr_ambient: wp.array3d(dtype=wp.float16), amplitude: wp.array2d(dtype=wp.float32), pedestal: wp.array2d(dtype=wp.float32), gain: float, demod_contrast: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def compute_phasor(amplitude: wp.array2d(dtype=wp.float32), depth: wp.array2d(dtype=wp.float32), out_i: wp.array2d(dtype=wp.float32), out_q: wp.array2d(dtype=wp.float32), r_max: float, waveform: int, trapezoid_rise: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def blur_rows(src: wp.array2d(dtype=wp.float32), dst: wp.array2d(dtype=wp.float32), weights: wp.array(dtype=wp.float32), radius: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def blur_cols(src: wp.array2d(dtype=wp.float32), dst: wp.array2d(dtype=wp.float32), weights: wp.array(dtype=wp.float32), radius: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def box_downsample(src: wp.array2d(dtype=wp.float32), dst: wp.array2d(dtype=wp.float32), ss: int):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.func
def adc_code(ac: float, pedestal: float, code_max: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def stray_amplitude(i: int, j: int, dc: float, grad_x: float, grad_y: float, origin_x: float, origin_y: float, px_x: float, px_y: float) -> float:
    _precompiled_binary_not_loaded()

@wp.kernel
def taps_to_iq(pedestal: wp.array2d(dtype=wp.float32), phasor_i: wp.array2d(dtype=wp.float32), phasor_q: wp.array2d(dtype=wp.float32), i_out: wp.array2d(dtype=wp.float32), q_out: wp.array2d(dtype=wp.float32), shot_noise_level: float, read_noise_level: float, seed: int, adc_code_max: float, adc_pedestal: float, noise_scale: float, stray_dc: float, stray_grad_x: float, stray_grad_y: float, stray_origin_x: float, stray_origin_y: float, stray_px_x: float, stray_px_y: float, stray_pedestal_per_amp: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.func
def upscale_source_row(r: int, j: int, raw_h: int) -> int:
    _precompiled_binary_not_loaded()

@wp.kernel
def upscale_rows_iq(i_in: wp.array2d(dtype=wp.float32), q_in: wp.array2d(dtype=wp.float32), i_out: wp.array2d(dtype=wp.float32), q_out: wp.array2d(dtype=wp.float32)):
    r, c = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def upscale_rows(src: wp.array2d(dtype=wp.float32), dst: wp.array2d(dtype=wp.float32)):
    r, c = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def amplitude_from_iq(i_in: wp.array2d(dtype=wp.float32), q_in: wp.array2d(dtype=wp.float32), out: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def peak_tap_deviation(i_in: wp.array2d(dtype=wp.float32), q_in: wp.array2d(dtype=wp.float32), cos_off: float, sin_off: float, out: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def mean_of_two(a: wp.array2d(dtype=wp.float32), b: wp.array2d(dtype=wp.float32), out: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()
CRT_UNWRAP_PAIRS = False

@wp.kernel
def crt_unwrap(i0: wp.array2d(dtype=wp.float32), q0: wp.array2d(dtype=wp.float32), i1: wp.array2d(dtype=wp.float32), q1: wp.array2d(dtype=wp.float32), depth_out: wp.array2d(dtype=wp.float32), phase0_out: wp.array2d(dtype=wp.float32), phase1_out: wp.array2d(dtype=wp.float32), l_fine: float, m_beat: float, crt_sign: float, r_beat: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def single_freq_depth(i0: wp.array2d(dtype=wp.float32), q0: wp.array2d(dtype=wp.float32), depth_out: wp.array2d(dtype=wp.float32), phase0_out: wp.array2d(dtype=wp.float32), phase1_out: wp.array2d(dtype=wp.float32), r_max: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def crt_unwrap_pairs(i0: wp.array2d(dtype=wp.float32), q0: wp.array2d(dtype=wp.float32), i1: wp.array2d(dtype=wp.float32), q1: wp.array2d(dtype=wp.float32), depth_out: wp.array2d(dtype=wp.float32), phase0_out: wp.array2d(dtype=wp.float32), phase1_out: wp.array2d(dtype=wp.float32), l_fine: float, m_beat: float, crt_sign: float, r_beat: float):
    row, col = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def apply_depth_error_lut(depth_io: wp.array2d(dtype=wp.float32), lut_distance: wp.array(dtype=wp.float32), lut_error: wp.array(dtype=wp.float32)):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def bt709_grayscale(hdr: wp.array3d(dtype=wp.float16), out: wp.array2d(dtype=wp.float32), gain: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def add_offset_2d(field: wp.array2d(dtype=wp.float32), offset: wp.float32):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def scale_2d(src: wp.array2d(dtype=wp.float32), dst: wp.array2d(dtype=wp.float32), gain: float):
    i, j = wp.tid()
    _precompiled_binary_not_loaded()
