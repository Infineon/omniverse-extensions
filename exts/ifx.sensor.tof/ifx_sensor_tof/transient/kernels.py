# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import warp as wp
from itof_core.kernels import HALF_PI, PI, TWO_PI, correlate
wp.set_module_options({'enable_backward': False})
_UNDISTORT_ITERS = 24
_SURFACE_EPS = 0.0001
_RAD_TO_DEG = wp.constant(57.29577951308232)

@wp.struct
class CameraModel:
    pos: wp.vec3
    right: wp.vec3
    up: wp.vec3
    back: wp.vec3
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float
    k4: float
    k5: float
    k6: float
    p1: float
    p2: float
    supersample: float
    near: float
    far: float

@wp.struct
class RectEmitter:
    pos: wp.vec3
    right: wp.vec3
    up: wp.vec3
    axis: wp.vec3
    half_width: float
    half_height: float
    table: wp.array2d(dtype=wp.float32)
    v_step: float
    h_step: float

@wp.struct
class Modulation:
    r_max_0: float
    r_max_1: float
    waveform: int
    trapezoid_rise: float
    amp_gain: float
    ped_gain: float

@wp.func
def undistort(cam: CameraModel, xd: float, yd: float) -> wp.vec2:
    _precompiled_binary_not_loaded()

@wp.func
def primary_ray(cam: CameraModel, col: int, row: int) -> wp.vec3:
    _precompiled_binary_not_loaded()

@wp.func
def ies_gain(emitter: RectEmitter, to_target: wp.vec3) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def tangent_frame(normal: wp.vec3) -> wp.mat33:
    _precompiled_binary_not_loaded()

@wp.kernel
def trace_transient(mesh_id: wp.uint64, cam: CameraModel, emitter: RectEmitter, mod: Modulation, tri_material: wp.array(dtype=wp.int32), mat_diffuse: wp.array(dtype=wp.float32), mat_specular: wp.array(dtype=wp.float32), max_bounces: int, spp: int, light_samples: int, seed: int, depth_out: wp.array2d(dtype=wp.float32), pedestal_out: wp.array2d(dtype=wp.float32), i0_out: wp.array2d(dtype=wp.float32), q0_out: wp.array2d(dtype=wp.float32), i1_out: wp.array2d(dtype=wp.float32), q1_out: wp.array2d(dtype=wp.float32)):
    row, col = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def clear_transient(depth_out: wp.array2d(dtype=wp.float32), pedestal_out: wp.array2d(dtype=wp.float32), i0_out: wp.array2d(dtype=wp.float32), q0_out: wp.array2d(dtype=wp.float32), i1_out: wp.array2d(dtype=wp.float32), q1_out: wp.array2d(dtype=wp.float32)):
    row, col = wp.tid()
    _precompiled_binary_not_loaded()
