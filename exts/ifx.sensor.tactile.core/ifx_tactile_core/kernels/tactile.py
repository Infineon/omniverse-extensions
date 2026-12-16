# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import warp as wp
wp.set_module_options({'enable_backward': False})
SPREAD_RADIUS = wp.constant(3)

@wp.func
def pad_transform(body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=wp.int32), shape_transform: wp.array(dtype=wp.transform), pad: int) -> wp.transform:
    _precompiled_binary_not_loaded()

@wp.func
def contact_face(i: int, face_count: wp.array(dtype=wp.int32), max_faces: int, vertices: wp.array(dtype=wp.vec3), depth: wp.array(dtype=wp.float32), shape_pair: wp.array(dtype=wp.vec2i), shape_kh: wp.array(dtype=wp.float32), body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=wp.int32), shape_transform: wp.array(dtype=wp.transform), shape_sensor: wp.array(dtype=wp.int32)):
    _precompiled_binary_not_loaded()

@wp.kernel
def splat_contact_surface(face_count: wp.array(dtype=wp.int32), max_faces: int, vertices: wp.array(dtype=wp.vec3), depth: wp.array(dtype=wp.float32), shape_pair: wp.array(dtype=wp.vec2i), shape_kh: wp.array(dtype=wp.float32), body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=wp.int32), shape_transform: wp.array(dtype=wp.transform), shape_sensor: wp.array(dtype=wp.int32), x_min: float, y_max: float, cell_size: float, spread: float, force: wp.array3d(dtype=wp.vec3), field_force: wp.array(dtype=wp.vec3)):
    _precompiled_binary_not_loaded()

@wp.kernel
def accumulate_solver_force(contact_count: wp.array(dtype=wp.int32), contact_shape0: wp.array(dtype=wp.int32), contact_shape1: wp.array(dtype=wp.int32), contact_force: wp.array(dtype=wp.spatial_vector), body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=wp.int32), shape_transform: wp.array(dtype=wp.transform), shape_sensor: wp.array(dtype=wp.int32), total: wp.array(dtype=wp.vec3)):
    _tid0 = wp.tid()
    _precompiled_binary_not_loaded()

@wp.func
def quadrant_load(dx: float, dy: float, depth: float) -> float:
    _precompiled_binary_not_loaded()

@wp.func
def rectangle_load(point: wp.vec2, lower: wp.vec2, upper: wp.vec2, depth: float) -> float:
    _precompiled_binary_not_loaded()

@wp.kernel
def transfer_to_taxels(face_count: wp.array(dtype=wp.int32), max_faces: int, vertices: wp.array(dtype=wp.vec3), depth: wp.array(dtype=wp.float32), shape_pair: wp.array(dtype=wp.vec2i), shape_kh: wp.array(dtype=wp.float32), body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=wp.int32), shape_transform: wp.array(dtype=wp.transform), shape_sensor: wp.array(dtype=wp.int32), taxel_lower: wp.array(dtype=wp.vec2), taxel_upper: wp.array(dtype=wp.vec2), sensing_depth: float, taxel_load: wp.array2d(dtype=wp.float32)):
    _precompiled_binary_not_loaded()

@wp.kernel
def point_load_shares(points: wp.array(dtype=wp.vec2), weights: wp.array(dtype=wp.float32), taxel_lower: wp.array(dtype=wp.vec2), taxel_upper: wp.array(dtype=wp.vec2), sensing_depth: float, shares: wp.array(dtype=wp.float32)):
    _tid0 = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def capacitive_readout(taxel_load: wp.array2d(dtype=wp.float32), cell_area: float, dielectric_modulus: float, max_strain: float, creep_fraction: wp.array(dtype=wp.float32), creep_decay: wp.array(dtype=wp.float32), base_capacitance: float, counts_per_farad: float, full_scale: int, noise: float, filter_coefficient: float, seed: wp.array(dtype=wp.int32), phase: wp.array(dtype=wp.int32), creep_state: wp.array3d(dtype=wp.float32), capacitance: wp.array2d(dtype=wp.float32), counts: wp.array2d(dtype=wp.int32), filtered: wp.array2d(dtype=wp.float32)):
    _tid0, _tid1 = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def advance_scan(steps_per_scan: int, seed: wp.array(dtype=wp.int32), phase: wp.array(dtype=wp.int32)):
    _precompiled_binary_not_loaded()
