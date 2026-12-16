# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import warp as wp
wp.set_module_options({'enable_backward': False})
MJ_MINVAL = wp.constant(2.220446049250313e-16)
MJ_MINIMP = wp.constant(0.0001)
MJ_MAXIMP = wp.constant(0.9999)
HYDROELASTIC_FLAG = wp.constant(1 << 4)
GENERATION_UNSET = wp.constant(-1)
vec5 = wp.types.vector(length=5, dtype=wp.float32)

@wp.func
def contact_invweight(contact: int, contact_geom: wp.array(dtype=wp.vec2i), contact_world: wp.array(dtype=wp.int32), geom_body: wp.array(dtype=wp.int32), body_invweight0: wp.array2d(dtype=wp.vec2)) -> float:
    _precompiled_binary_not_loaded()

@wp.kernel
def classify_and_set_reference(newton_count: wp.array(dtype=wp.int32), shape0: wp.array(dtype=wp.int32), shape1: wp.array(dtype=wp.int32), shape_flags: wp.array(dtype=wp.int32), shape_margin: wp.array(dtype=wp.float32), stiffness: wp.array(dtype=wp.float32), damping: wp.array(dtype=wp.float32), tid_to_cid: wp.array(dtype=wp.int32), nacon: wp.array(dtype=wp.int32), generation: wp.array(dtype=wp.int32), last_generation: wp.array(dtype=wp.int32), timestep: wp.array(dtype=wp.float32), impratio_invsqrt: wp.array(dtype=wp.float32), elliptic: bool, contact_dist: wp.array(dtype=wp.float32), contact_dim: wp.array(dtype=wp.int32), contact_friction: wp.array(dtype=vec5), contact_geom: wp.array(dtype=wp.vec2i), contact_world: wp.array(dtype=wp.int32), geom_body: wp.array(dtype=wp.int32), body_invweight0: wp.array2d(dtype=wp.vec2), pressure: wp.array(dtype=wp.bool), contact_solref: wp.array(dtype=wp.vec2), contact_solimp: wp.array(dtype=vec5)):
    _tid0 = wp.tid()
    _precompiled_binary_not_loaded()

@wp.kernel
def remember_generation(generation: wp.array(dtype=wp.int32), last_generation: wp.array(dtype=wp.int32)):
    _precompiled_binary_not_loaded()

@wp.kernel
def apply_compliance(newton_count: wp.array(dtype=wp.int32), pressure: wp.array(dtype=wp.bool), stiffness: wp.array(dtype=wp.float32), damping: wp.array(dtype=wp.float32), tid_to_cid: wp.array(dtype=wp.int32), nacon: wp.array(dtype=wp.int32), timestep: wp.array(dtype=wp.float32), elliptic: bool, refsafe: bool, contact_dim: wp.array(dtype=wp.int32), contact_world: wp.array(dtype=wp.int32), contact_address: wp.array2d(dtype=wp.int32), contact_dist: wp.array(dtype=wp.float32), contact_margin: wp.array(dtype=wp.float32), contact_geom: wp.array(dtype=wp.vec2i), geom_body: wp.array(dtype=wp.int32), body_invweight0: wp.array2d(dtype=wp.vec2), nefc: wp.array(dtype=wp.int32), efc_vel: wp.array2d(dtype=wp.float32), efc_d: wp.array2d(dtype=wp.float32), efc_aref: wp.array2d(dtype=wp.float32)):
    _tid0 = wp.tid()
    _precompiled_binary_not_loaded()
