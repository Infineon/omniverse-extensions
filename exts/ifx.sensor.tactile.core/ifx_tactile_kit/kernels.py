# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Warp kernels of the sensor test scene."""

from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def apply_pad_frame_forces(
    bodies: wp.array(dtype=wp.int32),
    forces: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    shape_body: wp.array(dtype=wp.int32),
    pad: int,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Add the forces ``(shear x, shear y, push into the pad)`` [N], given in the pad frame, to the bodies."""
    i = wp.tid()
    body = bodies[i]
    if body < 0:
        return
    rotation = wp.quat_identity()
    pad_body = shape_body[pad]
    if pad_body >= 0:
        rotation = wp.transform_get_rotation(body_q[pad_body])
    f = forces[i]
    world_force = wp.quat_rotate(rotation, wp.vec3(f[0], f[1], -f[2]))
    body_f[body] = body_f[body] + wp.spatial_vector(world_force, wp.vec3(0.0, 0.0, 0.0))
