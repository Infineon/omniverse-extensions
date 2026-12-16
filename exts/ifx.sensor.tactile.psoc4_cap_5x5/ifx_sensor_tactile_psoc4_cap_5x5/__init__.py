# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Infineon PSOC4-Cap-5x5 fingertip tactile sensor extension for Isaac Sim.

The sensor model and the shared scene, USD authoring and window come with ``ifx.sensor.tactile.core``
(:mod:`ifx_tactile_core`, :mod:`ifx_tactile_kit`); this package adds the sensor: its asset, taxels and readout
(:data:`PROFILE`), and the USD helpers for it.
"""

from ifx_tactile_kit import PhysicsSceneConfig, define_physics_scene, pad_path

from .extension import (
    FRANKA_OBJECTS,
    PROFILE,
    SENSOR_ASSET_PATH,
    Psoc4Cap5x5TactileSensorExtension,
    add_sensor,
    mount_sensor,
)

__all__ = [
    "FRANKA_OBJECTS",
    "PROFILE",
    "SENSOR_ASSET_PATH",
    "PhysicsSceneConfig",
    "Psoc4Cap5x5TactileSensorExtension",
    "add_sensor",
    "define_physics_scene",
    "mount_sensor",
    "pad_path",
]
