# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Kit side of the Infineon tactile sensor simulation.

A sensor extension describes its sensor with a :class:`SensorProfile` and opens a :class:`TactileSensorWindow` for it,
with the test scene (:mod:`.scenario`) and USD authoring (:mod:`.usd`). The sensor model itself is
:mod:`ifx_tactile_core`, which ships with this extension too (it changes Newton's contact response for the whole
stage).
"""

from .profile import SensorProfile
from .scenario import HydroelasticTactileScenario
from .usd import PhysicsSceneConfig, TestObjectConfig, add_sensor, define_physics_scene, mount_sensor, pad_path
from .window import TactileSensorWindow

__all__ = [
    "HydroelasticTactileScenario",
    "PhysicsSceneConfig",
    "SensorProfile",
    "TactileSensorWindow",
    "TestObjectConfig",
    "add_sensor",
    "define_physics_scene",
    "mount_sensor",
    "pad_path",
]
