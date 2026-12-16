# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Infineon iToF camera simulation for Isaac Sim.

Spawns any number of independent simulated indirect Time-of-Flight cameras into
a live scene. Each renders a composite and an ambient view of the stage every
frame and runs the full sensor model -- dual-frequency demodulation, optical
PSF, shot/read noise, ADC quantization and CRT phase unwrapping -- on the GPU
in Warp.

Because every camera's illuminator lights the whole stage, several RTX-mode
cameras in one scene see each other's light as extra ambient (incoherent)
illumination. Correlated interference between cameras on the same modulation
frequency is not modelled.
"""

from itof_core import ITofPipeline, ToFSensorConfig, USE_CASES, UseCase

from .sensors import SensorManager, ToFSensor

__all__ = [
    "Extension",
    "ITofPipeline",
    "SensorManager",
    "ToFSensor",
    "ToFSensorConfig",
    "USE_CASES",
    "UseCase",
]

try:
    from .extension import Extension as Extension  # noqa: F401
except ImportError:
    # Outside Kit the omni.* UI modules do not exist.
    Extension = None  # type: ignore[assignment]
