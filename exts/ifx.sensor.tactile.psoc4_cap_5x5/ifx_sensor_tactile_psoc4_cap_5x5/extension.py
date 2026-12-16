# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""The Infineon PSOC4-Cap-5x5 fingertip tactile sensor: its profile, USD helpers and Kit extension."""

from __future__ import annotations

from pathlib import Path

import omni.ext
from pxr import Gf, Usd

from ifx_tactile_kit import SensorProfile, TactileSensorWindow, usd
from ifx_tactile_kit.franka_objects import BLUE, ORANGE, DemoObject

from .parameters import LAYOUT, READOUT

EXT_DIR = Path(__file__).resolve().parents[1]
SENSOR_ASSET_PATH = EXT_DIR / "assets" / "sensor" / "sensor_hydroelastic.usd"
"""The hydroelastic sensor asset shipped with the extension."""

PROFILE = SensorProfile(
    ext_id="ifx.sensor.tactile.psoc4_cap_5x5",
    title="Infineon PSOC4-Cap-5x5",
    asset_path=SENSOR_ASSET_PATH,
    taxels=LAYOUT,
    readout=READOUT,
    data_dir=EXT_DIR / "data",
    # The PCB and a margin.
    top_view_crop_mm=(-7.8, 7.8, -7.8, 7.8),
    # From the cable end, from the left and above.
    view_direction=(-0.6, -0.8, 1.0),
)
"""The sensor, for the shared scene and window of ``ifx_tactile_kit``."""

FRANKA_OBJECTS = (
    # The pad is 14.9 mm long within a 26 mm case whose rim is rigid and flush with the cloth: at the grasp height
    # (16 mm, the taxels' center) the rim between the pad and the fingertip spans 3 to 8.6 mm above the ground. So the
    # cylinder (40 x 14 mm, 9 to 23 mm up, its middle at the grasp point) stands on a 28 mm foot, which the rim does not
    # reach, and the barrel's ends curve away from the rim, its widest part at the grasp point.
    DemoObject(
        "Cylinder on a foot, 40 x 14 mm", 0.020, 0.020, 0.014, 0.05, ORANGE, foot_radius=0.014, foot_height=0.009
    ),
    DemoObject("Barrel, 42 x 32 mm", 0.021, 0.0175, 0.032, 0.06, BLUE),
)
"""The objects of the Franka demo (IFX > Franka Demo)."""


def add_sensor(stage: Usd.Stage, path: str, asset_path: str) -> Usd.Prim:
    """Reference the sensor asset as static world geometry. Use ``mount_sensor`` to attach it to a robot."""
    return usd.add_sensor(stage, path, asset_path, PROFILE.hidden_prims)


def mount_sensor(stage: Usd.Stage, path: str, asset_path: str, parent_to_sensor: Gf.Matrix4d) -> Usd.Prim:
    """Reference the sensor under a robot link (e.g. a finger) so its colliders become part of that link's body.

    ``parent_to_sensor`` places the sensor frame (pad normal +Z, long axis +Y away from the cables) in the link frame.
    The pad is at ``pad_path(f"{path}/sensor")``.
    """
    return usd.mount_sensor(stage, path, asset_path, parent_to_sensor, PROFILE.hidden_prims)


class Psoc4Cap5x5TactileSensorExtension(omni.ext.IExt):
    """Kit extension: the sensor's window, its pressure map preview and their menu entry."""

    def on_startup(self, ext_id: str) -> None:
        """Open the sensor's window and register the Franka demo."""
        self._window: TactileSensorWindow | None = TactileSensorWindow(PROFILE, ext_id)
        # Imported here: the demo needs the robot motion extensions, which this extension depends on.
        from ifx_tactile_kit.franka_window import FrankaDemoWindow  # noqa: PLC0415

        self._franka: FrankaDemoWindow | None = FrankaDemoWindow.from_settings(PROFILE, ext_id, FRANKA_OBJECTS)

    def on_shutdown(self) -> None:
        """Close the sensor's window and the Franka demo."""
        if self._franka is not None:
            self._franka.shutdown()
        self._franka = None
        if self._window is not None:
            self._window.shutdown()
        self._window = None
