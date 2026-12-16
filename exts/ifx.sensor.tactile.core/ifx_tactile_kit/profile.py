# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""What sets one tactile sensor apart from another: its asset, taxels, readout and top view."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ifx_tactile_core import CapacitiveReadout, TaxelLayout


@dataclass(frozen=True)
class SensorProfile:
    """A sensor extension's sensor, for the shared scene, window and USD authoring.

    Attributes:
        ext_id: Kit extension id; its settings live under ``/exts/<ext_id>``.
        title: Window and menu title.
        asset_path: The hydroelastic sensor asset (see the asset builders): the pad at ``collider/collider`` below the
            asset root, whose frame is the sensor frame (origin at the PCB centre, Z out of the sensing face).
        taxels: Taxel layout in the sensor frame.
        readout: Taxel readout parameters.
        data_dir: Folder of ``sensor_top.png`` and ``sensor_top.json``, the orthographic top view of the sensing face.
        top_view_crop_mm: Shown part of the top view, (x min, x max, y min, y max) in the sensor frame [mm].
        hidden_prims: Asset prims (relative to the asset root) hidden when the sensor is added to a stage.
        view_direction: From the sensor to the default viewport camera.
    """

    ext_id: str
    title: str
    asset_path: Path
    taxels: TaxelLayout
    readout: CapacitiveReadout
    data_dir: Path
    top_view_crop_mm: tuple[float, float, float, float]
    hidden_prims: tuple[str, ...] = ()
    view_direction: tuple[float, float, float] = (-0.6, -0.6, 1.1)

    @property
    def settings_path(self) -> str:
        """Carb settings root of the sensor's extension."""
        return f"/exts/{self.ext_id}"

    @property
    def idle_counts(self) -> int:
        """Taxel counts without load."""
        return self.readout.idle_counts(self.taxels)
