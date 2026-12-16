# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class TactileGrid:
    rows: int
    cols: int
    cell_size: float
    x_min: float
    y_max: float
    top_z: float

    @classmethod
    def from_pad_points(cls, points: np.ndarray, cell_size: float) -> TactileGrid:
        lower = points.min(axis=0)
        upper = points.max(axis=0)
        cols = int(np.ceil((upper[0] - lower[0]) / cell_size))
        rows = int(np.ceil((upper[1] - lower[1]) / cell_size))
        center = 0.5 * (lower + upper)
        return cls(rows=rows, cols=cols, cell_size=float(cell_size), x_min=float(center[0] - 0.5 * cols * cell_size), y_max=float(center[1] + 0.5 * rows * cell_size), top_z=float(upper[2]))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def cell_area(self) -> float:
        return self.cell_size * self.cell_size

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.x_min + (np.arange(self.cols) + 0.5) * self.cell_size
        y = self.y_max - (np.arange(self.rows) + 0.5) * self.cell_size
        return (x, y)

@dataclass(frozen=True)
class TaxelLayout:
    rows: int
    cols: int
    pitch: tuple[float, float]
    cell_size: tuple[float, float]
    center: tuple[float, float]
    depth: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def cell_area(self) -> float:
        return self.cell_size[0] * self.cell_size[1]

    def centers(self) -> np.ndarray:
        x = self.center[0] + (np.arange(self.cols) - 0.5 * (self.cols - 1)) * self.pitch[0]
        y = self.center[1] - (np.arange(self.rows) - 0.5 * (self.rows - 1)) * self.pitch[1]
        return np.stack(np.meshgrid(x, y), axis=-1)

    def cell_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        centers = self.centers().reshape(-1, 2)
        half = 0.5 * np.asarray(self.cell_size)
        return (centers - half, centers + half)

@dataclass(frozen=True)
class TactileFrame:
    grid: TactileGrid
    traction: np.ndarray
    solver_force: np.ndarray
    face_count: int
    taxel_force: np.ndarray | None = None
    capacitance: np.ndarray | None = None
    counts: np.ndarray | None = None
    filtered_counts: np.ndarray | None = None

    @property
    def pressure(self) -> np.ndarray:
        return np.maximum(-self.traction[..., 2], 0.0)

    @property
    def normal_force(self) -> float:
        return float(self.pressure.sum() * self.grid.cell_area)

    @property
    def solver_normal_force(self) -> float:
        return float(-self.solver_force[2])

    @property
    def shear_force(self) -> np.ndarray:
        return self.solver_force[:2].copy()

    @property
    def contact_area(self) -> float:
        return float(np.count_nonzero(self.pressure > 0.0) * self.grid.cell_area)

    @property
    def center_of_pressure(self) -> tuple[float, float] | None:
        pressure = self.pressure
        total = pressure.sum()
        if total <= 0.0:
            return None
        x, y = self.grid.cell_centers()
        return (float((pressure.sum(axis=0) * x).sum() / total), float((pressure.sum(axis=1) * y).sum() / total))
