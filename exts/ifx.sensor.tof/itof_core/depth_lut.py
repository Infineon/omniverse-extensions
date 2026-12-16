# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
from pathlib import Path
import numpy as np

def load_depth_error_lut(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f'depth error LUT not found: {path}')
    table = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError(f'expected 2 columns (distance_mm,error_mm) in {path}')
    distance_m = (table[:, 0] * 0.001).astype(np.float32)
    error_m = (table[:, 1] * 0.001).astype(np.float32)
    if np.any(np.diff(distance_m) <= 0):
        raise ValueError(f'distance column must be strictly increasing in {path}')
    return (distance_m, error_m)
