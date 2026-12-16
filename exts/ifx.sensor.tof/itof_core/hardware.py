# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import dataclasses

@dataclasses.dataclass(frozen=True)
class HardwareProfile:
    fx: float
    fy: float
    cx: float
    cy: float
    image_size: tuple[int, int]
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    k5: float = 0.0
    k6: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    focal_length_mm: float = 0.0
    f_stop: float = 1.3
    pixel_pitch_um: float = 5.0

    @property
    def horizontal_aperture_mm(self) -> float:
        return self.image_size[0] * self.pixel_pitch_um * 0.001

    @property
    def vertical_aperture_mm(self) -> float:
        return self.image_size[1] * self.pixel_pitch_um * 0.001

    def distortion_coeffs(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in ('k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2')}
DEFAULT_HARDWARE_PROFILE = HardwareProfile(fx=516.9375610351562, fy=516.9375610351562, cx=307.80194091796875, cy=238.96835327148438, image_size=(640, 480), k1=-0.042501017451286316, k2=0.26745036244392395, k3=-0.48186931014060974, p1=0.0008274331921711564, p2=0.0017125497106462717, focal_length_mm=2.584687805175781, f_stop=1.3)
