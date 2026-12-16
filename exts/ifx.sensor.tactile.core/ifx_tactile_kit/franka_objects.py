# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""The objects of the Franka demo (:mod:`ifx_tactile_kit.franka`), without the demo's dependencies.

A sensor extension defines its choice of objects with these when it is imported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemoObject:
    """An object the Franka picks, standing: a barrel or a cylinder, optionally on a narrower foot.

    A barrel has bulging sides between flat ends.

    A sensor extension chooses objects that touch its pad only: where an object also presses on the rigid case
    around the pad, the pad feels only part of the grip and the object wedges between the cases. A foot raises the
    object's body to the pad, past the case below it.
    """

    label: str
    radius: float
    """Radius at mid-height [m]."""
    end_radius: float
    """Radius of the flat ends [m]; equal to ``radius`` for a cylinder."""
    height: float
    """Height of the body above the foot [m]."""
    mass: float
    color: tuple[float, float, float]
    foot_radius: float = 0.0
    """Radius of the foot [m]; no foot if 0."""
    foot_height: float = 0.0

    @property
    def name(self) -> str:
        """``cylinder`` or ``barrel``."""
        return "cylinder" if self.end_radius == self.radius else "barrel"

    @property
    def total_height(self) -> float:
        """Height of the object, foot included [m]."""
        return self.foot_height + self.height if self.foot_radius > 0.0 else self.height

    def profile(self) -> tuple[np.ndarray, np.ndarray]:
        """Radius and height of the outline from the bottom to the top, heights from the object's center [m]."""
        foot = self.foot_height if self.foot_radius > 0.0 else 0.0
        z = np.linspace(0.0, self.height, 25)
        r = self.radius - (self.radius - self.end_radius) * (2.0 * z / self.height - 1.0) ** 2
        z = z + foot
        if foot:
            r, z = np.concatenate([[self.foot_radius] * 2, r]), np.concatenate([[0.0, foot], z])
        return r, z - 0.5 * self.total_height


ORANGE, BLUE = (0.85, 0.47, 0.13), (0.18, 0.55, 0.85)
OBJECTS = (
    # Grasped at the taxel array's center, with the fingertips 3 mm above the ground (see grasp_height). The cylinder
    # presses a line along each finger, 28 mm long; the barrel a round patch around its widest part, at 18 mm, and its
    # ends curve away from the pads' edges.
    DemoObject("Cylinder, 40 x 28 mm", 0.020, 0.020, 0.028, 0.06, ORANGE),
    DemoObject("Barrel, 42 x 36 mm", 0.021, 0.017, 0.036, 0.06, BLUE),
)
"""The default objects."""
