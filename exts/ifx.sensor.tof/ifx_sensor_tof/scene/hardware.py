# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Fixed iToF camera hardware description.

These are properties of the physical device, not of a simulation run: the
calibration of the real camera (July 2026). They are hardcoded on purpose -- a
different sensor would be a different extension.

Anything a user may reasonably want to change at runtime belongs in
``itof_core.config.ToFSensorConfig`` instead. The intrinsics duplicate
``itof_core.hardware.DEFAULT_HARDWARE_PROFILE`` and must agree with it. This
module does not import warp.
"""

from __future__ import annotations

#: Pinhole intrinsics + OpenCV distortion coefficients, in pixels.
#: 640x480 sensor, 5 um pixel pitch -> 3.2 mm x 2.4 mm. FOV ~63.5 x 49.8 deg.
INTRINSICS: dict[str, float] = {
    "fx": 516.9375610351562,
    "fy": 516.9375610351562,
    "cx": 307.80194091796875,
    "cy": 238.96835327148438,
    "k1": -0.042501017451286316,
    "k2": 0.26745036244392395,
    "k3": -0.48186931014060974,
    "k4": 0.0,
    "k5": 0.0,
    "k6": 0.0,
    "p1": 0.0008274331921711564,
    "p2": 0.0017125497106462717,
}

#: Native sensor resolution in pixels.
IMAGE_SIZE: tuple[int, int] = (640, 480)


def raw_grid_intrinsics(row_factor: int = 1) -> tuple[tuple[int, int], dict[str, float]]:
    """Image size and :data:`INTRINSICS` of the grid the sensor reads out.

    With ``row_factor`` 2 (binned rows, ``ToFSensorConfig.row_binning``) the
    sensor reads out half the rows, each twice as tall: fy and cy halve
    (pixel-edge convention, so raw row k spans output rows 2k and 2k + 1).
    """
    intrinsics = dict(INTRINSICS)
    intrinsics["fy"] /= row_factor
    intrinsics["cy"] /= row_factor
    return (IMAGE_SIZE[0], IMAGE_SIZE[1] // row_factor), intrinsics

PIXEL_PITCH_UM = 5.0

#: Lens/sensor geometry. USD camera attributes are always in millimetres.
FOCAL_LENGTH_MM = INTRINSICS["fx"] * PIXEL_PITCH_UM * 1e-3
HORIZONTAL_APERTURE_MM = IMAGE_SIZE[0] * PIXEL_PITCH_UM * 1e-3
VERTICAL_APERTURE_MM = IMAGE_SIZE[1] * PIXEL_PITCH_UM * 1e-3
F_STOP = 1.3

#: Near/far clip. The near plane sits just inside the VCSEL shutter shell so the
#: shell never clips the camera's own view of the scene.
CLIPPING_RANGE_M: tuple[float, float] = (0.08, 1000.0)

#: VCSEL emitter, a 2 mm square RectLight carrying the IES photometric profile.
VCSEL_SIZE_M = 0.002
VCSEL_INTENSITY = 1_000_000_000.0

#: Distance of the VCSEL in front of the lens, along the camera's -Z view axis.
#: Zero co-locates it with the nodal point. Shutter contrast depends on the
#: shell radius relative to the emitter size, not on this offset, and a nonzero
#: value would bias transient-mode depth by half of it (a real ray-traced
#: parallax that the RTX phase model ignores).
VCSEL_STANDOFF_M = 0.0

#: Radius of the opaque shell used to hide a camera's own VCSEL from its own
#: ambient (VCSEL-off) sub-frame. Must enclose the emitter and stay inside the
#: near clip plane.
SHUTTER_RADIUS_M = 0.035
