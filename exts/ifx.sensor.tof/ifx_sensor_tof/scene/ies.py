# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""VCSEL far-field emission profile, written as an IESNA LM-63-2002 file.

RTX reads the .ies photometric profile off a RectLight's ShapingAPI and uses it
as the angular emission pattern of the active illuminator. Two models are
available:

``ideal``
    Analytic rectangular ring: 1/cos^4 rise out to the rectangle of half-angles
    (theta_H, theta_V), then a Gaussian rolloff. The cos^-4 rise pre-compensates
    the lens cos^4 falloff so a flat wall images with uniform amplitude.

``empirical``
    Data-driven, built from real flat-wall amplitude captures with the flat-wall
    round-trip geometry de-embedded, so a simulated wall reproduces the measured
    amplitude. Use this when matching real recordings.

Standard library only.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from .hardware import IMAGE_SIZE

MODELS = ("ideal", "empirical")

#: Model used unless a caller asks for another.
DEFAULT_MODEL = "empirical"

# ── Ideal model ───────────────────────────────────────────────────────────────
# Relative amplitude vs. off-axis angle measured along the 0 deg C-plane
# (horizontal cross-section through the image centre) from real wall captures.
# Angles in degrees, normalised to 1.0 at boresight.
_IES_THETA_DEG: tuple[float, ...] = (
    -50, -45, -40, -35, -30, -25, -20, -15, -10, -5,
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
)
_IES_E_0DEG: tuple[float, ...] = (
    0.05, 0.12, 0.40, 0.82, 1.25, 1.45, 1.30, 1.17, 1.08, 1.02,
    1.00, 1.02, 1.08, 1.17, 1.30, 1.45, 1.25, 0.82, 0.40, 0.12, 0.05,
)

#: Peak angle in the horizontal (0 deg) C-plane -- set by the empirical data.
_IES_THETA_H = 25.0

#: Peak angle in the vertical (90 deg) C-plane. Since fx == fy the normalised
#: half-extent is purely a pixel count: V_r = tan(theta_H) * (H/2) / (W/2).
_IES_THETA_V = math.degrees(
    math.atan(math.tan(math.radians(_IES_THETA_H)) * IMAGE_SIZE[1] / IMAGE_SIZE[0])
)  # ~19.3 deg for 640x480

# ── Empirical model ───────────────────────────────────────────────────────────
# Measured relative amplitude of the real camera on a flat wall, averaged over
# 0.5/1.0/1.5 m (where the pattern is distance-independent and the whole FOV
# sees the wall), centre-normalised and sampled over the whole image WITHOUT
# folding, so left/right and top/bottom asymmetries of the real emitter are kept
# (analysis/ies/extract_ies_grid.py generates the tables below).
#
# Coordinate systems:
#   * The grid is indexed by NORMALISED IMAGE COORDINATES
#     x = (u - cx) / fx (+ right), y = (v - cy) / fy (+ DOWN) -- a signed
#     Cartesian xy grid; both axes contain the node 0.
#   * An IES profile is RADIAL: candela vs (vertical angle theta, azimuth phi).
#     The azimuth runs from the image right (phi = 0) towards image up
#     (phi = 90), i.e. from the emitter's local +X towards its local +Y. The
#     writer converts each (theta, phi) to x = tan(theta) cos(phi),
#     y = -tan(theta) sin(phi) before interpolating.
_EMP_X = (-0.5952, -0.5456, -0.4960, -0.4464, -0.3968, -0.3472, -0.2976, -0.2480, -0.1984, -0.1488, -0.0992, -0.0496, 0.0000, 0.0496, 0.0992, 0.1488, 0.1984, 0.2480, 0.2976, 0.3472, 0.3968, 0.4464, 0.4960, 0.5456, 0.5952)
_EMP_Y = (-0.4626, -0.4112, -0.3598, -0.3084, -0.2570, -0.2056, -0.1542, -0.1028, -0.0514, 0.0000, 0.0514, 0.1028, 0.1542, 0.2056, 0.2570, 0.3084, 0.3598, 0.4112, 0.4626)
_EMP_REL = (
    (0.3320, 0.4140, 0.4972, 0.5649, 0.6225, 0.6590, 0.6821, 0.6867, 0.6874, 0.6914, 0.6938, 0.6904, 0.6837, 0.6873, 0.6823, 0.6710, 0.6532, 0.6451, 0.6315, 0.6333, 0.6285, 0.5921, 0.5363, 0.4645, 0.3772),
    (0.4132, 0.4956, 0.5854, 0.6657, 0.7454, 0.7924, 0.8168, 0.8223, 0.8248, 0.8196, 0.8152, 0.8110, 0.8038, 0.8012, 0.7978, 0.7840, 0.7676, 0.7574, 0.7548, 0.7573, 0.7509, 0.7103, 0.6273, 0.5421, 0.4463),
    (0.4986, 0.5857, 0.6888, 0.7973, 0.9039, 0.9666, 0.9780, 0.9730, 0.9637, 0.9538, 0.9532, 0.9516, 0.9493, 0.9400, 0.9290, 0.9136, 0.9006, 0.8932, 0.8974, 0.9039, 0.9123, 0.8687, 0.7602, 0.6381, 0.5326),
    (0.5633, 0.6578, 0.7911, 0.9282, 1.0497, 1.0988, 1.0762, 1.0539, 1.0315, 1.0199, 1.0186, 1.0164, 1.0125, 1.0024, 0.9889, 0.9781, 0.9719, 0.9708, 0.9780, 1.0009, 1.0318, 1.0162, 0.8990, 0.7500, 0.6160),
    (0.6095, 0.7245, 0.8757, 1.0302, 1.1402, 1.1331, 1.0716, 1.0324, 1.0138, 1.0076, 0.9966, 0.9951, 0.9908, 0.9779, 0.9629, 0.9521, 0.9452, 0.9541, 0.9674, 0.9974, 1.0511, 1.0955, 1.0153, 0.8509, 0.6871),
    (0.6431, 0.7642, 0.9299, 1.0789, 1.1453, 1.0890, 1.0223, 1.0013, 0.9911, 0.9869, 0.9780, 0.9764, 0.9744, 0.9600, 0.9480, 0.9316, 0.9270, 0.9298, 0.9401, 0.9620, 1.0170, 1.0782, 1.0412, 0.8889, 0.7259),
    (0.6629, 0.7887, 0.9562, 1.0845, 1.1135, 1.0455, 1.0033, 0.9898, 0.9822, 0.9835, 0.9790, 0.9822, 0.9755, 0.9615, 0.9525, 0.9354, 0.9274, 0.9256, 0.9254, 0.9396, 0.9872, 1.0562, 1.0325, 0.8960, 0.7370),
    (0.6702, 0.7949, 0.9611, 1.0812, 1.0941, 1.0346, 0.9943, 0.9935, 0.9868, 0.9882, 0.9895, 0.9918, 0.9841, 0.9728, 0.9595, 0.9461, 0.9372, 0.9289, 0.9282, 0.9393, 0.9773, 1.0481, 1.0268, 0.8997, 0.7382),
    (0.6726, 0.7986, 0.9634, 1.0808, 1.0865, 1.0291, 1.0011, 1.0015, 0.9959, 0.9944, 0.9896, 0.9993, 0.9933, 0.9842, 0.9691, 0.9503, 0.9464, 0.9375, 0.9405, 0.9479, 0.9796, 1.0425, 1.0364, 0.9072, 0.7458),
    (0.6757, 0.8054, 0.9698, 1.0816, 1.0915, 1.0335, 1.0120, 1.0085, 1.0050, 1.0003, 1.0016, 1.0064, 1.0000, 0.9966, 0.9805, 0.9652, 0.9555, 0.9516, 0.9531, 0.9576, 0.9934, 1.0515, 1.0396, 0.9122, 0.7460),
    (0.6820, 0.8164, 0.9811, 1.1038, 1.1099, 1.0515, 1.0235, 1.0174, 1.0111, 1.0125, 1.0098, 1.0122, 1.0168, 1.0059, 0.9952, 0.9759, 0.9665, 0.9607, 0.9626, 0.9742, 1.0106, 1.0764, 1.0475, 0.9151, 0.7479),
    (0.6849, 0.8164, 0.9903, 1.1236, 1.1484, 1.0797, 1.0410, 1.0318, 1.0235, 1.0198, 1.0214, 1.0189, 1.0192, 1.0108, 1.0011, 0.9876, 0.9828, 0.9797, 0.9792, 1.0032, 1.0493, 1.1190, 1.0803, 0.9340, 0.7619),
    (0.6835, 0.8179, 0.9966, 1.1436, 1.1883, 1.1273, 1.0688, 1.0477, 1.0435, 1.0399, 1.0330, 1.0338, 1.0310, 1.0167, 1.0095, 1.0020, 1.0015, 0.9950, 1.0052, 1.0323, 1.0970, 1.1745, 1.1284, 0.9623, 0.7748),
    (0.6579, 0.7847, 0.9710, 1.1490, 1.2339, 1.1863, 1.1107, 1.0799, 1.0621, 1.0557, 1.0508, 1.0512, 1.0442, 1.0304, 1.0283, 1.0187, 1.0194, 1.0227, 1.0400, 1.0899, 1.1771, 1.2461, 1.1661, 0.9706, 0.7754),
    (0.6178, 0.7346, 0.9101, 1.0873, 1.2257, 1.2286, 1.1732, 1.1295, 1.1146, 1.1019, 1.0953, 1.0950, 1.0831, 1.0731, 1.0638, 1.0556, 1.0656, 1.0768, 1.1086, 1.1758, 1.2756, 1.2944, 1.1440, 0.9352, 0.7519),
    (0.5667, 0.6705, 0.8118, 0.9623, 1.0989, 1.1672, 1.1554, 1.1434, 1.1283, 1.1192, 1.1186, 1.1171, 1.1127, 1.0986, 1.0938, 1.0943, 1.1014, 1.1138, 1.1502, 1.2122, 1.2657, 1.2059, 1.0248, 0.8431, 0.6951),
    (0.4899, 0.5873, 0.7060, 0.8196, 0.9260, 0.9999, 1.0321, 1.0438, 1.0400, 1.0417, 1.0447, 1.0447, 1.0405, 1.0402, 1.0379, 1.0342, 1.0369, 1.0423, 1.0658, 1.1037, 1.1072, 1.0173, 0.8695, 0.7257, 0.6049),
    (0.4008, 0.4878, 0.5858, 0.6741, 0.7562, 0.8189, 0.8523, 0.8760, 0.8795, 0.8842, 0.8920, 0.8964, 0.8948, 0.8938, 0.8960, 0.8890, 0.8870, 0.8836, 0.8911, 0.9133, 0.8971, 0.8228, 0.7163, 0.6164, 0.5105),
    (0.3099, 0.3911, 0.4792, 0.5533, 0.6075, 0.6558, 0.6831, 0.7060, 0.7173, 0.7226, 0.7259, 0.7326, 0.7296, 0.7360, 0.7303, 0.7292, 0.7207, 0.7097, 0.7187, 0.7269, 0.7233, 0.6723, 0.5973, 0.5099, 0.4125),
)
_EMP_X_MIN, _EMP_X_MAX = _EMP_X[0], _EMP_X[-1]
_EMP_Y_MIN, _EMP_Y_MAX = _EMP_Y[0], _EMP_Y[-1]

# Flat-wall round-trip geometry exponent used to DE-EMBED the geometry from the
# measured amplitude and recover the intrinsic VCSEL emission:
#
#     amplitude(theta) = emission(theta) * cos^N(theta)   (flat wall, normal to axis)
#
# For a coaxial source+camera:
#     cos^2  inverse-square path elongation (r = d / cos(theta) -> 1/r^2)
#     cos^1  irradiance incidence on the wall
#     cos^1  the RectLight's own Lambertian emission-angle falloff
#   => N = 4. There is no separate camera cos^4 vignetting term: the path tracer
#   samples radiance along each ray, which is invariant along the ray, so an
#   idealised ray-traced pinhole camera has no natural vignetting.
#
# Fitted against real captures: comparing real and simulated amplitude at 17
# points per distance, N=4 (RMS 0.082) beat N=3 (0.102) and N=7 (0.444).
_EMP_GEOM_COS_EXP = 4.0

#: Gaussian decay constant [deg^-2] for the emission tail beyond the measured
#: FOV, chosen to continue the outer rolloff smoothly to zero by ~60 deg.
_EMP_ROLLOFF_K = 0.006

#: Boresight candela. Absolute scale is irrelevant -- the RectLight intensity
#: sets the actual power -- but it must be consistent across both models.
_BASE_CD = 10_000.0


def _emp_rel_amp(x: float, y: float) -> float:
    """Bilinearly interpolate the measured relative-amplitude grid at (x, y).

    x runs to the image right, y DOWN; inputs are clamped to the grid extent.
    """
    cx = min(max(x, _EMP_X_MIN), _EMP_X_MAX)
    cy = min(max(y, _EMP_Y_MIN), _EMP_Y_MAX)

    ix = 0
    while ix < len(_EMP_X) - 2 and _EMP_X[ix + 1] < cx:
        ix += 1
    iy = 0
    while iy < len(_EMP_Y) - 2 and _EMP_Y[iy + 1] < cy:
        iy += 1

    x0, x1 = _EMP_X[ix], _EMP_X[ix + 1]
    y0, y1 = _EMP_Y[iy], _EMP_Y[iy + 1]
    fx = (cx - x0) / (x1 - x0)
    fy = (cy - y0) / (y1 - y0)

    a = _EMP_REL[iy][ix]
    b = _EMP_REL[iy][ix + 1]
    c = _EMP_REL[iy + 1][ix]
    d = _EMP_REL[iy + 1][ix + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def _emp_emission(theta_deg: float, phi_deg: float) -> float:
    """De-embedded VCSEL emission relative to boresight at angle (theta, phi).

    phi runs from the image right towards image up (see the coordinate notes
    above). Boresight -> 1.0; every other direction is the measured amplitude
    with the flat-wall geometry divided out. Beyond the measured FOV a Gaussian
    tail continues the outer rolloff smoothly to zero.
    """
    if theta_deg >= 90.0:
        return 0.0

    theta = math.radians(theta_deg)
    r = math.tan(theta)
    dx = math.cos(math.radians(phi_deg))      # image right
    dy = -math.sin(math.radians(phi_deg))     # image down
    x = r * dx
    y = r * dy

    if _EMP_X_MIN <= x <= _EMP_X_MAX and _EMP_Y_MIN <= y <= _EMP_Y_MAX:
        return _emp_rel_amp(x, y) / math.cos(theta) ** _EMP_GEOM_COS_EXP

    # Outside the grid: take the emission where the ray exits the measured
    # rectangle and apply a Gaussian rolloff to zero.
    r_edge = math.inf
    if abs(dx) > 1e-9:
        r_edge = min(r_edge, (_EMP_X_MAX if dx > 0.0 else _EMP_X_MIN) / dx)
    if abs(dy) > 1e-9:
        r_edge = min(r_edge, (_EMP_Y_MAX if dy > 0.0 else _EMP_Y_MIN) / dy)

    theta_edge = math.atan(r_edge)
    rel_edge = _emp_rel_amp(r_edge * dx, r_edge * dy)
    emis_edge = rel_edge / math.cos(theta_edge) ** _EMP_GEOM_COS_EXP

    excess = theta_deg - math.degrees(theta_edge)
    if excess <= 0.0:
        return emis_edge
    return emis_edge * math.exp(-_EMP_ROLLOFF_K * excess ** 2)


def _fit_ies_k() -> float:
    """Least-squares Gaussian decay constant k [deg^-2] beyond the peak angle.

    Fits ln(E / E_peak) = -k (|theta| - theta_H)^2 to the empirical 0 deg
    C-plane samples outside the peak.
    """
    e_peak = 1.0 / math.cos(math.radians(_IES_THETA_H)) ** 4
    numerator = 0.0
    denominator = 0.0
    for theta, e in zip(_IES_THETA_DEG, _IES_E_0DEG):
        if abs(theta) > _IES_THETA_H:
            d2 = (abs(theta) - _IES_THETA_H) ** 2
            numerator += math.log(e / e_peak) * d2
            denominator += d2 ** 2
    return -numerator / denominator


def _candela_curve_ideal(phi_deg: float, v_angles: list[float], k: float) -> list[float]:
    """Analytic rectangular-ring candela curve for the C-plane at azimuth phi.

        I(theta) = I0 / cos^4(min(theta, theta_t)) * exp(-k max(theta - theta_t, 0)^2)

    theta_t is where the ray at azimuth phi meets the bounding rectangle of
    half-angles (theta_H, theta_V):

        tan(theta_t) = min(tan(theta_H) / |cos phi|, tan(theta_V) / |sin phi|)
    """
    u_r = math.tan(math.radians(_IES_THETA_H))
    v_r = math.tan(math.radians(_IES_THETA_V))
    cp = abs(math.cos(math.radians(phi_deg)))
    sp = abs(math.sin(math.radians(phi_deg)))
    if cp < 1e-9:
        r = v_r / sp
    elif sp < 1e-9:
        r = u_r / cp
    else:
        r = min(u_r / cp, v_r / sp)
    theta_t_deg = math.degrees(math.atan(r))
    e_t = 1.0 / math.cos(math.radians(theta_t_deg)) ** 4

    curve = []
    for theta in v_angles:
        if theta >= 90.0:
            curve.append(0.0)
        elif theta <= theta_t_deg:
            curve.append(_BASE_CD / math.cos(math.radians(theta)) ** 4)
        else:
            curve.append(_BASE_CD * e_t * math.exp(-k * (theta - theta_t_deg) ** 2))
    return curve


def _candela_curve_empirical(phi_deg: float, v_angles: list[float]) -> list[float]:
    """Data-driven candela curve for the C-plane at azimuth phi."""
    return [_BASE_CD * _emp_emission(theta, phi_deg) for theta in v_angles]


def _rows(values: list[float], per_line: int = 10) -> str:
    """Format a flat list of angle/candela values into wrapped IES text rows."""
    return "\n".join(
        " ".join(f"{v:.4f}" for v in values[i: i + per_line])
        for i in range(0, len(values), per_line)
    )


#: Profile sampling grid, shared by the .ies writer and the GPU lookup table so
#: RTX and the transient path tracer interpolate exactly the same samples.
V_STEP_DEG = 0.5
V_COUNT = 181  # 0, 0.5, ..., 90
H_STEP_DEG = 5.0
H_COUNT = 73  # 0, 5, ..., 360


#: RTX measures the C-plane azimuth the opposite way round to the one used above and by
#: the transient tracer (phi from image right towards image up): measured by an RTX render
#: of the unmirrored profile, which is flipped
#: top-to-bottom against the real map, the tracer is not. The .ies file therefore stores
#: the plane at C = h with the emission at phi = -h; :func:`candela_grid` keeps phi = h.
RTX_AZIMUTH_SIGN = -1.0


def _grid_angles() -> tuple[list[float], list[float]]:
    return (
        [i * V_STEP_DEG for i in range(V_COUNT)],
        [i * H_STEP_DEG for i in range(H_COUNT)],
    )


def candela_grid(model: str = DEFAULT_MODEL) -> list[list[float]]:
    """Relative emission on the profile grid, as ``table[azimuth][vertical]``.

    Same samples as :func:`build_ies` (whose azimuth runs the other way, see
    ``RTX_AZIMUTH_SIGN``), normalised so boresight is 1.0. RTX reads the ``.ies``
    file; the transient path tracer samples this table directly.
    """
    if model not in MODELS:
        raise ValueError(f"illumination model must be one of {MODELS}, got {model!r}")

    v_angles, h_angles = _grid_angles()
    if model == "ideal":
        k = _fit_ies_k()
        curves = [_candela_curve_ideal(phi, v_angles, k) for phi in h_angles]
    else:
        curves = [_candela_curve_empirical(phi, v_angles) for phi in h_angles]
    return [[value / _BASE_CD for value in curve] for curve in curves]


def build_ies(model: str = DEFAULT_MODEL) -> str:
    """Return the IES Type C profile text for the given illumination model.

    73 C-planes (0-360 deg at 5 deg steps) x 181 vertical angles (0-90 deg at
    0.5 deg) are written so RTX can interpolate the full azimuthally varying
    pattern.
    """
    if model not in MODELS:
        raise ValueError(f"illumination model must be one of {MODELS}, got {model!r}")

    v_angles, h_angles = _grid_angles()

    if model == "ideal":
        k = _fit_ies_k()
        blocks = "\n".join(
            _rows(_candela_curve_ideal(RTX_AZIMUTH_SIGN * phi, v_angles, k)) for phi in h_angles
        )
        test_tag = "vcsel_rect_cos4_gaussian"
    else:
        blocks = "\n".join(
            _rows(_candela_curve_empirical(RTX_AZIMUTH_SIGN * phi, v_angles)) for phi in h_angles
        )
        test_tag = "vcsel_empirical_amplitude"

    return "\n".join([
        "IESNA:LM-63-2002",
        f"[TEST] {test_tag}",
        "[MANUFAC] custom",
        "[LUMCAT] vcsel",
        "TILT=NONE",
        f" 1  -1  1.0  {len(v_angles)}  {len(h_angles)}  1  2  0.00  0.00  0.00",
        " 1.0  1.0  100.0",
        _rows(v_angles),
        _rows(h_angles),
        blocks,
    ]) + "\n"


def ensure_ies_file(path: "str | Path", model: str = DEFAULT_MODEL) -> Path:
    """Make sure an up-to-date profile for *model* exists, and return its path.

    The profile is fully determined by *model*, so an existing correct file is
    left alone. An installed extension directory is normally read-only, so if
    the file is missing or stale and cannot be written there, it is written to a
    temporary directory instead and that path returned.
    """
    content = build_ies(model)
    out = Path(path)
    try:
        if out.is_file() and out.read_text() == content:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content)
        return out
    except OSError:
        pass

    fallback = Path(tempfile.gettempdir()) / f"ifx_vcsel_{model}.ies"
    if not (fallback.is_file() and fallback.read_text() == content):
        fallback.write_text(content)
    return fallback
