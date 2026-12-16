# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Transient path tracer: an alternative front end for the iToF sensor model.

RTX renders a scene and the sensor model infers phase from ground-truth depth,
which is exact for a single light path and blind to every other one. This
renderer instead traces the paths themselves and correlates each against the
modulation as it is found, so multi-path interference is measured rather than
assumed.

It joins the existing pipeline at the same place the analytic phasor does, so
the PSF, tap noise, ADC and CRT unwrap downstream are literally the same code.

Surfaces are two-lobe (Lambertian + mirror), resolved per prim from the stage's
own USD material bindings or from a named preset -- see :mod:`.materials`.
"""

from .config import DEFAULT_RENDER_MODE, RENDER_MODES, PathTracerConfig
from .materials import LIBRARY as MATERIAL_LIBRARY
from .materials import MATERIAL_ATTR, Material
from .renderer import TransientRenderer

__all__ = [
    "DEFAULT_RENDER_MODE",
    "MATERIAL_ATTR",
    "MATERIAL_LIBRARY",
    "Material",
    "PathTracerConfig",
    "RENDER_MODES",
    "TransientRenderer",
]
