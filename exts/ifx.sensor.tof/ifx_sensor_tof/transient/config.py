# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Path-tracer settings.

Deliberately separate from :class:`~..config.ToFSensorConfig`: that describes
the *sensor*, which is identical in both render modes, while these describe how
the scene is sampled. Keeping them apart means switching render mode never
perturbs the sensor model, and the golden-frame test keeps comparing like for
like.
"""

from __future__ import annotations

import dataclasses

#: How a sensor turns the stage into taps.
#:
#: ``rtx``       RTX renders composite/ambient HDR + ground-truth depth, and the
#:               phasor is synthesised analytically from that depth. Fast, but
#:               single-path by construction: no multi-path interference.
#: ``transient`` A Warp path tracer correlates every light path against the
#:               modulation directly, so MPI falls out of the render.
RENDER_MODES = ("rtx", "transient")

DEFAULT_RENDER_MODE = "rtx"


@dataclasses.dataclass(frozen=True)
class PathTracerConfig:
    """Sampling and scene parameters for the transient path tracer."""

    #: Paths traced per output pixel. Cost is linear; noise falls as 1/sqrt(spp).
    samples_per_pixel: int = 4

    #: Diffuse vertices per path. 1 is direct-only and reproduces the analytic
    #: RTX result; MPI needs at least 2. 6 keeps the concave-corner MPI bias
    #: within 0.5 mm of 8 bounces (3 underestimates it by about 20 %).
    max_bounces: int = 6

    #: Emitter area samples per next-event estimation. >1 softens shadows at the
    #: cost of another shadow ray each.
    light_samples: int = 1

    #: Read each prim's material from its bound USD surface shader. Off, the
    #: whole stage uses the fallback below.
    use_usd_materials: bool = True

    #: Fallback material for prims that carry none: `albedo` is its Lambertian
    #: reflectance, `specular` its mirror-lobe weight.
    albedo: float = 0.5
    specular: float = 0.0

    def __post_init__(self) -> None:
        if self.samples_per_pixel < 1:
            raise ValueError("samples_per_pixel must be >= 1")
        if self.max_bounces < 1:
            raise ValueError("max_bounces must be >= 1")
        if self.light_samples < 1:
            raise ValueError("light_samples must be >= 1")
        if not 0.0 <= self.albedo <= 1.0:
            raise ValueError("albedo must be in [0, 1]")
