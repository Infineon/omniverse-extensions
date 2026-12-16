# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Surface materials for the transient path tracer.

The tracer's BRDF is a two-lobe approximation: a Lambertian diffuse lobe plus a
perfect-mirror specular lobe, mixed by weight. That is enough to tell a matte
wall from a glossy panel or a metal plate -- which is what dominates a ToF
return -- without paying for a microfacet model at every bounce.

``color`` scales both lobes; ``diffuse`` and ``specular`` split the incoming
energy between them and must sum to at most 1, so no surface can reflect more
than it receives.

Materials reach the tracer three ways, in this order of precedence:

1. an explicit ``ifx:tofMaterial`` token on the prim, naming an entry in
   :data:`LIBRARY` -- the hand-crafted route, independent of any renderer;
2. the bound USD surface shader (``UsdPreviewSurface`` or Omniverse MDL),
   mapped by :func:`from_preview_surface`;
3. the fallback material from :class:`~.config.PathTracerConfig`.

Stdlib-only on purpose: the USD side of the binding lives in :mod:`.usd_mesh`,
so the mapping rules here stay testable without pxr or warp.
"""

from __future__ import annotations

import dataclasses

#: Prim attribute naming a :data:`LIBRARY` entry, overriding any USD binding.
MATERIAL_ATTR = "ifx:tofMaterial"


@dataclasses.dataclass(frozen=True)
class Material:
    """One surface's reflectance, as the tracer models it."""

    name: str = "default"

    #: RGB reflectance. Scales both lobes.
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)

    #: Share of the reflected energy leaving in the Lambertian lobe.
    diffuse: float = 1.0

    #: Share leaving in the mirror lobe. A purely specular surface returns
    #: nothing at ``max_bounces == 1``: a mirror never scatters light back to a
    #: co-located emitter, so it is only ever seen via what it reflects.
    specular: float = 0.0

    def __post_init__(self) -> None:
        if len(self.color) != 3 or any(not 0.0 <= c <= 1.0 for c in self.color):
            raise ValueError(f"{self.name}: color components must be in [0, 1]")
        if self.diffuse < 0.0 or self.specular < 0.0:
            raise ValueError(f"{self.name}: lobe weights must be >= 0")
        if self.diffuse + self.specular > 1.0 + 1e-6:
            raise ValueError(
                f"{self.name}: diffuse + specular must be <= 1, "
                f"got {self.diffuse + self.specular:.3f}"
            )

    @property
    def gray(self) -> float:
        """Colour collapsed to one channel.

        The sensor is monochrome NIR, so the tracer carries scalar throughput
        and the three channels only ever enter as their mean. Photopic
        weighting would be wrong here -- there is no luminance in this band.
        """
        return sum(self.color) / 3.0

    @property
    def diffuse_reflectance(self) -> float:
        """Lambertian albedo the kernel actually uses."""
        return self.diffuse * self.gray

    @property
    def specular_reflectance(self) -> float:
        """Mirror-lobe reflectance the kernel actually uses."""
        return self.specular * self.gray


#: Hand-crafted presets, referenced from USD via :data:`MATERIAL_ATTR`.
#: Reflectances are NIR-plausible rather than photometric: at 850/940 nm most
#: paints and plastics sit higher than they look, and dark fabric far lower.
LIBRARY: dict[str, Material] = {
    m.name: m
    for m in (
        Material("default", (1.0, 1.0, 1.0), diffuse=0.5),
        # Standard ToF calibration target.
        Material("matte_white", (0.9, 0.9, 0.9), diffuse=1.0),
        Material("plaster", (0.8, 0.8, 0.8), diffuse=1.0),
        Material("cardboard", (0.55, 0.45, 0.35), diffuse=1.0),
        # Blackout cloth: the usual "no return" background.
        Material("matte_black", (0.02, 0.02, 0.02), diffuse=1.0),
        Material("plastic_glossy", (0.6, 0.6, 0.6), diffuse=0.92, specular=0.08),
        Material("brushed_metal", (0.75, 0.75, 0.75), diffuse=0.5, specular=0.5),
        Material("polished_metal", (0.9, 0.9, 0.9), diffuse=0.05, specular=0.95),
        Material("mirror", (1.0, 1.0, 1.0), diffuse=0.0, specular=1.0),
    )
}


def lookup(name: str) -> Material:
    """Fetch a preset by name, or raise with the full list of valid names."""
    try:
        return LIBRARY[name]
    except KeyError:
        raise KeyError(
            f"unknown material {name!r}; known: {', '.join(sorted(LIBRARY))}"
        ) from None


def from_preview_surface(
    diffuse_color: tuple[float, float, float],
    roughness: float = 1.0,
    metallic: float = 0.0,
    name: str = "usd",
) -> Material:
    """Map a USD surface shader onto the tracer's two lobes.

    ``diffuseColor`` is already a reflectance, so it becomes ``color`` as-is.
    Only metals get a specular lobe, faded out by roughness: the tracer's
    specular lobe is a perfect mirror, and a rough metal scatters into
    directions it cannot represent, so that share stays in the diffuse lobe
    rather than vanishing.
    """
    specular = _clamp(metallic) * (1.0 - _clamp(roughness))
    return Material(
        name=name,
        color=tuple(_clamp(c) for c in diffuse_color),
        diffuse=1.0 - specular,
        specular=specular,
    )


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, float(value)))
