# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""USD stage -> Warp triangle mesh.

Flattens every visible ``UsdGeom.Mesh`` on the stage, plus basic ``UsdGeom.Cube``
gprims (Isaac Sim's "Create > Shape > Cube") and ``UsdGeom.Cylinder`` gprims,
into one world-space triangle soup and hands
it to Warp, which builds the BVH the tracer queries. One mesh for the whole
stage keeps the kernel to a single ``mesh_query_ray`` per bounce; surfaces
stay distinguishable because each triangle carries the index of the
:class:`~.materials.Material` its prim resolved to, which the kernel reads off
the face index the ray query already returns.

Cubes and cylinders are triangulated rather than intersected analytically:
Warp's BVH only queries triangle meshes, and folding them into the same
triangle soup means the tracer needs no second intersection path. The
cylinder is tessellated at a fixed facet count (see ``_CYLINDER_SIDES``),
independent of whatever facet count Kit's own RTX hydra renderer happens to
use for the same analytic prim.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdShade

from . import materials as mat


def _fan_triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Triangle fans for arbitrary convex n-gons, vectorised.

    Face i contributes counts[i] - 2 triangles (0, k+1, k+2).
    """
    # Offsets come from the unfiltered counts: a degenerate face still consumes
    # its indices, so dropping it first would misalign every face after it.
    face_start = np.concatenate(([0], np.cumsum(counts)[:-1]))
    per_face = counts - 2
    keep = per_face > 0
    if not keep.any():
        return np.empty((0, 3), dtype=np.int32)
    face_start, per_face = face_start[keep], per_face[keep]

    tri_start = np.concatenate(([0], np.cumsum(per_face)[:-1]))
    face_of_tri = np.repeat(np.arange(len(per_face)), per_face)
    k = np.arange(per_face.sum()) - np.repeat(tri_start, per_face)

    base = face_start[face_of_tri]
    return np.stack([indices[base], indices[base + k + 1], indices[base + k + 2]], axis=1)


def _mesh_triangles(prim, time) -> tuple[np.ndarray, np.ndarray] | None:
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    indices = mesh.GetFaceVertexIndicesAttr().Get(time)
    if not points or not counts or not indices:
        return None

    points = np.asarray(points, dtype=np.float64)
    tris = _fan_triangulate(
        np.asarray(counts, dtype=np.int64), np.asarray(indices, dtype=np.int64)
    )
    if len(tris) == 0:
        return None

    # USD matrices are row-vector: p_world = p_local * M.
    xform = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64
    )
    world = points @ xform[:3, :3] + xform[3, :3]
    return world, tris


# 8 corners of a unit cube centred on the origin, matching UsdGeom.Cube's
# local space (a "size" edge length, extent [-size/2, size/2] on each axis).
_CUBE_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

# Two triangles per face, wound so each face's normal points outward.
_CUBE_TRIANGLES = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [3, 6, 2], [3, 7, 6],  # +Y
        [1, 2, 6], [1, 6, 5],  # +X
        [0, 4, 7], [0, 7, 3],  # -X
    ],
    dtype=np.int32,
)


def _cube_triangles(prim, time) -> tuple[np.ndarray, np.ndarray] | None:
    size = UsdGeom.Cube(prim).GetSizeAttr().Get(time)
    half = 0.5 * float(size if size is not None else 2.0)
    if half <= 0.0:
        return None

    xform = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64
    )
    world = (_CUBE_CORNERS * half) @ xform[:3, :3] + xform[3, :3]
    return world, _CUBE_TRIANGLES


#: Facet count for the triangulated cylinder side wall (independent of RTX's
#: own, uncontrollable, tessellation of the same analytic prim).
_CYLINDER_SIDES = 32

#: For each ``UsdGeom.Cylinder`` ``axis`` token, the (radial_a, radial_b, axial)
#: local-space component indices such that ``radial_a x radial_b == -axis``,
#: matching the winding used below so every face normal points outward.
_CYLINDER_RADIAL_AXES = {"X": (2, 1, 0), "Y": (0, 2, 1), "Z": (1, 0, 2)}


def _cylinder_triangles(prim, time) -> tuple[np.ndarray, np.ndarray] | None:
    cyl = UsdGeom.Cylinder(prim)
    radius = cyl.GetRadiusAttr().Get(time)
    height = cyl.GetHeightAttr().Get(time)
    axis = cyl.GetAxisAttr().Get(time)
    radius = 1.0 if radius is None else float(radius)
    height = 2.0 if height is None else float(height)
    axis = str(axis) if axis else "Z"
    if radius <= 0.0 or height <= 0.0 or axis not in _CYLINDER_RADIAL_AXES:
        return None

    sides = _CYLINDER_SIDES
    a_idx, b_idx, ax_idx = _CYLINDER_RADIAL_AXES[axis]
    half_h = 0.5 * height
    angles = np.arange(sides) * (2.0 * np.pi / sides)
    radial_a, radial_b = np.cos(angles) * radius, np.sin(angles) * radius

    def _ring(along: float) -> np.ndarray:
        pts = np.zeros((sides, 3), dtype=np.float64)
        pts[:, a_idx] = radial_a
        pts[:, b_idx] = radial_b
        pts[:, ax_idx] = along
        return pts

    bottom_center = np.zeros(3)
    bottom_center[ax_idx] = -half_h
    top_center = np.zeros(3)
    top_center[ax_idx] = half_h
    points = np.concatenate([_ring(-half_h), _ring(half_h), bottom_center[None, :], top_center[None, :]])

    bottom_center_idx, top_center_idx = 2 * sides, 2 * sides + 1
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        # Side wall quad [i, sides+i, sides+j, j], fan-split like _fan_triangulate.
        tris.append((i, sides + i, sides + j))
        tris.append((i, sides + j, j))
        tris.append((bottom_center_idx, i, j))
        tris.append((top_center_idx, sides + j, sides + i))

    xform = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64
    )
    world = points @ xform[:3, :3] + xform[3, :3]
    return world, np.asarray(tris, dtype=np.int32)


# ── Materials ────────────────────────────────────────────────────────────────
#: UsdPreviewSurface input names, and their Omniverse MDL (OmniPBR) spellings.
#: Isaac Sim authors MDL by default while the scene generators here author
#: UsdPreviewSurface, so both have to resolve.
_SHADER_INPUTS = (
    ("diffuseColor", "roughness", "metallic"),
    ("diffuse_color_constant", "reflection_roughness_constant", "metallic_constant"),
)


def _shader_material(shader, name: str) -> mat.Material | None:
    """Map a bound surface shader onto a tracer material, or None if unreadable."""
    for color_key, roughness_key, metallic_key in _SHADER_INPUTS:
        color_input = shader.GetInput(color_key)
        if not color_input:
            continue
        # A texture-connected input reads back as None; the tracer does not
        # sample textures, so such a prim falls through to the default.
        color = color_input.Get(Usd.TimeCode.Default())
        if color is None:
            continue

        def scalar(key: str, fallback: float) -> float:
            shader_input = shader.GetInput(key)
            value = shader_input.Get(Usd.TimeCode.Default()) if shader_input else None
            return fallback if value is None else float(value)

        return mat.from_preview_surface(
            (float(color[0]), float(color[1]), float(color[2])),
            roughness=scalar(roughness_key, 1.0),
            metallic=scalar(metallic_key, 0.0),
            name=name,
        )
    return None


def _bound_material(prim, cache: dict[str, mat.Material | None]) -> mat.Material | None:
    """Resolve the prim's bound surface shader, memoised per material prim."""
    binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not binding:
        return None
    path = binding.GetPath().pathString
    if path not in cache:
        # Universal render context first; Isaac's own materials only answer
        # under "mdl", and a stage may carry both.
        shader = binding.ComputeSurfaceSource()[0] or binding.ComputeSurfaceSource("mdl")[0]
        cache[path] = _shader_material(shader, path) if shader else None
    return cache[path]


def resolve_material(
    prim,
    default: mat.Material,
    use_usd_materials: bool = True,
    cache: dict[str, mat.Material | None] | None = None,
) -> mat.Material:
    """Pick the material for one prim. See :mod:`.materials` for the precedence."""
    attr = prim.GetAttribute(mat.MATERIAL_ATTR)
    if attr and attr.Get() is not None:
        return mat.lookup(str(attr.Get()))
    if not use_usd_materials:
        return default
    bound = _bound_material(prim, cache if cache is not None else {})
    return bound if bound is not None else default


# ── Stage ingestion ──────────────────────────────────────────────────────────
@dataclasses.dataclass
class StageGeometry:
    """The whole stage as one triangle soup, with per-triangle materials."""

    #: World-space vertices, ``(n_vertices, 3)`` float32.
    vertices: np.ndarray
    #: Vertex indices, ``(n_triangles, 3)`` int32.
    triangles: np.ndarray
    #: Source prim path per contributing prim, in ingestion order.
    paths: list[str]
    #: Index into :attr:`materials`, one per triangle, int32.
    material_ids: np.ndarray
    #: The distinct materials the stage resolved to.
    materials: list[mat.Material]


def collect_triangles(
    stage,
    exclude_prefixes: tuple[str, ...] = (),
    time=None,
    default_material: mat.Material | None = None,
    use_usd_materials: bool = True,
) -> StageGeometry:
    """Gather world-space geometry, the prims it came from, and its materials."""
    if time is None:
        time = Usd.TimeCode.Default()
    if default_material is None:
        default_material = mat.Material()

    vertex_blocks: list[np.ndarray] = []
    index_blocks: list[np.ndarray] = []
    id_blocks: list[np.ndarray] = []
    paths: list[str] = []
    offset = 0

    shader_cache: dict[str, mat.Material | None] = {}
    # Deduplicated so the GPU tables stay small however many prims share a look.
    material_ids: dict[mat.Material, int] = {}
    materials: list[mat.Material] = []

    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        is_mesh = prim.IsA(UsdGeom.Mesh)
        is_cube = prim.IsA(UsdGeom.Cube)
        is_cylinder = prim.IsA(UsdGeom.Cylinder)
        if not (is_mesh or is_cube or is_cylinder):
            continue
        path = prim.GetPath().pathString
        if any(path.startswith(prefix) for prefix in exclude_prefixes):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
            continue

        if is_mesh:
            extracted = _mesh_triangles(prim, time)
        elif is_cube:
            extracted = _cube_triangles(prim, time)
        else:
            extracted = _cylinder_triangles(prim, time)
        if extracted is None:
            continue
        world, tris = extracted

        material = resolve_material(prim, default_material, use_usd_materials, shader_cache)
        if material not in material_ids:
            material_ids[material] = len(materials)
            materials.append(material)

        vertex_blocks.append(world)
        index_blocks.append(tris + offset)
        id_blocks.append(np.full(len(tris), material_ids[material], dtype=np.int32))
        paths.append(path)
        offset += len(world)

    if not vertex_blocks:
        return StageGeometry(
            vertices=np.empty((0, 3), dtype=np.float32),
            triangles=np.empty((0, 3), dtype=np.int32),
            paths=paths,
            material_ids=np.empty(0, dtype=np.int32),
            materials=[],
        )
    return StageGeometry(
        vertices=np.concatenate(vertex_blocks).astype(np.float32),
        triangles=np.concatenate(index_blocks).astype(np.int32),
        paths=paths,
        material_ids=np.concatenate(id_blocks),
        materials=materials,
    )


@dataclasses.dataclass
class TracerScene:
    """What the kernel needs: a BVH plus the material tables it indexes."""

    #: None when the stage holds no renderable triangles, which the caller must
    #: treat as "nothing to trace" rather than as an error -- an empty stage is
    #: a legitimate state while a scene is being assembled.
    mesh: wp.Mesh | None
    paths: list[str]
    materials: list[mat.Material]
    #: Material index per triangle, in BVH face order.
    material_ids: wp.array | None
    #: Per-material lobe reflectances, already collapsed to one NIR channel.
    diffuse: wp.array | None
    specular: wp.array | None


def build_scene(
    stage,
    exclude_prefixes: tuple[str, ...] = (),
    device: str = "cuda:0",
    time=None,
    default_material: mat.Material | None = None,
    use_usd_materials: bool = True,
) -> TracerScene:
    """Build the BVH and material tables for the whole stage."""
    geometry = collect_triangles(
        stage, exclude_prefixes, time, default_material, use_usd_materials
    )
    if len(geometry.triangles) == 0:
        return TracerScene(None, geometry.paths, [], None, None, None)

    mesh = wp.Mesh(
        points=wp.array(geometry.vertices, dtype=wp.vec3, device=device),
        indices=wp.array(geometry.triangles.reshape(-1), dtype=wp.int32, device=device),
    )
    return TracerScene(
        mesh=mesh,
        paths=geometry.paths,
        materials=geometry.materials,
        material_ids=wp.array(geometry.material_ids, dtype=wp.int32, device=device),
        diffuse=wp.array(
            np.array([m.diffuse_reflectance for m in geometry.materials], dtype=np.float32),
            dtype=wp.float32,
            device=device,
        ),
        specular=wp.array(
            np.array([m.specular_reflectance for m in geometry.materials], dtype=np.float32),
            dtype=wp.float32,
            device=device,
        ),
    )
