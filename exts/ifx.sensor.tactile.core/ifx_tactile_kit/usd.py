# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""USD authoring for hydroelastic tactile sensor scenes (Kit independent)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

PAD_RELATIVE_PATH = "collider/collider"


@dataclass(frozen=True)
class PhysicsSceneConfig:
    """Newton physics scene of a sensor scene."""

    time_steps_per_second: int = 1000
    """The contact response is implicit, so any rate is stable; the rate must resolve a contact's natural frequency
    for impacts to settle: ``sqrt(K / m) / rate`` up to about 4, with ``K`` the pad modulus times the contact area. On
    the sensor's pad that holds down to objects of about 1 g (a 10 g cube: 1.4); stiffer pads or lighter objects need
    a higher rate. MuJoCo's soft friction creeps by a fixed amount per step, so higher rates also creep faster."""
    friction_cone: str = "elliptic"
    impratio: float = 1.0e3
    """Ratio of friction to normal constraint stiffness. MuJoCo friction is soft: objects held by friction creep, less
    with a higher ratio (a 10 g cube at half its friction limit: about 17 um/s here, 1.7 um/s at 1e4). The ratio is
    bounded by MuJoCo Warp's float32 Newton Hessian: stiff friction rows swamp the small rocking stiffness of an object
    on its contact patch, and at 1e4 the Hessian of the nuts turns indefinite and the step NaNs (mujoco_warp issues
    1415 and 1657, open in MuJoCo Warp 3.17)."""
    jacobian: str = "sparse"
    """Constraint Jacobian of MuJoCo Warp. A contact patch is thousands of contacts on a few bodies: the sparse path
    builds their rows in parallel, the dense one walks them one by one (a 5 mm cube: 1.8 against 10 ms per step)."""
    gravity: float = 9.81


@dataclass(frozen=True)
class TestObjectConfig:
    """Physics of the hydroelastic test objects."""

    mass: float = 0.01
    hydroelastic_stiffness: float = 1.0e12
    """Near-rigid compared with the pad, so the pad takes almost all of the deformation."""
    sdf_voxel_size: float = 1.5e-4
    """Coarser than the pad voxels, so contact surfaces are extracted on the pad's (sensor-fixed) grid."""
    friction: float = 1.0
    contact_gap: float = 2.0e-4
    """Contact detection band [m]. Newton's 0.1 m default is far too wide for millimeter-scale contacts."""


def define_physics_scene(stage: Usd.Stage, path: str, config: PhysicsSceneConfig) -> Usd.Prim:
    """Define a physics scene simulated by Newton with the MuJoCo Warp solver."""
    scene = UsdPhysics.Scene.Define(stage, path)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(config.gravity)
    prim = scene.GetPrim()
    for schema in ("NewtonSceneAPI", "MjcSceneAPI"):
        prim.AddAppliedSchema(schema)
    _set(prim, "newton:solver", Sdf.ValueTypeNames.Token, "mujoco")
    _set(prim, "newton:timeStepsPerSecond", Sdf.ValueTypeNames.Int, config.time_steps_per_second)
    _set(prim, "mjc:option:cone", Sdf.ValueTypeNames.Token, config.friction_cone)
    _set(prim, "mjc:option:impratio", Sdf.ValueTypeNames.Float, config.impratio)
    _set(prim, "mjc:option:jacobian", Sdf.ValueTypeNames.Token, config.jacobian)
    return prim


def add_sensor(stage: Usd.Stage, path: str, asset_path: str, hidden: Sequence[str] = ()) -> Usd.Prim:
    """Reference the sensor asset as static world geometry. Use ``mount_sensor`` to attach it to a robot.

    ``hidden`` lists asset prims (relative to the asset root) to hide, as in ``SensorProfile.hidden_prims``.
    """
    sensor = UsdGeom.Xform.Define(stage, path).GetPrim()
    sensor.GetReferences().AddReference(asset_path)
    hide_prims(stage, path, hidden)
    return sensor


def mount_sensor(
    stage: Usd.Stage, path: str, asset_path: str, parent_to_sensor: Gf.Matrix4d, hidden: Sequence[str] = ()
) -> Usd.Prim:
    """Reference the sensor under a robot link (e.g. a finger) so its colliders become part of that link's body.

    ``parent_to_sensor`` places the sensor frame (pad normal +Z, long axis +Y) in the link frame. The pad is at
    ``pad_path(f"{path}/sensor")``.
    """
    mount = UsdGeom.Xform.Define(stage, path)
    mount.AddTransformOp().Set(parent_to_sensor)
    sensor = UsdGeom.Xform.Define(stage, f"{path}/sensor").GetPrim()
    sensor.GetReferences().AddReference(asset_path)
    hide_prims(stage, f"{path}/sensor", hidden)
    return sensor


def hide_prims(stage: Usd.Stage, sensor_path: str, hidden: Sequence[str]) -> None:
    """Hide prims of a referenced sensor asset, by their path relative to the asset root."""
    for relative in hidden:
        prim = stage.GetPrimAtPath(f"{sensor_path.rstrip('/')}/{relative}")
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()


def pad_path(sensor_path: str) -> str:
    """USD path of the hydroelastic pad of the sensor at ``sensor_path``."""
    return f"{sensor_path.rstrip('/')}/{PAD_RELATIVE_PATH}"


SIMPLE_SHAPES = ("cube", "sphere", "cylinder", "capsule", "torus")


@dataclass(frozen=True)
class AssetObject:
    """A prop from the Isaac Sim assets library used as a test object."""

    label: str
    url: str
    """Asset path relative to the Isaac Sim assets root."""
    rotation_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Spawn orientation (XYZ Euler angles [deg])."""


ASSET_OBJECTS = (
    AssetObject("M4 nut", "/Isaac/Props/Factory/factory_nut_m4_loose/factory_nut_m4_loose.usd"),
    AssetObject("M8 nut", "/Isaac/Props/Factory/factory_nut_m8_loose/factory_nut_m8_loose.usd"),
    AssetObject("M4 bolt", "/Isaac/Props/Factory/factory_bolt_m4_loose/factory_bolt_m4_loose.usd", (90.0, 0.0, 0.0)),
    AssetObject("M8 bolt", "/Isaac/Props/Factory/factory_bolt_m8_loose/factory_bolt_m8_loose.usd", (90.0, 0.0, 0.0)),
)

_SURFACE_SEGMENTS = 96
"""Render tessellation of curved test objects (their colliders are exact primitives or fine meshes)."""


def add_test_object(
    stage: Usd.Stage, path: str, kind: str, size: float, material: UsdShade.Material, config: TestObjectConfig
) -> Usd.Prim:
    """Add a hydroelastic rigid body of a simple shape whose largest dimension is about ``size``.

    Curved shapes get a smooth render mesh next to their collider, since Kit tessellates implicit
    primitives coarsely.
    """
    body = _define_test_body(stage, path, config)
    radius = 0.5 * size
    if kind == "cube":
        collider = UsdGeom.Cube.Define(stage, f"{path}/collider")
        collider.CreateSizeAttr(size)
        visual = None
    elif kind == "sphere":
        collider = UsdGeom.Sphere.Define(stage, f"{path}/collider")
        collider.CreateRadiusAttr(radius)
        theta = np.linspace(0.0, np.pi, _SURFACE_SEGMENTS // 2 + 1)
        visual = _revolve(radius * np.sin(theta), -radius * np.cos(theta))
    elif kind == "cylinder":  # Standing on a flat face.
        height = 0.6 * size
        collider = UsdGeom.Cylinder.Define(stage, f"{path}/collider")
        collider.CreateRadiusAttr(radius)
        collider.CreateHeightAttr(height)
        # Rim points are doubled (zero-height rings between them) so the rims keep sharp normals.
        visual = _revolve(
            np.array([0.0, radius, radius, radius, radius, 0.0]),
            0.5 * height * np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]),
        )
    elif kind == "capsule":  # Lying along the pad's long axis (Y).
        cap_radius = 0.25 * size
        half_length = 0.5 * size
        collider = UsdGeom.Capsule.Define(stage, f"{path}/collider")
        collider.CreateRadiusAttr(cap_radius)
        collider.CreateHeightAttr(2.0 * half_length)
        collider.CreateAxisAttr(UsdGeom.Tokens.y)
        theta = np.linspace(0.0, 0.5 * np.pi, _SURFACE_SEGMENTS // 4 + 1)
        r = np.concatenate([cap_radius * np.sin(theta), cap_radius * np.cos(theta)])
        z = np.concatenate([-half_length - cap_radius * np.cos(theta), half_length + cap_radius * np.sin(theta)])
        visual = _revolve(r, z, axis="Y")
    elif kind == "torus":  # Lying flat; meshes are the only way to describe it, so it is its own render mesh.
        tube = 0.15 * size
        phi = np.linspace(0.0, 2.0 * np.pi, _SURFACE_SEGMENTS // 2 + 1)
        points, counts, indices = _revolve(radius - tube + tube * np.cos(phi), tube * np.sin(phi), closed=True)
        collider = UsdGeom.Mesh.Define(stage, f"{path}/collider")
        _set_mesh(collider, points, counts, indices)
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
        visual = None
    else:
        raise ValueError(f"Unknown test object kind: {kind}")
    collider.CreateDisplayColorAttr([(0.15, 0.55, 0.95)])
    if visual is not None:
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/visual")
        _set_mesh(mesh, *visual)
        mesh.CreateDisplayColorAttr([(0.15, 0.55, 0.95)])
    make_hydroelastic(collider.GetPrim(), material, config, narrow_band_inner=-radius)
    return body.GetPrim()


def add_asset_object(
    stage: Usd.Stage,
    path: str,
    url: str,
    rotation_xyz: tuple[float, float, float],
    material: UsdShade.Material,
    config: TestObjectConfig,
) -> Usd.Prim:
    """Reference a rigid prop asset and turn its colliders into hydroelastic meshes.

    The asset's own articulation root and world joints are disabled, its instanced subtrees are made editable,
    and ``config.mass`` overrides its mass.
    """
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp()
    root.AddRotateXYZOp().Set(Gf.Vec3f(*rotation_xyz))
    prim = root.GetPrim()
    prim.GetReferences().AddReference(url)
    for descendant in list(Usd.PrimRange(prim)):
        if descendant.IsInstance():
            descendant.SetInstanceable(False)
    for descendant in list(Usd.PrimRange(prim)):
        if descendant.HasAPI(UsdPhysics.ArticulationRootAPI):
            descendant.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if descendant.IsA(UsdPhysics.Joint):
            descendant.SetActive(False)
        elif descendant.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.MassAPI.Apply(descendant).CreateMassAttr(config.mass)
        elif descendant.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(descendant).CreateApproximationAttr(UsdPhysics.Tokens.none)
            make_hydroelastic(descendant, material, config, narrow_band_inner=-1.0e-3)
    return prim


def _define_test_body(stage: Usd.Stage, path: str, config: TestObjectConfig) -> UsdGeom.Xform:
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp()
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(config.mass)
    return body


def make_hydroelastic(
    prim: Usd.Prim, material: UsdShade.Material, config: TestObjectConfig, *, narrow_band_inner: float
) -> None:
    """Turn a collider into a hydroelastic SDF shape that the pad can sense."""
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("NewtonSDFCollisionAPI")
    _set(prim, "newton:hydroelasticEnabled", Sdf.ValueTypeNames.Bool, True)
    _set(prim, "newton:hydroelasticStiffness", Sdf.ValueTypeNames.Float, config.hydroelastic_stiffness)
    _set(prim, "newton:sdfTargetVoxelSize", Sdf.ValueTypeNames.Float, config.sdf_voxel_size)
    _set(prim, "newton:sdfNarrowBandInner", Sdf.ValueTypeNames.Float, narrow_band_inner)
    _set(prim, "newton:sdfNarrowBandOuter", Sdf.ValueTypeNames.Float, 2.0e-3)
    _set(prim, "newton:sdfPadding", Sdf.ValueTypeNames.Float, 5.0e-4)
    _set(prim, "newton:contactGap", Sdf.ValueTypeNames.Float, config.contact_gap)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _revolve(
    r: np.ndarray, z: np.ndarray, *, axis: str = "Z", closed: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quad mesh of the profile (r, z) revolved about ``axis``; ``closed`` joins the profile's ends (torus)."""
    n = _SURFACE_SEGMENTS
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    m = len(r) - 1 if closed else len(r)
    points = np.stack(
        [np.outer(r[:m], np.cos(phi)), np.outer(r[:m], np.sin(phi)), np.repeat(z[:m, None], n, axis=1)], axis=-1
    ).reshape(-1, 3)
    if axis == "Y":
        points = points[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])  # Keep the winding outward.
    rings = m if closed else m - 1
    i, j = np.meshgrid(np.arange(rings), np.arange(n), indexing="ij")
    i1 = (i + 1) % m
    j1 = (j + 1) % n
    indices = np.stack([i * n + j, i * n + j1, i1 * n + j1, i1 * n + j], axis=-1).reshape(-1)
    return points, np.full(rings * n, 4), indices


def _set_mesh(mesh: UsdGeom.Mesh, points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> None:
    """Author a mesh with smooth vertex normals."""
    faces = indices.reshape(-1, 4)
    normals = np.zeros_like(points)
    corner = points[faces]
    face_normals = np.cross(corner[:, 2] - corner[:, 0], corner[:, 3] - corner[:, 1])
    for k in range(4):
        np.add.at(normals, faces[:, k], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0.0)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lower, upper = points.min(axis=0), points.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*lower), Gf.Vec3f(*upper)])


def define_physics_material(stage: Usd.Stage, path: str, friction: float) -> UsdShade.Material:
    """Define a physics material with the given friction coefficient and no restitution."""
    material = UsdShade.Material.Define(stage, path)
    prim = material.GetPrim()
    UsdPhysics.MaterialAPI.Apply(prim)
    _set(prim, "physics:staticFriction", Sdf.ValueTypeNames.Float, friction)
    _set(prim, "physics:dynamicFriction", Sdf.ValueTypeNames.Float, friction)
    _set(prim, "physics:restitution", Sdf.ValueTypeNames.Float, 0.0)
    return material


def _set(prim: Usd.Prim, name: str, value_type: Sdf.ValueTypeName, value: Any) -> None:
    prim.CreateAttribute(name, value_type, custom=False).Set(value)
