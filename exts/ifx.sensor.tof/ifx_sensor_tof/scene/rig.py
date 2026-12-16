# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""USD authoring for one or more iToF sensor rigs.

Each rig is a self-contained prim subtree that renders two views of the scene
*simultaneously*:

* ``Camera``        -- composite: the scene lit by every VCSEL in the stage.
* ``CameraAmbient`` -- the same pose without this camera's own VCSEL.

The sensor model needs both: the active return is ``0.5 (composite - ambient)``
and the pedestal is ``0.5 (composite + ambient)``.

Partitioning a light does not gate its illumination (RTX illumination is
global), so one camera cannot be shielded from one light that way. Instead the
VCSEL is always on and an opaque shell is placed around it, tagged into the
ambient camera's scene partition. The composite camera is untagged, so it never
sees the shell; the ambient camera does, and the shell boxes its own emitter in.
Shadow rays respect the per-camera partition filter, which is what makes this
work. This needs RTX scene partitioning to be enabled at startup; see
:func:`require_scene_partitioning`.

Because every VCSEL other than its own stays visible to a camera, N rigs in one
stage reproduce the incoherent part of inter-camera interference (extra
ambient light) for free.

Each rig also references the mechanical model of the camera module
(``Housing``), placed so the lens front sits on the camera origin. It lies
inside the near clip, so it never shows up in the rig's own images.

Depends on pxr; carb is imported lazily by the settings helpers.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from . import hardware as hw
from .. import debug
from .ies import DEFAULT_MODEL, ensure_ies_file

#: Extension root: holds ``assets/``.
_EXT_ROOT = Path(__file__).resolve().parents[2]

#: Scene-partition tag attributes. Geometry uses an inherited primvar; cameras
#: use a plain attribute. Untagged geometry renders for every camera; tagged
#: geometry renders only for cameras carrying the same token.
GEOM_PARTITION_ATTR = "primvars:omni:scenePartition"
CAMERA_PARTITION_ATTR = "omni:scenePartition"

#: Setting that must be enabled at Kit startup for partitioning to take effect.
SCENE_PARTITIONING_SETTING = "/renderer/scenePartitioning/enabled"

#: Mechanical model of the camera module: the AutoCAD export of the OZT805
#: module reduced to the parts that matter optically, saved from a Z-up scene
#: in metres (the device faces -Y). It still carries the scene's lights and
#: camera, which :func:`_create_housing` deactivates.
HOUSING_ASSET = "camera_housing.usdz"
#: The lens barrel, relative to the asset's default prim. The centre of its
#: front face is where the rig's cameras sit.
HOUSING_LENS_PRIM = "ozt805_housing_file/MeshInstance_102/Solid104_001/Solid104_001"
#: Overrides for the asset's materials, matched by Material prim name.
HOUSING_FRONT_PLATE_MATERIAL = "PolycarbonateClear"
HOUSING_BACK_PLATE_MATERIAL = "AluminumFlat"
HOUSING_BACK_PLATE_ALBEDO = 0.02
#: Roll about the boresight so the module stands with the USB connector up,
#: the orientation in which the real camera delivers upright images. The yaw
#: flip alone leaves it lying on its side.
HOUSING_ROLL_DEG = 90.0

#: RTX auto-exposure. Stages can switch it on through their root-layer
#: ``customLayerData.renderSettings`` (e.g. the Isaac apartment scenes).
AUTO_EXPOSURE_SETTING = "/rtx/post/histogram/enabled"

#: RTX settings enforced while RTX sensors capture. The values are those of the
#: Kit defaults the validation runs were made with (probed on Isaac Sim 6.0.1,
#: unchanged in 6.2.0.1); pinning them keeps a stage's own render settings from changing the
#: result. Anti-aliasing is DLSS (``aa/op`` 3, performance mode) and the OptiX
#: denoiser is on: both are part of the validated render, not a requirement of
#: the model. Post effects that would alter the radiance are off.
PINNED_RENDER_SETTINGS = {
    AUTO_EXPOSURE_SETTING: False,
    "/rtx/post/dof/enabled": False,
    "/rtx/post/motionblur/enabled": False,
    "/rtx/post/lensFlares/enabled": False,
    "/rtx/post/chromaticAberration/enabled": False,
    "/rtx/post/lensDistortion/enabled": False,
    "/rtx/post/aa/op": 3,
    "/rtx/post/dlss/execMode": 0,
    "/rtx/pathtracing/optixDenoiser/enabled": True,
}

#: Recorded next to the pinned ones but not enforced: the sampling and tone
#: settings of the renderer. The sensors read linear HDR AOVs ahead of the tone
#: mapper, so only the render mode and its sampling budget change the result.
RECORDED_RENDER_SETTINGS = (
    "/rtx/rendermode",
    "/rtx/pathtracing/spp",
    "/rtx/pathtracing/totalSpp",
    "/rtx/pathtracing/maxBounces",
    "/rtx/post/tonemap/op",
    "/rtx/post/tonemap/fNumber",
    "/rtx/post/tonemap/filmIso",
    "/rtx/post/tonemap/cm2Factor",
)

#: Per-camera exposure attributes recorded with the render settings.
CAMERA_EXPOSURE_ATTRIBUTES = ("exposure:fStop", "exposure:iso", "exposure:time", "exposure:responsivity")


@dataclasses.dataclass(frozen=True)
class CameraRig:
    """Prim paths of one authored iToF sensor."""

    name: str
    root_path: str
    camera_path: str
    ambient_camera_path: str
    vcsel_path: str
    shutter_path: str
    partition: str
    housing_path: str | None = None


class CameraExposureOverride:
    """Preserve calibrated aperture above Kit's startup root-layer reset.

    A private session sublayer limits this override to the owned cameras and
    can be removed without leaving camera prims behind during teardown.
    """

    def __init__(self, stage, camera_paths) -> None:
        self._session_layer = stage.GetSessionLayer()
        self._layer = Sdf.Layer.CreateAnonymous("itof-exposure.usda")
        self._session_layer.subLayerPaths.insert(0, self._layer.identifier)
        with Usd.EditContext(stage, self._layer):
            for path in camera_paths:
                stage.GetPrimAtPath(path).GetAttribute("exposure:fStop").Set(hw.F_STOP)

    def close(self) -> None:
        """Remove the override layer. Safe to call twice, or after the stage is gone."""
        try:
            if self._layer.identifier in self._session_layer.subLayerPaths:
                self._session_layer.subLayerPaths.remove(self._layer.identifier)
        except TypeError:
            # New/Open Scene destroyed the stage, and its session layer with it;
            # USD reports the expired handle as a Boost.Python.ArgumentError.
            pass


class RenderSettingsLock:
    """Hold the RTX render settings of the radiometric chain fixed while RTX sensors capture.

    Auto-exposure rescales each render product on its own, so the composite and
    ambient cameras stop sharing a radiometric scale and ``composite - ambient``
    collapses into noise. The other pinned settings (see
    :data:`PINNED_RENDER_SETTINGS`) keep a run from depending on a stage's own
    render settings or on a Kit default that moves between Isaac Sim builds.
    Opening a stage re-applies its render settings, so :meth:`enforce` is meant
    to run every tick. :meth:`close` hands back, for every setting that had to
    be overridden, the last value anyone else asked for.
    """

    def __init__(self, pinned=None) -> None:
        import carb.settings

        self._settings = carb.settings.get_settings()
        self._pinned = dict(PINNED_RENDER_SETTINGS if pinned is None else pinned)
        self._restore: dict[str, object] = {}
        self.enforce()

    def enforce(self) -> None:
        for key, value in self._pinned.items():
            current = self._settings.get(key)
            if current != value:
                debug.trace(f"render setting {key}: {current!r} -> {value!r} (pinned)")
                self._restore[key] = current
                self._settings.set(key, value)

    def effective(self) -> dict[str, object]:
        """The value every pinned and recorded setting has right now (None = not set)."""
        keys = (*self._pinned, *(k for k in RECORDED_RENDER_SETTINGS if k not in self._pinned))
        return {key: self._settings.get(key) for key in keys}

    def close(self) -> None:
        for key, value in self._restore.items():
            if value is not None:
                debug.trace(f"render setting {key}: -> {value!r} (restored)")
                self._settings.set(key, value)
        self._restore.clear()


def ambient_partition(name: str) -> str:
    """Scene-partition token isolating one camera's shutter shell."""
    return f"amb_{name}"


def scene_partitioning_enabled() -> bool:
    """Whether RTX scene partitioning was enabled when Kit started."""
    import carb.settings

    return bool(carb.settings.get_settings().get(SCENE_PARTITIONING_SETTING))


def require_scene_partitioning() -> None:
    """Raise unless RTX scene partitioning was enabled at startup.

    The setting is read-only here on purpose: writing it at runtime crashes Kit
    natively. It has to be passed as a command-line flag before the app starts.
    """
    if not scene_partitioning_enabled():
        raise RuntimeError(
            "RTX scene partitioning is disabled, so each RTX camera would see its own "
            "VCSEL in its ambient frame and every depth reading would be wrong.\n"
            f"Restart Isaac Sim with:  --{SCENE_PARTITIONING_SETTING}=true\n"
            "(Do not set it at runtime -- that crashes the renderer.)"
        )


def _apply_intrinsics(prim: "Usd.Prim", row_factor: int = 1, distortion: bool = True) -> None:
    """Register the calibrated OpenCV pinhole model on a camera.

    ``row_factor`` 2 projects onto the sensor's binned raw grid (half the rows,
    each twice as tall). ``distortion=False`` keeps the projection and zeroes
    the distortion coefficients.
    """
    api_schemas = Sdf.TokenListOp()
    api_schemas.prependedItems = ["OmniLensDistortionOpenCvPinholeAPI"]
    prim.SetMetadata("apiSchemas", api_schemas)

    image_size, intrinsics = hw.raw_grid_intrinsics(row_factor)
    prefix = "omni:lensdistortion:opencvPinhole"
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("opencvPinhole")
    prim.CreateAttribute(f"{prefix}:imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(*image_size))
    for key, value in intrinsics.items():
        if not distortion and key not in ("fx", "fy", "cx", "cy"):
            value = 0.0
        prim.CreateAttribute(f"{prefix}:{key}", Sdf.ValueTypeNames.Float).Set(value)


def _create_camera(stage, path: str, partition: str | None, apply_distortion: bool, row_factor: int) -> None:
    cam = UsdGeom.Camera.Define(stage, path)
    cam.GetFocalLengthAttr().Set(hw.FOCAL_LENGTH_MM)
    cam.GetHorizontalApertureAttr().Set(hw.HORIZONTAL_APERTURE_MM)
    cam.GetVerticalApertureAttr().Set(hw.VERTICAL_APERTURE_MM)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(*hw.CLIPPING_RANGE_M))

    prim = cam.GetPrim()
    prim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(hw.F_STOP)
    # A plain pinhole has square pixels, so binned rows always need the lens model.
    if apply_distortion or row_factor != 1:
        _apply_intrinsics(prim, row_factor, apply_distortion)
    if partition is not None:
        prim.CreateAttribute(CAMERA_PARTITION_ATTR, Sdf.ValueTypeNames.Token).Set(partition)


def _create_vcsel(stage, path: str, ies_path: Path) -> None:
    light = UsdLux.RectLight.Define(stage, path)
    light.GetWidthAttr().Set(hw.VCSEL_SIZE_M)
    light.GetHeightAttr().Set(hw.VCSEL_SIZE_M)
    light.GetIntensityAttr().Set(hw.VCSEL_INTENSITY)
    light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    prim = light.GetPrim()
    api_schemas = Sdf.TokenListOp()
    api_schemas.prependedItems = ["ShapingAPI"]
    prim.SetMetadata("apiSchemas", api_schemas)
    prim.CreateAttribute("inputs:shaping:ies:file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(ies_path.as_posix())
    )
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -hw.VCSEL_STANDOFF_M))


def _create_shutter(stage, path: str, partition: str) -> None:
    """Opaque shell enclosing the VCSEL, visible only to the ambient camera.

    Concentric with the emitter and entirely inside the near clip (standoff +
    radius < near), so it is never drawn; it only blocks light.
    """
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.GetRadiusAttr().Set(hw.SHUTTER_RADIUS_M)
    sphere.GetDisplayColorAttr().Set([Gf.Vec3f(0.0, 0.0, 0.0)])
    # A sphere's extent does not track its radius automatically.
    r = hw.SHUTTER_RADIUS_M
    sphere.GetExtentAttr().Set([Gf.Vec3f(-r, -r, -r), Gf.Vec3f(r, r, r)])

    prim = sphere.GetPrim()
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -hw.VCSEL_STANDOFF_M))
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        GEOM_PARTITION_ATTR.split(":", 1)[1], Sdf.ValueTypeNames.Token, UsdGeom.Tokens.constant
    ).Set(partition)


def housing_asset_path() -> Path:
    """The housing USD in the extension's ``assets/`` directory."""
    path = _EXT_ROOT / "assets" / HOUSING_ASSET
    if not path.is_file():
        raise FileNotFoundError(f"{HOUSING_ASSET} not found in {path.parent}")
    return path


def _create_housing(stage, path: str, asset_path: Path) -> None:
    """Reference the camera housing so its lens front sits on the rig origin.

    The asset is metric and Z-up with the device facing -Y. Rolled by -90
    degrees about X it is in the CAD frame (Y-up, front facing +Z), where the
    lens front is found below. The rig looks down -Z, so a half turn about Y
    turns the front to face -Z; HOUSING_ROLL_DEG then rolls the module about
    the boresight to stand with the USB connector up.
    USD does not rescale references, so the unit conversion goes on this prim.

    The asset is a scene export: its lights and camera are deactivated here so
    they never light or enter the rig's stage.
    """
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(asset_path.as_posix())

    scene_extras = [
        p
        for p in Usd.PrimRange(prim)
        if p.IsA(UsdLux.BoundableLightBase) or p.IsA(UsdLux.NonboundableLightBase) or p.IsA(UsdGeom.Camera)
    ]
    for extra in scene_extras:
        extra.SetActive(False)

    asset_layer = Sdf.Layer.FindOrOpen(asset_path.as_posix())
    meters_per_unit = asset_layer.pseudoRoot.GetInfo(UsdGeom.Tokens.metersPerUnit)
    z_up = asset_layer.pseudoRoot.GetInfo(UsdGeom.Tokens.upAxis) == UsdGeom.Tokens.z
    to_y_up = Gf.Matrix4d(1.0)
    if z_up:
        to_y_up.SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), -90.0))

    lens = stage.GetPrimAtPath(f"{path}/{HOUSING_LENS_PRIM}")
    if not lens.IsValid():
        raise ValueError(f"{asset_path} has no lens prim {HOUSING_LENS_PRIM!r}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    # A quarter turn only permutes axes, so the rotated range is still exact.
    bounds = Gf.BBox3d(cache.ComputeRelativeBound(lens, prim).ComputeAlignedRange(), to_y_up).ComputeAlignedRange()
    centre = (bounds.GetMin() + bounds.GetMax()) / 2.0
    lens_front = Gf.Vec3d(centre[0], centre[1], bounds.GetMax()[2])

    xform = UsdGeom.Xformable(prim)
    # xformOpOrder lists ops outermost-first: this op is applied to the point
    # LAST (closest to the parent), i.e. after the lens front below has
    # already been centred on the origin -- a pure roll about the boresight.
    xform.AddRotateZOp().Set(HOUSING_ROLL_DEG)
    xform.AddRotateYOp().Set(180.0)
    # The rig is authored in metres, like every other length in this module.
    xform.AddScaleOp().Set(Gf.Vec3f(meters_per_unit))
    xform.AddTranslateOp().Set(-lens_front)
    if z_up:
        xform.AddRotateXOp(opSuffix="assetUpAxis").Set(-90.0)

    materials = [p for p in Usd.PrimRange(prim) if p.IsA(UsdShade.Material)]
    for material in materials:
        shader = UsdShade.Material(material).ComputeSurfaceSource()[0]
        if not shader:
            continue
        if HOUSING_FRONT_PLATE_MATERIAL in material.GetName():
            # Opacity below 1 with a zero threshold is transmissive, not cutout.
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.0)
            shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
        elif HOUSING_BACK_PLATE_MATERIAL in material.GetName():
            black = Gf.Vec3f(HOUSING_BACK_PLATE_ALBEDO)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(black)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)


def create_tof_camera(
    stage,
    name: str,
    parent_path: str = "/World/ToF",
    position: "Gf.Vec3d | tuple[float, float, float]" = (0.0, 0.0, 0.0),
    rotation: "Gf.Vec3f | tuple[float, float, float]" = (0.0, 0.0, 0.0),
    ies_path: "str | Path | None" = None,
    illumination_model: str = DEFAULT_MODEL,
    apply_distortion: bool = True,
    housing: bool = True,
    row_binning: bool = True,
) -> CameraRig:
    """Author one complete iToF sensor rig and return its prim paths.

    Args:
        stage: USD stage to author into.
        name: Unique rig name; also seeds the scene-partition token.
        parent_path: Prim path the rig is created under.
        position: World-space position of the rig root, in metres.
        rotation: Euler XYZ rotation of the rig root, in degrees, about the
            world axes. Zero looks level along the horizon on either up axis:
            -Z on a Y-up stage, +Y on a Z-up stage.
        ies_path: Where to write the VCSEL photometric profile. Defaults to
            ``vcsel_pattern.ies`` in the extension's ``assets/`` directory (or
            a temporary directory if that is read-only).
        illumination_model: ``"empirical"`` (matches real captures) or
            ``"ideal"``. See :mod:`.ies`.
        apply_distortion: Author the calibrated OpenCV distortion model. Turn
            off only for calibration scenes that must stay rectilinear.
        housing: Reference the camera's mechanical model (:data:`HOUSING_ASSET`).
        row_binning: Project onto the sensor's binned raw grid (640 x 240,
            pixels twice as tall). Must match ``ToFSensorConfig.row_binning``
            of the pipeline that consumes the renders.
    """
    if ies_path is None:
        ies_path = _EXT_ROOT / "assets" / "vcsel_pattern.ies"
    ies_path = ensure_ies_file(ies_path, illumination_model)

    root_path = f"{parent_path}/{name}"
    partition = ambient_partition(name)

    # The root keeps Kit's standard translate/rotateXYZ stack: the viewport gizmo
    # and the Property panel rewrite any other stack to translate/rotateXYZ/scale,
    # dropping extra ops -- such as the up-axis turn, which lives on the children.
    root = UsdGeom.Xform.Define(stage, root_path)
    xform = UsdGeom.Xformable(root.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))

    rig = CameraRig(
        name=name,
        root_path=root_path,
        camera_path=f"{root_path}/Camera",
        ambient_camera_path=f"{root_path}/CameraAmbient",
        vcsel_path=f"{root_path}/Vcsel",
        shutter_path=f"{root_path}/VcselShutter",
        partition=partition,
        housing_path=f"{root_path}/Housing" if housing else None,
    )

    # Composite camera stays untagged: an untagged camera sees no tagged prims,
    # so no shutter shell -- of any rig -- is visible to it.
    row_factor = 2 if row_binning else 1
    _create_camera(stage, rig.camera_path, None, apply_distortion, row_factor)
    _create_camera(stage, rig.ambient_camera_path, partition, apply_distortion, row_factor)
    _create_vcsel(stage, rig.vcsel_path, ies_path)
    _create_shutter(stage, rig.shutter_path, partition)
    if rig.housing_path is not None:
        _create_housing(stage, rig.housing_path, housing_asset_path())
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        for path in (rig.camera_path, rig.ambient_camera_path, rig.vcsel_path, rig.shutter_path, rig.housing_path):
            if path is not None:
                _turn_to_z_up(stage.GetPrimAtPath(path))
    return rig


def _turn_to_z_up(prim) -> None:
    """Prepend a quarter turn about X to *prim*'s ops.

    The rig is authored looking down local -Z, which is the floor of a Z-up
    stage; turned up it looks along +Y, level with the horizon.
    """
    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    turn = xform.AddRotateXOp(opSuffix="upAxis")
    turn.Set(90.0)
    xform.SetXformOpOrder([turn, *ops])


def read_rig_pose(stage, root_path: str) -> dict:
    """The rig root's current pose as ``position``/``rotation`` keyword arguments.

    Reads the translate and rotateXYZ ops :func:`create_tof_camera` authors,
    which are the ones the viewport gizmo and the Property panel edit, so a rig
    re-authored with the result stays where the user moved it. Missing ops are
    left out.
    """
    prim = stage.GetPrimAtPath(root_path)
    pose = {}
    if not prim.IsValid():
        return pose
    for key, attribute in (("position", "xformOp:translate"), ("rotation", "xformOp:rotateXYZ")):
        value = prim.GetAttribute(attribute).Get()
        if value is not None:
            pose[key] = tuple(float(component) for component in value)
    return pose
