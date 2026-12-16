# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""A sensor test scene: a sensor fixed in the world, hydroelastic test objects and forces applied to them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.physics.newton as newton_physics
import numpy as np
import omni.kit.app
import omni.kit.commands
import omni.physics.core
import omni.timeline
import omni.usd
import warp as wp
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.storage.native import get_assets_root_path
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

import ifx_tactile_core
import newton
from ifx_tactile_core import HydroelasticTactileSensor, TactileFrame, TactileGrid

from . import kernels, usd
from .profile import SensorProfile
from .viewport_moves import ViewportMoves


@dataclass(frozen=True)
class TestObjectState:
    """A test object as listed in the UI."""

    path: str
    label: str
    mass: float
    applied_force: tuple[float, float, float]
    """(shear x, shear y, normal push) in the pad frame [N]; the push acts against the pad normal."""


@dataclass(frozen=True)
class PadMaterial:
    """Editable material of the sensor pad."""

    stiffness: float
    friction: float


class HydroelasticTactileScenario:
    """Builds the sensor test scene, runs it on Newton and reads the sensor after every physics step."""

    WORLD_PATH = "/World"
    SENSOR_PATH = "/World/IFXTactileSensor"
    PHYSICS_SCENE_PATH = "/PhysicsScene"
    TEST_OBJECTS_PATH = "/World/TestObjects"
    TEST_OBJECT_MATERIAL_PATH = "/World/Materials/test_objects"
    TEST_OBJECT_GAP = 5.0e-4
    MAX_CONTACTS = 32768
    """Contact capacity of the scene: one contact per face of every contact patch (about 5000 for a 5 mm cube)."""
    ROWS_PER_CONTACT = 3
    """Constraint rows of a contact with an elliptic friction cone: the normal and two friction directions."""
    VIEW_MARGIN = 0.9
    """Distance of the default camera, relative to the one at which the sensor's bounding sphere fills the view."""
    VIEWPORT_CLIPPING_RANGE = (1.0e-5, 1.0e3)
    """[m] Kit's default near plane (1 cm) is about the size of the sensor and clips it when zoomed in."""

    def __init__(
        self,
        profile: SensorProfile,
        *,
        cell_size: float,
        test_object: usd.TestObjectConfig,
        test_object_size: float,
        physics_scene: usd.PhysicsSceneConfig = usd.PhysicsSceneConfig(),
    ) -> None:
        self.profile = profile
        self._cell_size = float(cell_size)
        self._test_object = test_object
        self._test_object_size = float(test_object_size)
        self._physics_scene = physics_scene
        self._timeline = omni.timeline.get_timeline_interface()
        self._scene_loaded = False
        self._test_object_index = 0
        self._applied_forces: dict[str, tuple[float, float, float]] = {}
        self._live_masses: dict[str, float] = {}
        """Masses set while running, by test object path: authored to the stage at stop."""
        self._pending_masses: dict[str, float] = {}
        """Masses not yet applied to the Newton model, by rigid body path."""
        self._physics_interface = None
        self._pre_step_subscription = None
        self._viewport_moves: ViewportMoves | None = None
        self._sensor: HydroelasticTactileSensor | None = None
        self._bound_model = None
        self._surface = None
        self._shape_kh: np.ndarray | None = None
        self._force_paths: list[str] = []
        self._force_bodies: wp.array | None = None
        self._force_values: wp.array | None = None
        self._forces_dirty = True

    @property
    def is_loaded(self) -> bool:
        """True once the scene is loaded."""
        return self._scene_loaded

    @property
    def is_running(self) -> bool:
        """True while the scenario processes physics steps."""
        return self._physics_interface is not None

    @property
    def is_playing(self) -> bool:
        """True while the timeline plays."""
        return self._timeline.is_playing()

    @property
    def sensor_path(self) -> str:
        """USD path of the sensor."""
        return self.SENSOR_PATH

    @property
    def grid(self) -> TactileGrid | None:
        """Tactile grid of the pad, once the sensor is bound to the Newton model."""
        return self._sensor.grid if self._sensor is not None else None

    def pad_grid(self) -> TactileGrid:
        """Tactile grid of the pad of the loaded sensor, or of the sensor asset before a scene is loaded."""
        stage = stage_utils.get_current_stage(backend="usd") if self._scene_loaded else None
        pad = stage.GetPrimAtPath(usd.pad_path(self.SENSOR_PATH)) if stage is not None else None
        if pad is None or not pad.IsValid():
            asset = Usd.Stage.Open(str(self.profile.asset_path))
            pad = asset.GetPrimAtPath(usd.pad_path(str(asset.GetDefaultPrim().GetPath())))
        points = np.asarray(UsdGeom.Mesh(pad).GetPointsAttr().Get())
        return TactileGrid.from_pad_points(points, self._cell_size)

    @property
    def physics_rate(self) -> float | None:
        """Physics steps per second of the running simulation [Hz]."""
        newton_stage = newton_physics.acquire_stage()
        if newton_stage is None or not newton_stage.initialized or newton_stage.model is None:
            return None
        return 1.0 / newton_stage.sim_dt

    async def load_async(self) -> None:
        """Create a new stage with the physics scene and the sensor."""
        self.clear()
        if not SimulationManager.switch_physics_engine("newton"):
            raise RuntimeError("The Newton physics engine is not available. Enable isaacsim.physics.newton.")
        if not self.profile.asset_path.exists():
            raise FileNotFoundError(f"Sensor USD does not exist: {self.profile.asset_path}")
        context = omni.usd.get_context()
        result = await context.new_stage_async()
        success = bool(result[0]) if isinstance(result, tuple) else bool(result)
        stage = context.get_stage()
        if not success or stage is None:
            raise RuntimeError("Failed to create a new stage.")

        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, self.WORLD_PATH).GetPrim())
        usd.define_physics_scene(stage, self.PHYSICS_SCENE_PATH, self._physics_scene)
        usd.add_sensor(stage, self.SENSOR_PATH, str(self.profile.asset_path), self.profile.hidden_prims)
        usd.define_physics_material(stage, self.TEST_OBJECT_MATERIAL_PATH, self._test_object.friction)
        SimulationManager.set_default_physics_scene(self.PHYSICS_SCENE_PATH)
        self._scene_loaded = True
        self._set_viewport_lighting_mode()
        await omni.kit.app.get_app().next_update_async()
        self._set_viewport_clipping_range()
        self._view_sensor()

    def start(self) -> None:
        """Configure Newton and start the simulation; tactile processing binds on the first physics step."""
        if not self._scene_loaded:
            raise RuntimeError("Load the scene before starting the simulation.")
        if self.is_running:
            return
        pad = self._get_stage().GetPrimAtPath(usd.pad_path(self.SENSOR_PATH))
        face_area = float(pad.GetAttribute("newton:sdfTargetVoxelSize").Get()) ** 2
        newton_physics.configure_newton(
            newton_physics.NewtonConfig(
                solver_cfg=newton_physics.MuJoCoSolverConfig(
                    nconmax=self.MAX_CONTACTS, njmax=self.ROWS_PER_CONTACT * self.MAX_CONTACTS
                ),
                collision_cfg=newton_physics.CollisionConfig(
                    rigid_contact_max=self.MAX_CONTACTS,
                    hydroelastic=newton_physics.HydroelasticConfig(
                        # Every face of a contact patch is a contact of its own: the patch's springs then integrate
                        # the pressure field. Newton's reduction to a few contacts picks them by pose, so with stiff
                        # springs the patch's moment jumps from step to step and objects rock at rest.
                        reduce_contacts=False,
                        # Contacts just ahead of touch stand for one face too (Newton's default is meant for
                        # reduced patches, and would make each of them as stiff as a whole patch).
                        margin_contact_area=face_area,
                        output_contact_surface=True,
                    ),
                ),
            )
        )
        # Subscribe on the Newton interface rather than SimulationManager: its step events start with the very
        # first physics step, so the stiffness correction is in place before objects land on the pad.
        interface = newton_physics.acquire_physics_interface()
        interface.subscribe_physics_step_events(self._on_physics_step)
        self._physics_interface = interface
        # Before every step: bodies moved with the viewport's transform gizmo go where they were moved.
        self._pre_step_subscription = (
            omni.physics.core.get_physics_simulation_interface().subscribe_physics_on_step_events(
                True, 0, self._on_pre_physics_step
            )
        )
        self._timeline.play()

    def stop(self) -> None:
        """Stop the simulation and release the sensor."""
        if self._physics_interface is not None:
            self._physics_interface.unsubscribe_physics_step_events(self._on_physics_step)
            self._physics_interface = None
        self._pre_step_subscription = None
        if self._timeline.is_playing():
            self._timeline.stop()
        self._unbind()
        self._author_live_masses()

    def clear(self) -> None:
        """Stop and forget the loaded scene."""
        self.stop()
        self._scene_loaded = False
        self._test_object_index = 0
        self._applied_forces.clear()

    @property
    def idle_counts(self) -> int:
        """Taxel counts without load."""
        return self.profile.idle_counts

    def read_frame(self) -> TactileFrame | None:
        """The sensor's latest reading, or None before the first physics step."""
        if self._sensor is None:
            return None
        return self._sensor.read()

    def read_contact_surface(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Penetrating hydroelastic contact surface triangles of the last step.

        Returns:
            World-frame ``vertices[N, 3, 3]`` and ``pressure[N]`` [Pa], for every hydroelastic pair, not only pad
            contacts; None before the first physics step.
        """
        if self._surface is None or self._shape_kh is None:
            return None
        surface = self._surface
        count = min(int(surface.face_contact_count.numpy()[0]), surface.max_num_face_contacts)
        if count == 0:
            return np.empty((0, 3, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
        vertices = surface.contact_surface_point[: 3 * count].numpy().reshape(count, 3, 3)
        depth = surface.contact_surface_depth[:count].numpy()
        pairs = surface.contact_surface_shape_pair[:count].numpy()
        # As in the tactile splatting: the depth belongs to the second shape of the pair.
        pressure = -depth * self._shape_kh[pairs[:, 1]]
        penetrating = depth < 0.0
        return vertices[penetrating], pressure[penetrating]

    # ------------------------------------------------------------------ physics step

    def _on_pre_physics_step(self, _dt: float, _context: Any) -> None:
        newton_stage = newton_physics.acquire_stage()
        if newton_stage is None or newton_stage.model is None or newton_stage.model is not self._bound_model:
            return
        if self._viewport_moves is not None:
            self._viewport_moves.apply(newton_stage)
        if self._pending_masses:
            self._apply_masses(newton_stage)

    def _apply_masses(self, newton_stage: Any) -> None:
        """Give bodies their new masses in the running simulation, keeping their shape of inertia."""
        model = newton_stage.model
        labels = list(model.body_label)
        mass = model.body_mass.numpy()
        inv_mass = model.body_inv_mass.numpy()
        inertia = model.body_inertia.numpy()
        inv_inertia = model.body_inv_inertia.numpy()
        for path, value in self._pending_masses.items():
            if path not in labels:
                continue
            body = labels.index(path)
            ratio = value / mass[body]
            mass[body] = value
            inv_mass[body] = 1.0 / value
            inertia[body] *= ratio
            inv_inertia[body] /= ratio
        self._pending_masses.clear()
        model.body_mass.assign(mass)
        model.body_inv_mass.assign(inv_mass)
        model.body_inertia.assign(inertia)
        model.body_inv_inertia.assign(inv_inertia)
        newton_stage.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        # The solver recomputes its mass-dependent constants and invalidates its cached contact parameters; the
        # captured CUDA graph of the step still replays the old contact path, so have it captured again.
        newton_stage.graph = None

    def _on_physics_step(self, dt: float) -> None:
        newton_stage = newton_physics.acquire_stage()
        if newton_stage is None or not newton_stage.initialized or newton_stage.model is None:
            return
        if newton_stage.model is not self._bound_model:
            self._bind(newton_stage)
        if self._sensor is None:
            return
        # Newton may rebuild its collision pipeline on re-initialization; keep the stiffness correction in place.
        ifx_tactile_core.install(newton_stage)
        self._sensor.update(newton_stage.state_0, newton_stage.contacts, self._surface, dt)
        self._apply_test_forces(newton_stage)

    def _bind(self, newton_stage: Any) -> None:
        self._unbind()
        model = newton_stage.model
        self._bound_model = model
        pad_path = usd.pad_path(self.SENSOR_PATH)
        labels = list(model.shape_label)
        if pad_path not in labels:
            carb.log_error(f"Hydroelastic pad shape {pad_path} is not part of the Newton model.")
            return
        pad_points = np.asarray(UsdGeom.Mesh(self._get_stage().GetPrimAtPath(pad_path)).GetPointsAttr().Get())
        grid = TactileGrid.from_pad_points(pad_points, self._cell_size)
        self._sensor = HydroelasticTactileSensor(
            model, [labels.index(pad_path)], grid, taxels=self.profile.taxels, readout=self.profile.readout
        )
        hydroelastic = newton_stage.collision_pipeline.narrow_phase.hydroelastic_sdf
        self._surface = hydroelastic.get_contact_surface() if hydroelastic is not None else None
        self._shape_kh = model.shape_material_kh.numpy()
        body_labels = list(model.body_label)
        self._force_paths = [path for path in body_labels if path.startswith(f"{self.TEST_OBJECTS_PATH}/")]
        self._force_bodies = wp.array(
            [body_labels.index(path) for path in self._force_paths], dtype=wp.int32, device=model.device
        )
        self._force_values = wp.zeros(len(self._force_paths), dtype=wp.vec3, device=model.device)
        self._forces_dirty = True
        self._viewport_moves = ViewportMoves(newton_stage, self._get_stage())
        # A model built while running (Newton rebuilds it after stage edits) has the masses of the stage.
        stage = self._get_stage()
        for path, mass in self._live_masses.items():
            body = _rigid_body(stage.GetPrimAtPath(path)) if stage.GetPrimAtPath(path).IsValid() else None
            if body is not None:
                self._pending_masses[str(body.GetPath())] = mass

    def _unbind(self) -> None:
        if self._viewport_moves is not None:
            self._viewport_moves.release()
        self._viewport_moves = None
        self._sensor = None
        self._bound_model = None
        self._surface = None
        self._shape_kh = None
        self._force_paths = []
        self._force_bodies = None
        self._force_values = None

    def _apply_test_forces(self, newton_stage: Any) -> None:
        if self._sensor is None or self._force_bodies is None or self._force_values is None:
            return
        if self._force_bodies.shape[0] == 0:
            return
        if self._forces_dirty:
            # Forces are keyed by test object; asset objects carry their rigid body on a child prim.
            depth = self.TEST_OBJECTS_PATH.count("/") + 2
            objects = ["/".join(path.split("/")[:depth]) for path in self._force_paths]
            values = [self._applied_forces.get(path, (0.0, 0.0, 0.0)) for path in objects]
            self._force_values.assign(np.asarray(values, dtype=np.float32))
            self._forces_dirty = False
        # Forces written after a step act during the next step; Newton clears body_f after every step.
        wp.launch(
            kernels.apply_pad_frame_forces,
            dim=self._force_bodies.shape[0],
            inputs=[
                self._force_bodies,
                self._force_values,
                newton_stage.state_0.body_q,
                newton_stage.model.shape_body,
                self._sensor.pad_shapes[0],
            ],
            outputs=[newton_stage.state_0.body_f],
            device=newton_stage.model.device,
        )

    # ------------------------------------------------------------------ test objects

    def spawn_test_object(self, kind: str) -> str:
        """Spawn a simple shape (one of ``usd.SIMPLE_SHAPES``) or an asset object (by its label)."""
        stage = self._get_editable_stage()
        material = UsdShade.Material(stage.GetPrimAtPath(self.TEST_OBJECT_MATERIAL_PATH))
        UsdGeom.Scope.Define(stage, self.TEST_OBJECTS_PATH)
        name = kind.replace(" ", "_")
        while True:
            self._test_object_index += 1
            path = f"{self.TEST_OBJECTS_PATH}/{name[0].upper()}{name[1:]}_{self._test_object_index:03d}"
            if not stage.GetPrimAtPath(path).IsValid():
                break
        assets = {asset.label: asset for asset in usd.ASSET_OBJECTS}
        if kind in assets:
            asset = assets[kind]
            prim = usd.add_asset_object(
                stage, path, get_assets_root_path() + asset.url, asset.rotation_xyz, material, self._test_object
            )
        else:
            prim = usd.add_test_object(stage, path, kind, self._test_object_size, material, self._test_object)
        self._place_above_pad(stage, prim)
        return path

    def remove_test_object(self, path: str) -> None:
        """Remove a test object (while stopped)."""
        stage = self._get_editable_stage()
        if not path.startswith(f"{self.TEST_OBJECTS_PATH}/") or not stage.GetPrimAtPath(path).IsValid():
            raise ValueError(f"'{path}' is not a test object.")
        stage.RemovePrim(path)
        self._applied_forces.pop(path, None)

    def get_test_objects(self) -> list[TestObjectState]:
        """The test objects of the scene."""
        stage = stage_utils.get_current_stage(backend="usd") if self._scene_loaded else None
        scope = stage.GetPrimAtPath(self.TEST_OBJECTS_PATH) if stage is not None else None
        if scope is None or not scope.IsValid():
            return []
        objects = []
        for prim in scope.GetChildren():
            body = _rigid_body(prim)
            if body is None:
                continue
            path = str(prim.GetPath())
            mass = self._live_masses.get(path, UsdPhysics.MassAPI(body).GetMassAttr().Get())
            objects.append(
                TestObjectState(
                    path=path,
                    label=prim.GetName(),
                    mass=float(mass) if mass is not None else float("nan"),
                    applied_force=self._applied_forces.get(path, (0.0, 0.0, 0.0)),
                )
            )
        return objects

    def set_test_object_mass(self, path: str, mass: float) -> None:
        """Set a test object's mass [kg]; while running, the simulation takes it at the next step."""
        if not self._scene_loaded:
            raise RuntimeError("Load the scene first.")
        prim = self._get_stage().GetPrimAtPath(path)
        body = _rigid_body(prim) if prim.IsValid() else None
        if body is None:
            raise ValueError(f"'{path}' is not a test object.")
        mass = max(1.0e-6, float(mass))
        if self.is_running:
            # Authoring the stage now would make Newton rebuild its model; the stage gets the mass at stop.
            self._live_masses[path] = mass
            self._pending_masses[str(body.GetPath())] = mass
        else:
            UsdPhysics.MassAPI(body).GetMassAttr().Set(mass)

    def _author_live_masses(self) -> None:
        self._pending_masses.clear()
        if not self._live_masses:
            return
        stage = stage_utils.get_current_stage(backend="usd") if self._scene_loaded else None
        for path, mass in self._live_masses.items():
            prim = stage.GetPrimAtPath(path) if stage is not None else None
            body = _rigid_body(prim) if prim is not None and prim.IsValid() else None
            if body is not None:
                UsdPhysics.MassAPI(body).GetMassAttr().Set(mass)
        self._live_masses.clear()

    def set_applied_force(self, path: str, force: tuple[float, float, float]) -> None:
        """Set the (shear x, shear y, normal push) force [N] applied to a test object in the pad frame."""
        self._applied_forces[path] = (float(force[0]), float(force[1]), float(force[2]))
        self._forces_dirty = True

    # ------------------------------------------------------------------ pad material

    def get_pad_material(self) -> PadMaterial | None:
        """The pad's material as authored on the stage."""
        stage = stage_utils.get_current_stage(backend="usd") if self._scene_loaded else None
        if stage is None:
            return None
        pad = stage.GetPrimAtPath(usd.pad_path(self.SENSOR_PATH))
        material = _physics_material(pad) if pad.IsValid() else None
        if material is None:
            return None
        return PadMaterial(
            stiffness=float(pad.GetAttribute("newton:hydroelasticStiffness").Get()),
            friction=float(material.GetAttribute("physics:dynamicFriction").Get()),
        )

    def set_pad_material(self, material: PadMaterial) -> None:
        """Author the pad's material (while stopped)."""
        stage = self._get_editable_stage()
        pad = stage.GetPrimAtPath(usd.pad_path(self.SENSOR_PATH))
        pad.GetAttribute("newton:hydroelasticStiffness").Set(max(1.0, float(material.stiffness)))
        material_prim = _physics_material(pad)
        if material_prim is None:
            raise RuntimeError("The sensor pad has no physics material.")
        friction = max(0.0, float(material.friction))
        material_prim.GetAttribute("physics:staticFriction").Set(friction)
        material_prim.GetAttribute("physics:dynamicFriction").Set(friction)

    # ------------------------------------------------------------------ helpers

    def _get_stage(self) -> Usd.Stage:
        stage = stage_utils.get_current_stage(backend="usd")
        if stage is None:
            raise RuntimeError("No USD stage is available.")
        return stage

    def _get_editable_stage(self) -> Usd.Stage:
        if not self._scene_loaded:
            raise RuntimeError("Load the scene first.")
        if self.is_running:
            raise RuntimeError("Stop the simulation before editing the scene; Newton builds its model at start.")
        return self._get_stage()

    def _place_above_pad(self, stage: Usd.Stage, prim: Usd.Prim) -> None:
        """Rest the object's bounds just above the pad, at the free spot along its long axis closest to its center.

        Objects are never stacked: contacts between near-rigid test objects are too stiff for the physics rate.
        """
        pad = stage.GetPrimAtPath(usd.pad_path(self.SENSOR_PATH))
        points = np.asarray(UsdGeom.Mesh(pad).GetPointsAttr().Get(), dtype=np.float64)
        center = 0.5 * (points.min(axis=0) + points.max(axis=0))
        pad_to_world = UsdGeom.XformCache().GetLocalToWorldTransform(pad)
        purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide]
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
        others = [
            cache.ComputeWorldBound(other).ComputeAlignedRange()
            for other in stage.GetPrimAtPath(self.TEST_OBJECTS_PATH).GetChildren()
            if other != prim
        ]
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        half = 0.5 * (bounds.GetMax() - bounds.GetMin()) + Gf.Vec3d(1.0, 1.0, 0.0) * 0.5 * self.TEST_OBJECT_GAP
        bottom = Gf.Vec3d(bounds.GetMidpoint()[0], bounds.GetMidpoint()[1], bounds.GetMin()[2])
        # The object's footprint must stay on the pad along its long axis, or it tips off the end.
        reach = max(0.0, 0.5 * (points[:, 1].max() - points[:, 1].min()) - half[1])
        offsets = np.arange(0.0, reach + 1.0e-9, self.TEST_OBJECT_GAP)
        for offset in sorted(np.concatenate([offsets, -offsets[1:]]), key=abs):
            target = pad_to_world.Transform(Gf.Vec3d(center[0], center[1] + offset, points[:, 2].max() + 5.0e-5))
            if not any(_overlaps_xy(target, half, other) for other in others):
                break
        else:
            stage.RemovePrim(prim.GetPath())
            raise RuntimeError("No free spot on the pad")
        UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(Gf.Vec3d(target - bottom))

    def _set_viewport_lighting_mode(self) -> None:
        try:
            omni.kit.commands.execute("SetLightingMenuMode", lighting_mode="Grey Studio", usd_context_name="")
        except Exception as exc:
            carb.log_warn(f"Failed to set viewport lighting to Grey Studio: {exc}")

    def _set_viewport_clipping_range(self) -> None:
        try:
            viewport = get_active_viewport()
            if viewport is None:
                return
            stage = self._get_stage()
            camera = UsdGeom.Camera(stage.GetPrimAtPath(viewport.camera_path))
            if camera:
                # Kit's viewport cameras are defined in the session layer, which overrides the root layer.
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    camera.GetClippingRangeAttr().Set(Gf.Vec2f(*self.VIEWPORT_CLIPPING_RANGE))
        except Exception as exc:
            carb.log_warn(f"Failed to set the viewport camera clipping range: {exc}")

    def _view_sensor(self) -> None:
        """Point the viewport camera at the sensor from the front, above the connector side."""
        try:
            viewport = get_active_viewport()
            stage = self._get_stage()
            camera = stage.GetPrimAtPath(viewport.camera_path) if viewport is not None else None
            if camera is None or not camera.IsA(UsdGeom.Camera):
                return
            purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes).ComputeWorldBound(
                stage.GetPrimAtPath(self.SENSOR_PATH)
            )
            box = bounds.ComputeAlignedRange()
            target = box.GetMidpoint()
            radius = 0.5 * box.GetSize().GetLength()
            lens = UsdGeom.Camera(camera).GetCamera()
            half_fov = math.radians(
                0.5 * min(lens.GetFieldOfView(Gf.Camera.FOVHorizontal), lens.GetFieldOfView(Gf.Camera.FOVVertical))
            )
            distance = self.VIEW_MARGIN * radius / math.sin(half_fov)
            eye = target + Gf.Vec3d(*self.profile.view_direction).GetNormalized() * distance
            camera_to_world = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                omni.kit.commands.execute(
                    "TransformPrimCommand", path=str(camera.GetPath()), new_transform_matrix=camera_to_world
                )
                camera.CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
                    Gf.Vec3d(0.0, 0.0, -distance)
                )
        except Exception as exc:
            carb.log_warn(f"Failed to point the viewport at the sensor: {exc}")


def _overlaps_xy(center: Gf.Vec3d, half: Gf.Vec3d, other: Gf.Range3d) -> bool:
    return all(
        center[axis] - half[axis] < other.GetMax()[axis] and center[axis] + half[axis] > other.GetMin()[axis]
        for axis in (0, 1)
    )


def _physics_material(pad: Usd.Prim) -> Usd.Prim | None:
    """The physics material bound to the pad."""
    material, _relationship = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial("physics")
    return material.GetPrim() if material else None


def _rigid_body(prim: Usd.Prim) -> Usd.Prim | None:
    """The test object's rigid body: the prim itself (simple shapes) or a descendant (asset objects)."""
    for candidate in Usd.PrimRange(prim):
        if candidate.HasAPI(UsdPhysics.RigidBodyAPI):
            return candidate
    return None
