# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Franka demo: a Franka Panda with a tactile sensor on each finger picks and places an object.

Any sensor extension can run it with its profile: the sensor is mounted on each finger's contact face from the extent
of its asset, and the grasp point is the center of its taxel array. The extension needs Isaac Sim's robot motion
extensions (``isaacsim.robot_motion.cumotion``, ``isaacsim.robot_motion.examples`` and
``isaacsim.robot_motion.experimental.motion_generation``) in its dependencies; this module imports them, so the core
extension does not import it.

The gripper closes until the sensors feel the commanded grip force and keeps that force while carrying the object
(:class:`TactileGripController`); Isaac Sim's RMPflow pick-and-place state machine moves the arm. Everything runs on
Newton at 1 kHz: the sensors are read after every physics step and the controllers run every
``CONTROL_PERIOD_STEPS`` steps, on the latest readings.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import carb
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.physics.newton as newton_physics
import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
import warp as wp
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import RmpFlowController, load_cumotion_supported_robot
from isaacsim.robot_motion.examples.manipulation import (
    GripperCommand,
    JointGripperController,
    ManipulationScenario,
    PickPlaceController,
    PickPlacePhase,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

import ifx_tactile_core
from ifx_tactile_core import HydroelasticTactileSensor, TactileFrame, TactileGrid

from . import usd
from .franka_objects import OBJECTS, DemoObject
from .profile import SensorProfile

ROBOT_PATH = "/World/Franka"
OBJECT_PATH = "/World/Object"
MARKERS_PATH = "/World/Markers"
GROUND_PATH = "/World/ground_plane"
PHYSICS_SCENE_PATH = "/PhysicsScene"
MATERIAL_PATH = "/World/Materials/object"
FINGERS = ("panda_leftfinger", "panda_rightfinger")
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")

# The Franka's finger links ("alternatefinger" variant): the contact face is the plane y = -0.5 mm (left finger) or
# +0.5 mm (right finger), 21 mm wide, from the knuckle at z = 0 to the fingertip at z = 54 mm. The sensor lies on that
# face, its pad facing the other finger, its long axis (+Y) along the finger towards the fingertip and the end of its
# case at the fingertip.
FINGER_FACE = 0.5e-3
FINGERTIP = 54.0e-3
HAND_TO_FINGER_Z = 0.0584
"""The finger links' origin below the hand frame [m]."""
FINGERTIP_CLEARANCE = 3.0e-3
"""Height of the fingertips above the ground at the grasp [m]."""


@dataclass(frozen=True)
class SensorExtent:
    """Where the sensor's case ends, in the sensor frame [m]."""

    back: float
    """Depth of the case below the sensor frame (along -Z)."""
    top: float
    """Extent of the case along +Y from the sensor frame."""


def sensor_extent(profile: SensorProfile) -> SensorExtent:
    """The extent of the sensor's asset, read from its bounding box."""
    stage = Usd.Stage.Open(str(profile.asset_path))
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes).ComputeWorldBound(stage.GetDefaultPrim())
    box = bounds.ComputeAlignedRange()
    return SensorExtent(back=-float(box.GetMin()[2]), top=float(box.GetMax()[1]))


def finger_sensor_mounts(profile: SensorProfile) -> dict[str, Gf.Matrix4d]:
    """The sensor frame in each finger link's frame (rows: the sensor's axes and origin)."""
    extent = sensor_extent(profile)
    offset, along = FINGER_FACE + extent.back, FINGERTIP - extent.top
    return {
        "panda_leftfinger": Gf.Matrix4d((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, -offset, along, 1)),
        "panda_rightfinger": Gf.Matrix4d((-1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, offset, along, 1)),
    }


def taxel_center_below_fingertip(profile: SensorProfile) -> float:
    """Distance from the fingertips to the center of the taxel array, along the fingers [m]."""
    return sensor_extent(profile).top - float(np.mean(profile.taxels.centers()[..., 1]))


def taxel_center_below_hand(profile: SensorProfile) -> float:
    """Distance from the hand frame to the center of the taxel array, along the fingers [m]."""
    return HAND_TO_FINGER_Z + FINGERTIP - taxel_center_below_fingertip(profile)


def grasp_height(profile: SensorProfile) -> float:
    """Height of the grasp point (the taxel array's center) above the ground [m]: the fingertips just clear it."""
    return taxel_center_below_fingertip(profile) + FINGERTIP_CLEARANCE


PICK_XY = (0.45, -0.12)
PLACE_XY = (0.45, 0.18)


@dataclass(frozen=True)
class DemoSettings:
    """Settings of the demo that apply at the next start."""

    object_index: int = 0
    grip_force: float = 2.0
    """Grip force each finger's sensor is to feel [N]."""
    repeat: bool = True
    """Carry the object back and forth until stopped."""


class DemoState(Enum):
    """What the demo is doing."""

    EMPTY = "Not loaded"
    LOADED = "Loaded"
    STARTING = "Starting"
    RUNNING = "Running"
    DONE = "Done"
    FAILED = "Failed"


# ---------------------------------------------------------------------------------------------------- grip control


class TactileGripController(mg.BaseController):
    """Closes the gripper until both finger sensors feel the grip force, then holds that force.

    Closing: the finger targets move in at ``closing_speed`` until either sensor reports contact. Holding: the targets
    follow the force error (an integral controller on the sensed normal force, scaled by the finger drive's
    stiffness), so the grip force stays at the set point while the object is lifted, carried and set down. Used for
    every phase in which the pick-and-place state machine closes the gripper.
    """

    CONTACT_FORCE = 0.05
    """Sensed force that ends the closing motion [N]."""
    SETTLED = 0.15
    """Relative force error within which the grasp counts as complete."""
    SETTLE_TIME = 0.15
    """[s]"""

    def __init__(
        self,
        *,
        robot_joint_space: list[str],
        read_forces: Callable[[], tuple[float, float] | None],
        grip_force: Callable[[], float],
        drive_stiffness: float,
        closing_speed: float = 0.03,
        gain: float = 8.0,
        closed: float = 0.0,
    ) -> None:
        self._joint_space = list(robot_joint_space)
        self._read_forces = read_forces
        self._grip_force = grip_force
        self._stiffness = float(drive_stiffness)
        self._closing_speed = float(closing_speed)
        self._gain = float(gain)
        self._closed = float(closed)
        self._target: np.ndarray | None = None
        self._holding = False
        self._last_time: float | None = None
        self._settled_since: float | None = None

    @property
    def holding(self) -> bool:
        """True once the sensors felt the object."""
        return self._holding

    def reset(
        self,
        estimated_state: mg.RobotState,
        setpoint_state: mg.RobotState | None,  # noqa: ARG002
        t: float,
        **_: Any,
    ) -> bool:
        """Start closing from the measured finger positions, or keep holding if the sensors feel the object."""
        positions = _finger_positions(estimated_state)
        if positions is None:
            return False
        if self._target is None or not self._in_contact():
            self._target = positions
            self._holding = False
        self._last_time = float(t)
        self._settled_since = None
        return True

    def release(self) -> None:
        """Forget the grasp (the gripper opened)."""
        self._target = None
        self._holding = False

    def forward(
        self,
        estimated_state: mg.RobotState,
        setpoint_state: mg.RobotState | None,  # noqa: ARG002
        t: float,
        **_: Any,
    ) -> mg.RobotState:
        """Finger position targets."""
        dt = 0.0 if self._last_time is None else max(0.0, float(t) - self._last_time)
        self._last_time = float(t)
        if self._target is None:
            positions = _finger_positions(estimated_state)
            self._target = positions if positions is not None else np.zeros(2)
        if not self._holding:
            positions = _finger_positions(estimated_state)
            if self._in_contact() and positions is not None:
                # Squeeze from where the fingers touched: the drive's spring then gives about the grip force, and
                # the force control only trims it (the closing target is already past the object by then).
                self._holding = True
                self._target = positions - self._grip_force() / self._stiffness
            else:
                self._target = np.maximum(self._target - self._closing_speed * dt, self._closed)
        if self._holding:
            forces = self._read_forces()
            if forces is not None:
                error = self._grip_force() - float(np.mean(forces))
                self._target = self._target - self._gain * error / self._stiffness * dt
                if abs(error) <= self.SETTLED * self._grip_force():
                    self._settled_since = t if self._settled_since is None else self._settled_since
                else:
                    self._settled_since = None
        return mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=self._joint_space,
                positions=(list(FINGER_JOINTS), wp.array(self._target, dtype=wp.float32, device="cpu")),
            )
        )

    def is_complete(self, estimated_state: mg.RobotState) -> bool:  # noqa: ARG002
        """True once the grip force has settled at its set point."""
        return (
            self._holding
            and self._settled_since is not None
            and (self._last_time or 0.0) - self._settled_since >= self.SETTLE_TIME
        )

    def _in_contact(self) -> bool:
        forces = self._read_forces()
        return forces is not None and min(forces) >= self.CONTACT_FORCE


def _finger_positions(state: mg.RobotState) -> np.ndarray | None:
    joints = state.joints
    if joints is None or joints.positions is None or not set(FINGER_JOINTS).issubset(joints.position_names):
        return None
    positions = joints.positions.numpy()
    return np.asarray([positions[joints.position_names.index(name)] for name in FINGER_JOINTS], dtype=np.float64)


def _set_lathe_mesh(mesh: UsdGeom.Mesh, r: np.ndarray, z: np.ndarray, segments: int = 96) -> None:
    """A closed mesh of revolution about Z: the outline ``(r, z)`` from the bottom to the top, with flat ends."""
    phi = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    side = np.concatenate([np.column_stack([ri * ring, np.full(segments, zi)]) for ri, zi in zip(r, z, strict=True)])
    points = np.vstack([side, [[0.0, 0.0, z[0]], [0.0, 0.0, z[-1]]]])
    bottom, top = len(side), len(side) + 1
    faces: list[list[int]] = []
    for i in range(len(z) - 1):
        for j in range(segments):
            k = (j + 1) % segments
            faces.append([i * segments + j, i * segments + k, (i + 1) * segments + k, (i + 1) * segments + j])
    last = (len(z) - 1) * segments
    faces += [[bottom, (j + 1) % segments, j] for j in range(segments)]
    faces += [[top, last + j, last + (j + 1) % segments] for j in range(segments)]
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points.astype(float)])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    extent = float(r.max())
    mesh.CreateExtentAttr([Gf.Vec3f(-extent, -extent, float(z[0])), Gf.Vec3f(extent, extent, float(z[-1]))])


# ---------------------------------------------------------------------------------------------------- the demo


class FrankaTactileDemo:
    """Builds the demo scene, runs it on Newton and reads both finger sensors after every physics step."""

    PHYSICS_RATE = 1000
    CONTROL_PERIOD_STEPS = 10
    """Physics steps per controller update (100 Hz)."""
    MAX_CONTACTS = 65536
    ROWS_PER_CONTACT = 3
    ARM_STIFFNESS, ARM_DAMPING, ARM_ARMATURE = 650.0, 100.0, 0.1  # [N m/rad], [N m s/rad], [kg m^2]
    FINGER_STIFFNESS, FINGER_DAMPING, FINGER_ARMATURE = 650.0, 100.0, 0.5  # [N/m], [N s/m], [kg]
    FINGER_MAX_FORCE = 40.0
    """Effort limit of each finger drive [N]."""
    OPEN_POSITION = 0.04

    def __init__(
        self, profile: SensorProfile, *, cell_size: float = 1.0e-4, objects: tuple[DemoObject, ...] = OBJECTS
    ) -> None:
        self.profile = profile
        self.objects = objects
        """The objects to choose from."""
        self._cell_size = float(cell_size)
        self.settings = DemoSettings()
        self.state = DemoState.EMPTY
        self.message = ""
        self.cycles = 0
        """Objects placed since the start."""
        self._timeline = omni.timeline.get_timeline_interface()
        self._scenario: ManipulationScenario | None = None
        self._controller: PickPlaceController | None = None
        self._grip: TactileGripController | None = None
        self._object: RigidPrim | None = None
        self._goal: mg.RobotState | None = None
        self._pick_xy = PICK_XY
        self._place_xy = PLACE_XY
        self._physics_interface = None
        self._sensor: HydroelasticTactileSensor | None = None
        self._bound_model = None
        self._surface = None
        self._steps = 0
        self._time = 0.0
        self._frames: tuple[TactileFrame, TactileFrame] | None = None
        self._phase: PickPlacePhase | None = None
        self.on_phase_changed: Callable[[PickPlacePhase], None] | None = None
        center_y = 0.5 * (PICK_XY[1] + PLACE_XY[1])
        self.camera_view: tuple[tuple[float, ...], tuple[float, ...], float] = (
            (1.05, center_y - 0.40, 0.42),
            (0.40, center_y, 0.12),
            18.15,
        )
        """The viewport camera set at load: eye, target [m] and focal length [mm]. In front of the robot, to the
        side and above: both spots, the gripper and its sensors."""

    # ------------------------------------------------------------------ scene

    @property
    def is_loaded(self) -> bool:
        """True once the scene is loaded."""
        return self.state is not DemoState.EMPTY

    @property
    def is_running(self) -> bool:
        """True while the demo processes physics steps."""
        return self._physics_interface is not None

    @property
    def demo_object(self) -> DemoObject:
        """The object picked at the next start."""
        return self.objects[self.settings.object_index]

    @property
    def phase(self) -> PickPlacePhase | None:
        """The pick-and-place phase, while running."""
        return self._phase

    @property
    def sim_time(self) -> float:
        """Simulation time since the start [s]."""
        return self._time

    def frames(self) -> tuple[TactileFrame, TactileFrame] | None:
        """The latest readings of the left and right finger sensors."""
        return self._frames

    def object_position(self) -> np.ndarray | None:
        """World position of the object's center [m], while running."""
        if self._object is None or not self.is_running:
            return None
        return self._object.get_world_poses()[0].numpy()[0].astype(np.float64)

    def object_height(self) -> float | None:
        """Height of the object's center above the ground [m], while running."""
        position = self.object_position()
        return None if position is None else float(position[2])

    async def load_async(self) -> None:
        """Create a new stage with the Franka, its finger sensors, the object and the place marker."""
        self.stop()
        if not SimulationManager.switch_physics_engine("newton"):
            raise RuntimeError("The Newton physics engine is not available. Enable isaacsim.physics.newton.")
        context = omni.usd.get_context()
        result = await context.new_stage_async()
        if not (bool(result[0]) if isinstance(result, tuple) else bool(result)) or context.get_stage() is None:
            raise RuntimeError("Failed to create a new stage.")
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        usd.define_physics_scene(
            stage, PHYSICS_SCENE_PATH, usd.PhysicsSceneConfig(time_steps_per_second=self.PHYSICS_RATE)
        )
        SimulationManager.set_default_physics_scene(PHYSICS_SCENE_PATH)
        scenario = ManipulationScenario("franka", robot_prim_path=ROBOT_PATH)
        scenario.setup_scene()
        await omni.kit.app.get_app().next_update_async()
        self._configure_robot(stage)
        for finger, transform in finger_sensor_mounts(self.profile).items():
            usd.mount_sensor(
                stage,
                f"{ROBOT_PATH}/{finger}/tactile_sensor",
                str(self.profile.asset_path),
                transform,
                self.profile.hidden_prims,
            )
        self._scenario = scenario
        self._pick_xy, self._place_xy = PICK_XY, PLACE_XY
        self._build_object(stage)
        self.state = DemoState.LOADED
        self.message = ""
        for _ in range(3):  # the viewport takes the new stage's camera over a few updates
            await omni.kit.app.get_app().next_update_async()
        self._set_camera()

    def set_settings(self, settings: DemoSettings) -> None:
        """Change the settings; a new object applies to the loaded scene at once (while stopped)."""
        changed_object = settings.object_index != self.settings.object_index
        self.settings = settings
        if changed_object and self.is_loaded and not self.is_running:
            self._build_object(omni.usd.get_context().get_stage())

    def pad_paths(self) -> list[str]:
        """USD paths of the left and right sensors' pads."""
        return [usd.pad_path(f"{ROBOT_PATH}/{finger}/tactile_sensor/sensor") for finger in FINGERS]

    def _configure_robot(self, stage: Usd.Stage) -> None:
        """Joint drives, armature and gravity compensation for Newton (as in Newton's Panda hydroelastic example).

        The asset's arm drives (about 23 000 N m/rad) snap the arm to every RMPflow target and shake the hand; softer
        drives with armature move it smoothly, and gravity compensation keeps them on target. The asset drives one
        finger (7.2 N) and couples the other through a PhysX-only mimic joint, so both fingers get a drive.
        """
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.CreateAttribute("mjc:gravcomp", Sdf.ValueTypeNames.Float).Set(1.0)
        for i in range(7):
            prim = stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_link{i}/panda_joint{i + 1}")
            drive = UsdPhysics.DriveAPI(prim, "angular")
            drive.GetStiffnessAttr().Set(self.ARM_STIFFNESS * math.pi / 180.0)  # USD angular gains are per degree.
            drive.GetDampingAttr().Set(self.ARM_DAMPING * math.pi / 180.0)
            prim.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(self.ARM_ARMATURE)
        for joint in FINGER_JOINTS:
            prim = stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_hand/{joint}")
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(self.FINGER_STIFFNESS)
            drive.CreateDampingAttr(self.FINGER_DAMPING)
            drive.CreateMaxForceAttr(self.FINGER_MAX_FORCE)
            prim.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(self.FINGER_ARMATURE)

    def _build_object(self, stage: Usd.Stage) -> None:
        """The object at the pick position and a marker at the place position."""
        for path in (OBJECT_PATH, MARKERS_PATH):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
        spec = self.demo_object
        material = usd.define_physics_material(stage, MATERIAL_PATH, friction=1.0)
        body = UsdGeom.Xform.Define(stage, OBJECT_PATH)
        body.AddTranslateOp().Set(Gf.Vec3d(*self._pick_xy, 0.5 * spec.total_height))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(spec.mass)
        # Both are meshes: Kit tessellates a cylinder primitive coarsely. A cylinder is a barrel with straight sides.
        collider = UsdGeom.Mesh.Define(stage, f"{OBJECT_PATH}/collider")
        _set_lathe_mesh(collider, *spec.profile())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
        collider.CreateDisplayColorAttr([spec.color])
        # Only a thin shell of the SDF is needed: the pads press in well under 2 mm.
        usd.make_hydroelastic(collider.GetPrim(), material, usd.TestObjectConfig(), narrow_band_inner=-2.0e-3)
        # The object is carried back and forth between two spots: a flat ring marks each (visual only).
        UsdGeom.Scope.Define(stage, MARKERS_PATH)
        for name, xy in (("pick", PICK_XY), ("place", PLACE_XY)):
            marker = UsdGeom.Cylinder.Define(stage, f"{MARKERS_PATH}/{name}")
            marker.CreateRadiusAttr(spec.radius + 0.006)
            marker.CreateHeightAttr(0.0004)
            marker.CreateDisplayColorAttr([(0.55, 0.58, 0.62)])
            marker.AddTranslateOp().Set(Gf.Vec3d(*xy, 0.0002))

    def _set_camera(self) -> None:
        try:
            from isaacsim.core.utils.viewports import set_camera_view  # noqa: PLC0415

            eye, target, focal_length = self.camera_view
            stage = omni.usd.get_context().get_stage()
            camera = "/OmniverseKit_Persp"
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdGeom.Camera(stage.GetPrimAtPath(camera)).GetFocalLengthAttr().Set(focal_length)
            set_camera_view(eye=list(eye), target=list(target), camera_prim_path=camera)
        except Exception as exc:
            carb.log_warn(f"Failed to set the camera: {exc}")

    # ------------------------------------------------------------------ run

    async def start_async(self) -> None:
        """Start the simulation, move the Franka home and start picking."""
        if not self.is_loaded:
            raise RuntimeError("Load the scene first.")
        if self.is_running:
            return
        scenario = self._scenario
        assert scenario is not None
        self.state = DemoState.STARTING
        self.message = ""
        self.cycles = 0
        pad = omni.usd.get_context().get_stage().GetPrimAtPath(self.pad_paths()[0])
        face_area = float(pad.GetAttribute("newton:sdfTargetVoxelSize").Get()) ** 2
        newton_physics.configure_newton(
            newton_physics.NewtonConfig(
                solver_cfg=newton_physics.MuJoCoSolverConfig(
                    nconmax=self.MAX_CONTACTS, njmax=self.ROWS_PER_CONTACT * self.MAX_CONTACTS
                ),
                collision_cfg=newton_physics.CollisionConfig(
                    rigid_contact_max=self.MAX_CONTACTS,
                    hydroelastic=newton_physics.HydroelasticConfig(**self._hydroelastic_options(face_area)),
                ),
            )
        )
        # RMPflow keeps the fingers clear of every obstacle; the fingertips go to within a few millimeters of the
        # ground, so the ground is not one (every target is above it).
        scenario.refresh_robot_prims()  # stop() released them
        scenario.initialize_world_binding(exclude_prim_paths=(MARKERS_PATH, GROUND_PATH))
        self._object = RigidPrim(OBJECT_PATH)
        self._controller = self._make_controller(scenario)
        self._steps, self._time, self._frames, self._phase = 0, 0.0, None, None
        interface = newton_physics.acquire_physics_interface()
        interface.subscribe_physics_step_events(self._on_physics_step)
        self._physics_interface = interface
        app_utils.play()
        await omni.kit.app.get_app().next_update_async()
        self._move_home()
        await omni.kit.app.get_app().next_update_async()
        self._goal = self._make_goal()
        if not self._controller.reset(scenario.read_robot_state(), self._goal, t=self._time):
            self._fail(self._controller.failure_reason or "The pick-and-place controller failed to start.")
            return
        self._phase = self._controller.phase
        self.state = DemoState.RUNNING

    def stop(self) -> None:
        """Stop the simulation; the scene returns to its start."""
        if self._physics_interface is not None:
            self._physics_interface.unsubscribe_physics_step_events(self._on_physics_step)
            self._physics_interface = None
        if self._timeline.is_playing():
            self._timeline.stop()
        self._sensor = None
        self._bound_model = None
        self._surface = None
        self._controller = None
        self._grip = None
        self._phase = None
        self._pick_xy, self._place_xy = PICK_XY, PLACE_XY  # the object is back at its start
        if self.state in (DemoState.STARTING, DemoState.RUNNING, DemoState.DONE):
            self.state = DemoState.LOADED
        if self._scenario is not None:
            try:
                self._scenario.cleanup()
            except Exception:
                carb.log_warn("Failed to clean up the manipulation scenario.")

    def clear(self) -> None:
        """Stop and forget the scene."""
        self.stop()
        self._scenario = None
        self._object = None
        self.state = DemoState.EMPTY

    REDUCE_CONTACTS = True

    def _hydroelastic_options(self, face_area: float) -> dict[str, Any]:
        if self.REDUCE_CONTACTS:
            return {"reduce_contacts": True, "output_contact_surface": True}
        return {"reduce_contacts": False, "margin_contact_area": face_area, "output_contact_surface": True}

    def _make_controller(self, scenario: ManipulationScenario) -> PickPlaceController:
        config = scenario.robot_config
        cumotion_robot = load_cumotion_supported_robot(config.name)
        site_space = cumotion_robot.robot_description.tool_frame_names()
        tool_frame = config.tool.controller_frame
        arm = RmpFlowController(
            cumotion_robot=cumotion_robot,
            cumotion_world_interface=scenario.world_interface,
            robot_joint_space=scenario.joint_space,
            robot_site_space=site_space,
            tool_frame=tool_frame,
        )
        gripper = config.gripper
        opener = JointGripperController(
            robot_joint_space=scenario.joint_space,
            joint_names=gripper.joint_names,
            open_positions=(self.OPEN_POSITION, self.OPEN_POSITION),
            closed_positions=gripper.closed_positions,
            position_tolerance=gripper.position_tolerance,
            velocity_tolerance=gripper.velocity_tolerance,
            minimum_close_fraction=gripper.minimum_close_fraction,
            command=GripperCommand.OPEN,
        )
        self._grip = TactileGripController(
            robot_joint_space=scenario.joint_space,
            read_forces=self._grip_forces,
            grip_force=lambda: self.settings.grip_force,
            drive_stiffness=self.FINGER_STIFFNESS,
        )
        return PickPlaceController(
            arm_controller=arm,
            gripper_open_controller=opener,
            gripper_close_controller=self._grip,  # type: ignore[arg-type]
            robot_site_space=site_space,
            tool_frame=tool_frame,
            # The grasp point is the taxel array's center.
            controller_to_grasp_position=(0.0, 0.0, taxel_center_below_hand(self.profile)),
            controller_to_grasp_orientation=config.tool.controller_to_grasp_orientation,
            grasp_orientation=config.grasp_orientation,
            phase_timeouts={PickPlacePhase.GRASP: 4.0, PickPlacePhase.RELEASE: 3.0},
            approach_height=0.12,
            lift_height=0.12,
            # Set the object down where it is to go, not up to 15 mm above it (the default).
            position_tolerance=0.006,
            # The fingers open fully before the hand leaves, so they do not brush the object.
            gripper_dwell=0.5,
        )

    def _make_goal(self) -> mg.RobotState:
        height = grasp_height(self.profile)
        pick_xy = self._pick_xy
        if self._object is not None and self.is_running:
            x, y = self._object.get_world_poses()[0].numpy()[0][:2]
            pick_xy = (float(x), float(y))
        pick = (*pick_xy, height)
        place = (*self._place_xy, height + 0.002)  # set down just above the ground
        names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
        return mg.RobotState(
            sites=mg.SpatialState.from_name(
                spatial_space=names,
                positions=(names, wp.array([pick, place], dtype=wp.float32, device="cpu")),
            )
        )

    def _move_home(self) -> None:
        """Newton does not apply the articulation's default state on play: set the home pose."""
        assert self._scenario is not None
        articulation = self._scenario.articulation
        home = dict(self._scenario.robot_config.default_joint_positions)
        home.update(dict.fromkeys(FINGER_JOINTS, self.OPEN_POSITION))
        positions = np.array([[home.get(name, 0.0) for name in articulation.dof_names]], dtype=np.float32)
        articulation.set_dof_positions(positions)
        articulation.set_dof_position_targets(positions)

    def _grip_forces(self) -> tuple[float, float] | None:
        frames = self._frames
        if frames is None:
            return None
        return frames[0].normal_force, frames[1].normal_force

    def _fail(self, message: str) -> None:
        self.state = DemoState.FAILED
        self.message = message
        carb.log_warn(f"Franka demo: {message}")

    # ------------------------------------------------------------------ physics step

    def _on_physics_step(self, dt: float) -> None:
        newton_stage = newton_physics.acquire_stage()
        if newton_stage is None or not newton_stage.initialized or newton_stage.model is None:
            return
        if newton_stage.model is not self._bound_model:
            self._bind(newton_stage)
        if self._sensor is None:
            return
        ifx_tactile_core.install(newton_stage)
        self._sensor.update(newton_stage.state_0, newton_stage.contacts, self._surface, dt)
        self._frames = (self._sensor.read(0), self._sensor.read(1))
        self._steps += 1
        self._time += dt
        if self.state is DemoState.RUNNING and self._steps % self.CONTROL_PERIOD_STEPS == 0:
            try:
                self._control()
            except Exception as exc:
                self._fail(str(exc))

    def _bind(self, newton_stage: Any) -> None:
        model = newton_stage.model
        self._bound_model = model
        self._sensor = None
        labels = list(model.shape_label)
        pads = self.pad_paths()
        missing = [path for path in pads if path not in labels]
        if missing:
            carb.log_error(f"Hydroelastic pads missing from the Newton model: {missing}")
            return
        stage = omni.usd.get_context().get_stage()
        points = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(pads[0])).GetPointsAttr().Get())
        grid = TactileGrid.from_pad_points(points, self._cell_size)
        self._sensor = HydroelasticTactileSensor(
            model,
            [labels.index(path) for path in pads],
            grid,
            taxels=self.profile.taxels,
            readout=self.profile.readout,
        )
        hydroelastic = newton_stage.collision_pipeline.narrow_phase.hydroelastic_sdf
        self._surface = hydroelastic.get_contact_surface() if hydroelastic is not None else None

    def _control(self) -> None:
        scenario, controller = self._scenario, self._controller
        if scenario is None or controller is None or self._goal is None:
            return
        scenario.sync_world()
        desired = controller.forward(scenario.read_robot_state(), self._goal, self._time)
        if controller.failed or desired is None:
            self._fail(controller.failure_reason or "The pick-and-place controller failed.")
            return
        scenario.apply_robot_state(desired)
        if controller.phase is not self._phase:
            self._on_phase(controller.phase)

    def _on_phase(self, phase: PickPlacePhase) -> None:
        assert self._scenario is not None and self._controller is not None
        if phase is PickPlacePhase.DESCEND_PICK:
            self._scenario.set_planning_obstacles_enabled((OBJECT_PATH,), False)
        elif phase is PickPlacePhase.RELEASE and self._grip is not None:
            self._grip.release()
        elif phase is PickPlacePhase.DONE:
            # An obstacle again once the fingers are clear of it: during the retreat, RMPflow would push the open
            # fingers away from it sideways and brush it.
            self._scenario.set_planning_obstacles_enabled((OBJECT_PATH,), True)
            self.cycles += 1
            if self.settings.repeat:
                self._pick_xy, self._place_xy = self._place_xy, self._pick_xy
                self._goal = self._make_goal()
                if not self._controller.reset(self._scenario.read_robot_state(), self._goal, t=self._time):
                    self._fail(self._controller.failure_reason or "The pick-and-place controller failed.")
                    return
                phase = self._controller.phase
            else:
                self.state = DemoState.DONE
        self._phase = phase
        if self.on_phase_changed is not None:
            self.on_phase_changed(phase)
