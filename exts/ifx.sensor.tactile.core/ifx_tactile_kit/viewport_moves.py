# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Bodies moved in the viewport while Newton simulates.

Isaac Sim's transform gizmo reads and writes a prim's USD transform. Newton writes its body poses only to Fabric (for
rendering) and reads USD only when it builds its model, so during the simulation the gizmo sits at the pose a body
had at the start, and moving it changes nothing. `ViewportMoves` keeps the free bodies' USD transforms in step with
the simulation, as PhysX does when it writes to USD: before the first physics step of every frame, a body whose USD
pose differs from the one written last was moved by the user (gizmo, property panel, script) and is teleported
there, at rest; every other body's current pose is written to USD. Moving a part of a body (a viewport click selects
the mesh under the cursor, such as a shape's collider) moves the whole body, and the part returns to its place in it:
Newton cannot move shapes within a body at runtime. At stop, the bodies' transforms are restored when
the simulation resets on stop (``/physics/resetOnStop``), or keep their final poses otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import carb.settings
import numpy as np
import omni.kit.app
from pxr import Gf, Usd, UsdGeom

import newton

MATRIX_TOLERANCE = 1.0e-9
"""Largest difference of world matrix entries [m or 1] between the pose written and the pose read back."""


@dataclass
class _Part:
    prim: Usd.Prim
    in_body: Gf.Matrix4d
    """The part's transform in its body's frame."""
    local: Gf.Matrix4d
    op_order: list[str]
    values: dict[str, Any]
    """Values of the part's transform ops before the simulation."""


@dataclass
class _Body:
    prim: Usd.Prim
    body: int
    q_start: int
    qd_start: int
    scale: Gf.Vec3d
    op_order: list[str]
    """The prim's transform stack before the simulation."""
    transform: Gf.Matrix4d | None
    """Value of the prim's ``xformOp:transform`` before the simulation, if it had one."""
    parts: list[_Part]
    """Descendants with a transform of their own."""
    written: Gf.Matrix4d | None = None
    """World transform written last."""


class ViewportMoves:
    """Keeps the free bodies' USD transforms and Newton's poses in step while the simulation runs."""

    def __init__(self, newton_stage: Any, stage: Usd.Stage) -> None:
        model = newton_stage.model
        self._scale = float(newton_stage.scene_scale)
        joint_type = model.joint_type.numpy()
        joint_child = model.joint_child.numpy()
        q_start = model.joint_q_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        labels = list(model.body_label)
        cache = UsdGeom.XformCache()
        self._bodies: list[_Body] = []
        for joint in np.flatnonzero(joint_type == int(newton.JointType.FREE)):
            body = int(joint_child[joint])
            prim = stage.GetPrimAtPath(labels[body])
            if not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
                continue
            xformable = UsdGeom.Xformable(prim)
            existing = prim.GetAttribute("xformOp:transform")
            self._bodies.append(
                _Body(
                    prim=prim,
                    body=body,
                    q_start=int(q_start[joint]),
                    qd_start=int(qd_start[joint]),
                    scale=Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale(),
                    op_order=[str(name) for name in xformable.GetXformOpOrderAttr().Get() or []],
                    transform=existing.Get() if existing.IsValid() and existing.HasAuthoredValue() else None,
                    parts=_parts(prim, cache),
                )
            )
            # One matrix op holds any pose, and is the stack Newton's own USD writer expects.
            local = xformable.GetLocalTransformation()
            xformable.MakeMatrixXform().Set(local)
        self._last_update = omni.kit.app.get_app().get_update_number()
        self.moves = 0
        """Bodies teleported so far."""

    def apply(self, newton_stage: Any) -> None:
        """Teleport the bodies moved in USD, write the others' poses to USD; call before every physics step.

        Acts once per frame, before its first step: Newton's state is then the pose shown in the last frame.
        """
        update = omni.kit.app.get_app().get_update_number()
        if update == self._last_update or not self._bodies:
            return
        self._last_update = update
        state = newton_stage.state_0
        body_q = state.body_q.numpy()
        cache = UsdGeom.XformCache()
        moved = []
        for entry in self._bodies:
            if not entry.prim.IsValid():
                continue
            if self._move_by_part(entry, cache):
                cache.Clear()
            world = cache.GetLocalToWorldTransform(entry.prim)
            if entry.written is not None and not Gf.IsClose(world, entry.written, MATRIX_TOLERANCE):
                moved.append(entry)
                entry.written = world
                transform = Gf.Transform(world)
                rotation = transform.GetRotation().GetQuat()
                body_q[entry.body, :3] = np.asarray(transform.GetTranslation()) / self._scale
                body_q[entry.body, 3:] = [*rotation.GetImaginary(), rotation.GetReal()]
                continue
            pose = body_q[entry.body].astype(np.float64)
            transform = Gf.Transform()
            transform.SetScale(entry.scale)
            transform.SetRotation(Gf.Rotation(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6]))))
            transform.SetTranslation(Gf.Vec3d(*(pose[:3] * self._scale)))
            parent = cache.GetParentToWorldTransform(entry.prim)
            local = transform.GetMatrix() * parent.GetInverse()
            UsdGeom.Xformable(entry.prim).MakeMatrixXform().Set(local)
            entry.written = local * parent
        if moved:
            self._teleport(state, body_q, moved)

    def _move_by_part(self, entry: _Body, cache: UsdGeom.XformCache) -> bool:
        """Move the body where a moved part of it puts it, and return the part to its place in the body."""
        for part in entry.parts:
            if not part.prim.IsValid():
                continue
            if Gf.IsClose(UsdGeom.Xformable(part.prim).GetLocalTransformation(), part.local, MATRIX_TOLERANCE):
                continue
            body_world = part.in_body.GetInverse() * cache.GetLocalToWorldTransform(part.prim)
            for name, value in part.values.items():
                part.prim.GetAttribute(name).Set(value)
            UsdGeom.Xformable(part.prim).GetXformOpOrderAttr().Set(part.op_order)
            parent = cache.GetParentToWorldTransform(entry.prim)
            UsdGeom.Xformable(entry.prim).MakeMatrixXform().Set(body_world * parent.GetInverse())
            return True
        return False

    def _teleport(self, state: Any, body_q: np.ndarray, moved: list[_Body]) -> None:
        self.moves += len(moved)
        body_qd = state.body_qd.numpy()
        joint_q = state.joint_q.numpy()
        joint_qd = state.joint_qd.numpy()
        for entry in moved:
            body_qd[entry.body] = 0.0
            joint_q[entry.q_start : entry.q_start + 7] = body_q[entry.body]
            joint_qd[entry.qd_start : entry.qd_start + 6] = 0.0
        state.body_q.assign(body_q)
        state.body_qd.assign(body_qd)
        state.joint_q.assign(joint_q)
        state.joint_qd.assign(joint_qd)

    def release(self) -> None:
        """At stop: restore the bodies' transform stacks if the simulation resets on stop."""
        if not carb.settings.get_settings().get_as_bool("/physics/resetOnStop"):
            self._bodies = []
            return  # Newton writes the final poses to the matrix ops.
        for entry in self._bodies:
            if not entry.prim.IsValid():
                continue
            if entry.transform is not None:
                entry.prim.GetAttribute("xformOp:transform").Set(entry.transform)
            elif "xformOp:transform" not in entry.op_order:
                entry.prim.RemoveProperty("xformOp:transform")
            UsdGeom.Xformable(entry.prim).GetXformOpOrderAttr().Set(entry.op_order)
        self._bodies = []


def _parts(body: Usd.Prim, cache: UsdGeom.XformCache) -> list[_Part]:
    body_world = cache.GetLocalToWorldTransform(body)
    parts = []
    for prim in Usd.PrimRange(body):
        if prim == body or not prim.IsA(UsdGeom.Xformable):
            continue
        xformable = UsdGeom.Xformable(prim)
        parts.append(
            _Part(
                prim=prim,
                in_body=cache.GetLocalToWorldTransform(prim) * body_world.GetInverse(),
                local=xformable.GetLocalTransformation(),
                op_order=[str(name) for name in xformable.GetXformOpOrderAttr().Get() or []],
                values={op.GetAttr().GetName(): op.GetAttr().Get() for op in xformable.GetOrderedXformOps()},
            )
        )
    return parts
