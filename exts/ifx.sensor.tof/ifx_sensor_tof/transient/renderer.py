# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Drives the transient path tracer for one sensor.

Reads the rig straight off the USD stage -- camera pose, VCSEL pose, calibrated
intrinsics -- and writes the correlated taps into an :class:`ITofPipeline` that
was built in transient mode. Everything downstream of that (PSF, downsample,
tap noise, ADC, CRT unwrap) is shared with the RTX path and unaware of which
renderer produced its inputs.

Scene geometry is flattened into a single BVH on demand rather than every
frame: rebuilding is the expensive part, while re-reading two transforms is
free, so a moving camera stays correct without touching the BVH. Materials are
resolved during that same pass, so changing a material setting also marks the
scene stale.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

from itof_core import aot
from itof_core.config import ToFSensorConfig
from itof_core.pipeline import ITofPipeline

from ..scene import hardware, ies
from . import kernels as K
from .config import PathTracerConfig
from .materials import Material
from .usd_mesh import TracerScene, build_scene

_WAVEFORM_IDS = {"cosine": 0, "triangle": 1, "trapezoid": 2}


def _basis(prim, time) -> tuple[np.ndarray, np.ndarray]:
    """World-space (axes, origin) of a prim. Axes rows are its local X/Y/Z."""
    matrix = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64
    )
    axes = matrix[:3, :3]
    norms = np.linalg.norm(axes, axis=1, keepdims=True)
    return axes / np.where(norms > 0.0, norms, 1.0), matrix[3, :3]


class TransientRenderer:
    """Path-traces one camera's taps directly from the USD stage."""

    def __init__(
        self,
        stage,
        rig,
        config: ToFSensorConfig,
        pt_config: PathTracerConfig | None = None,
        device: str = "cuda:0",
        illumination_model: str = ies.DEFAULT_MODEL,
        exclude_prefixes: tuple[str, ...] = (),
    ) -> None:
        """Args:
            stage: USD stage to trace. Held only to read prims; never authored.
            rig: The :class:`~...scene.rig.CameraRig` this renderer serves.
            config: Sensor parameters, for the modulation and photon gain.
            pt_config: Sampling parameters. Defaults to :class:`PathTracerConfig`.
            device: Warp device.
            illumination_model: VCSEL profile, matching the rig's ``.ies`` file.
            exclude_prefixes: Prim paths to keep out of the BVH. The sensor rigs
                belong here: a rig's shutter shell exists only to block RTX, and
                tracing it would occlude the whole scene.
        """
        aot.ensure_loaded(K, device)
        self.stage = stage
        self.rig = rig
        self.config = config
        self.pt_config = pt_config if pt_config is not None else PathTracerConfig()
        self.device = device
        self.exclude_prefixes = tuple(exclude_prefixes)

        self._scene: TracerScene | None = None
        self._dirty = True

        table = np.asarray(ies.candela_grid(illumination_model), dtype=np.float32)
        self._ies_table = wp.array(table, dtype=wp.float32, device=device)

    # ── Scene ────────────────────────────────────────────────────────────────
    def invalidate(self) -> None:
        """Mark the BVH stale; it is rebuilt before the next frame is traced."""
        self._dirty = True

    def rebuild(self) -> int:
        """Flatten the stage into a fresh BVH. Returns the mesh prim count."""
        self._scene = build_scene(
            self.stage,
            self.exclude_prefixes,
            self.device,
            default_material=self._default_material(),
            use_usd_materials=self.pt_config.use_usd_materials,
        )
        self._dirty = False
        return len(self._scene.paths)

    def _default_material(self) -> Material:
        """Material for prims that carry none of their own."""
        return Material(name="fallback", diffuse=float(self.pt_config.albedo))

    @property
    def mesh_paths(self) -> list[str]:
        return list(self._scene.paths) if self._scene is not None else []

    @property
    def materials(self) -> list[Material]:
        """The distinct materials the current scene resolved to."""
        return list(self._scene.materials) if self._scene is not None else []

    # ── Kernel arguments ─────────────────────────────────────────────────────
    def _camera(self, time) -> K.CameraModel:
        prim = self.stage.GetPrimAtPath(self.rig.camera_path)
        if not (prim and prim.IsValid()):
            raise RuntimeError(f"camera prim not found at {self.rig.camera_path}")
        axes, origin = _basis(prim, time)

        cam = K.CameraModel()
        cam.pos = wp.vec3(*origin)
        cam.right = wp.vec3(*axes[0])
        cam.up = wp.vec3(*axes[1])
        cam.back = wp.vec3(*axes[2])
        # The render grid is the sensor's raw grid, like the RTX rig's projection.
        _, intrinsics = hardware.raw_grid_intrinsics(self.config.row_factor)
        for key, value in intrinsics.items():
            setattr(cam, key, float(value))
        cam.supersample = float(self.config.supersample)
        cam.near = float(hardware.CLIPPING_RANGE_M[0])
        cam.far = float(hardware.CLIPPING_RANGE_M[1])
        return cam

    def _emitter(self, time) -> K.RectEmitter:
        prim = self.stage.GetPrimAtPath(self.rig.vcsel_path)
        if not (prim and prim.IsValid()):
            raise RuntimeError(f"VCSEL prim not found at {self.rig.vcsel_path}")
        axes, origin = _basis(prim, time)

        emitter = K.RectEmitter()
        emitter.pos = wp.vec3(*origin)
        emitter.right = wp.vec3(*axes[0])
        emitter.up = wp.vec3(*axes[1])
        # A UsdLux.RectLight lies in its local XY plane and emits along -Z.
        emitter.axis = wp.vec3(*(-axes[2]))
        emitter.half_width = 0.5 * hardware.VCSEL_SIZE_M
        emitter.half_height = 0.5 * hardware.VCSEL_SIZE_M
        emitter.table = self._ies_table
        emitter.v_step = ies.V_STEP_DEG
        emitter.h_step = ies.H_STEP_DEG
        return emitter

    def _modulation(self, exposure_s: float) -> K.Modulation:
        cfg = self.config
        # Scene energy -> photons, the same conversion stage 1 applies in RTX
        # mode. With no ambient sub-frame the whole return is active, so the
        # pedestal is half of it and the amplitude is the usual half-contrast.
        gain = cfg.lum_to_photon * exposure_s

        mod = K.Modulation()
        mod.r_max_0 = float(cfg.r_max[0])
        # A single-frequency config has one range; group 1 then mirrors group 0
        # and the pipeline ignores it.
        mod.r_max_1 = float(cfg.r_max[-1])
        mod.waveform = _WAVEFORM_IDS[cfg.waveform]
        mod.trapezoid_rise = float(cfg.trapezoid_rise)
        mod.amp_gain = float(cfg.demod_contrast * 0.5 * gain)
        mod.ped_gain = float(0.5 * gain)
        return mod

    # ── Render ───────────────────────────────────────────────────────────────
    def render(self, pipeline: ITofPipeline, frame_index: int = 0, time=None) -> bool:
        """Trace one frame into *pipeline*'s transient input buffers.

        Returns False when the stage has no traceable geometry, in which case
        the buffers are cleared rather than left holding the previous frame.
        """
        if time is None:
            time = Usd.TimeCode.Default()
        if self._dirty:
            self.rebuild()

        ss_width, ss_height = self.config.ss_resolution
        outputs = [
            pipeline.depth,
            pipeline.pedestal_in,
            pipeline.taps_i[0],
            pipeline.taps_q[0],
            pipeline.taps_i[1],
            pipeline.taps_q[1],
        ]

        if self._scene is None or self._scene.mesh is None:
            wp.launch(
                K.clear_transient,
                dim=(ss_height, ss_width),
                inputs=outputs,
                device=self.device,
            )
            return False

        pt = self.pt_config
        wp.launch(
            K.trace_transient,
            dim=(ss_height, ss_width),
            inputs=[
                self._scene.mesh.id,
                self._camera(time),
                self._emitter(time),
                # The pipeline's exposure, which auto exposure may have lowered.
                self._modulation(pipeline.exposure_s),
                self._scene.material_ids,
                self._scene.diffuse,
                self._scene.specular,
                int(pt.max_bounces),
                int(pt.samples_per_pixel),
                int(pt.light_samples),
                # Fresh every frame: unlike the sensor's tap noise this launch is
                # not captured into a CUDA graph, so the seed can move freely.
                frame_index * 9781 + 1,
                *outputs,
            ],
            device=self.device,
        )
        return True

    def apply(self, pt_config: PathTracerConfig) -> None:
        """Swap sampling parameters.

        Cheap unless a material setting moved: materials are baked into the
        scene's GPU tables, so the fallback albedo and ``use_usd_materials``
        need a rebuild.
        """
        if (
            pt_config.albedo != self.pt_config.albedo
            or pt_config.use_usd_materials != self.pt_config.use_usd_materials
        ):
            self.invalidate()
        self.pt_config = pt_config

    def __repr__(self) -> str:
        state = "stale" if self._dirty else f"{len(self.mesh_paths)} meshes"
        return f"<TransientRenderer {self.rig.name!r} {state}>"
