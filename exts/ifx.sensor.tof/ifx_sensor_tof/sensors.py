# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Runtime: independent iToF sensors and the manager that ticks them.

One :class:`ToFSensor` owns everything for a single camera -- its USD rig, its
two render products, its own physics pipeline, its own CUDA stream and its own
frame counter -- so sensors can be added, removed, reconfigured and paused
without touching each other.

:class:`SensorManager` holds any number of them and drives them from a single
Kit app-update observer. RTX renders every attached render product in the same
frame anyway, so one observer is enough; the per-sensor state is what makes them
independent, not per-sensor callbacks.

In ``rtx`` mode every VCSEL illuminates the whole stage, so with N sensors each
camera sees the other N-1 illuminators. The sensor model treats that light as
incoherent and unmodulated: it lands in the pedestal and raises shot noise
without biasing phase. That is right for cameras on different modulation
frequencies. Cameras sharing a frequency also leak a correlated component that
biases phase and amplitude; it is not modelled. ``transient`` mode traces only
a sensor's own VCSEL, so it has no inter-camera light at all.

A sensor renders in one of two modes (see :mod:`.transient`). ``rtx``
uses the two render products described above; ``transient`` uses neither and
path-traces the stage instead. The sensor model behind them is identical.

RTX-mode sensors need RTX scene partitioning enabled at Kit startup (see
:func:`.scene.rig.require_scene_partitioning`); capture starts when the Isaac
Sim timeline plays.
"""

from __future__ import annotations

import dataclasses
import time

import warp as wp

from itof_core import ITofPipeline, ToFSensorConfig, USE_CASES, kernels
from itof_core import postproc
from itof_core.hardware import HardwareProfile

from . import debug
from .timing import FrameTimer
from .transient import (
    DEFAULT_RENDER_MODE,
    RENDER_MODES,
    PathTracerConfig,
    TransientRenderer,
)
from .scene import hardware
from .scene import rig as rig_mod
from .scene.ies import DEFAULT_MODEL as DEFAULT_ILLUMINATION_MODEL

#: HdrColor is not in the stock CameraSensor annotator table, so the sensors
#: below declare the full spec they need.
_ANNOTATOR_SPEC = {
    "HdrColor": {"name": "HdrColor", "channels": 4, "dtype": wp.float16},
    "distance_to_camera": {"name": "distance_to_camera", "channels": 1, "dtype": wp.float32},
}

#: RTX render-product tick rate. 0 means "every app update".
_TICK_RATE_HZ = 0.0

#: Updates after Play during which RTX AOVs are not read. Right after Stop -> Play the
#: annotators still hand out last run's GPU buffers; copying from them crashes Kit.
_RTX_WARMUP_TICKS = 10

#: The rig's calibrated camera. Post-processing projects its depth to axial z with it.
_CAMERA = HardwareProfile(image_size=hardware.IMAGE_SIZE, **hardware.INTRINSICS)

#: Use case a sensor starts in when no config is given. Its long depth exposure
#: gives the most accurate depth; ``itof_core.DEFAULT_USE_CASE`` is instead the
#: mode the noise model was calibrated in.
DEFAULT_USE_CASE = "Long_Range_5FPS"


def _same_render_grid(a: ToFSensorConfig, b: ToFSensorConfig) -> bool:
    """Whether two configs render the same image: resolution and the rig's projection."""
    return a.ss_resolution == b.ss_resolution and a.row_binning == b.row_binning


def _build_camera_sensor(stage, prim_path: str, resolution, annotators):
    """Wrap an authored camera prim in an RTX render product."""
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    prim = stage.GetPrimAtPath(prim_path)
    if not (prim and prim.IsValid()):
        raise RuntimeError(f"camera prim not found at {prim_path}")
    # RtxCamera can only wrap a prim that already carries OmniSensorAPI. The
    # authored OpenCV pinhole cameras do not, so apply it here (idempotent).
    if "OmniSensorAPI" not in prim.GetAppliedSchemas():
        prim.ApplyAPI("OmniSensorAPI")

    class _ToFCameraSensor(CameraSensor):
        def __init__(self, camera):
            self._annotators_spec = {k: _ANNOTATOR_SPEC[k] for k in annotators}
            super().__init__(camera, resolution=resolution, annotators=list(annotators))

    # reset_xform_op_properties=False preserves the authored camera pose.
    camera = RtxCamera(prim_path, tick_rate=_TICK_RATE_HZ, reset_xform_op_properties=False)
    return _ToFCameraSensor(camera)


class ToFSensor:
    """A single, self-contained simulated iToF camera."""

    def __init__(
        self,
        stage,
        name: str,
        config: ToFSensorConfig | None = None,
        position=(0.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        parent_path: str = "/World/ToF",
        device: str = "cuda:0",
        seed: int | None = None,
        illumination_model: str = DEFAULT_ILLUMINATION_MODEL,
        render_mode: str = DEFAULT_RENDER_MODE,
        path_tracer: PathTracerConfig | None = None,
    ) -> None:
        """Author the rig, attach the render products and build the pipeline.

        Args:
            stage: USD stage to author into.
            name: Unique sensor name; also the prim name and scene-partition token.
            config: Sensor parameters. Defaults to :data:`DEFAULT_USE_CASE` applied
                to the calibration preset for *render_mode* (see
                :meth:`ToFSensorConfig.for_render_mode`), since RTX and the
                transient path tracer need different photon-conversion and noise
                calibrations.
            position: Rig position in metres.
            rotation: Rig Euler XYZ rotation in degrees.
            parent_path: Prim path to author the rig under.
            device: Warp device for this sensor's pipeline.
            seed: Base RNG seed. Defaults to a stable hash of *name* so two
                cameras never share a noise realisation.
            illumination_model: VCSEL profile, see :mod:`.scene.ies`.
            render_mode: ``"rtx"`` or ``"transient"``. Fixed for the lifetime of
                the sensor -- the two modes own different GPU resources, so
                switching means re-creating it (see ``SensorManager.respawn``).
            path_tracer: Sampling parameters, used only in transient mode.
        """
        if render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {RENDER_MODES}, got {render_mode!r}")

        self.name = name
        if config is None:
            config = USE_CASES[DEFAULT_USE_CASE].apply(ToFSensorConfig.for_render_mode(render_mode))
        self.config = config
        self.render_mode = render_mode
        self.enabled = True
        self.frame_index = 0
        self.frames_dropped = 0

        self.rig = rig_mod.create_tof_camera(
            stage,
            name,
            parent_path=parent_path,
            position=position,
            rotation=rotation,
            illumination_model=illumination_model,
            row_binning=self.config.row_binning,
        )

        if seed is None:
            # Deterministic across runs, unlike hash(); distinct per name.
            seed = int.from_bytes(name.encode(), "little") % 2_000_003
        transient = render_mode == "transient"
        self._seed = seed
        self.pipeline = ITofPipeline(self.config, device=device, seed=seed, transient=transient)
        self._stream = wp.Stream(wp.get_device(device))
        #: Per-sensor post-processing buffers and history, activated by outputs_postprocessed.
        self._postproc = postproc.PostProcessor(camera=_CAMERA)
        self._postproc_params: postproc.PostProcessParams | None = None
        self._postproc_output: tuple[wp.array, wp.array] | None = None
        self._postproc_frame_index = -1
        self._has_frame = False

        self._composite = None
        self._ambient = None
        self._depth_out = None
        self._exposure_override = None
        self.renderer = None
        self._near_clip_m = float(hardware.CLIPPING_RANGE_M[0])

        ss_width, ss_height = self.config.ss_resolution
        if transient:
            self.renderer = TransientRenderer(
                stage,
                self.rig,
                self.config,
                path_tracer,
                device=device,
                illumination_model=illumination_model,
                # Every rig is excluded, not just this one: a shutter shell is a
                # render-partition trick for RTX and would occlude real paths.
                exclude_prefixes=(parent_path,),
            )
            return

        self._exposure_override = rig_mod.CameraExposureOverride(
            stage, (self.rig.camera_path, self.rig.ambient_camera_path)
        )
        resolution = (ss_height, ss_width)  # CameraSensor uses (height, width)
        self._composite = _build_camera_sensor(
            stage, self.rig.camera_path, resolution, ("HdrColor", "distance_to_camera")
        )
        self._ambient = _build_camera_sensor(
            stage, self.rig.ambient_camera_path, resolution, ("HdrColor",)
        )
        # distance_to_camera arrives as (H, W, 1); this is a view, not a copy.
        self._depth_out = self.pipeline.depth.reshape((ss_height, ss_width, 1))

    def acquire(self) -> bool:
        """Produce this tick's taps and run the sensor model.

        Returns True if a full frame was produced. Once post-processing is requested,
        update its history on every successful acquisition, even without reads.
        """
        if not self.enabled:
            self._postproc.reset_temporal()
            self._has_frame = False
            return False
        with wp.ScopedStream(self._stream):
            if self.renderer is not None:
                if not self.renderer.render(self.pipeline, self.frame_index):
                    self.frames_dropped += 1
                    self._postproc.reset_temporal()
                    self._has_frame = False
                    return False
            elif not self._acquire_rtx():
                self.frames_dropped += 1
                self._postproc.reset_temporal()
                self._has_frame = False
                return False
            # A captured CUDA graph replays its baked-in RNG seed forever; disable
            # graph replay whenever noise is on or every frame would repeat frame 0's draw.
            use_graph = not self.pipeline.noise_is_static
            with debug.step(
                f"{self.name} pipeline.run frame={self.frame_index} graph={use_graph} "
                f"captured={getattr(self.pipeline, '_graph', None) is not None}"
            ):
                self.pipeline.run(self.frame_index, use_graph=use_graph)
        self.frame_index += 1
        self._has_frame = True
        if self._postproc_params is not None:
            self.outputs_postprocessed(self._postproc_params)
        return True

    def _acquire_rtx(self) -> bool:
        """Read this tick's AOVs into the pipeline's input buffers.

        A partial frame (RTX has not published every AOV yet) is rejected rather
        than mixed with stale data, since a mismatched composite/ambient pair
        drives the active return to zero everywhere.
        """
        if debug.verbose():
            debug.trace(
                f"{self.name} acquire frame={self.frame_index} stream={self._stream.cuda_stream:#x} "
                f"current_stream={wp.get_device(self.pipeline.device).stream.cuda_stream:#x}"
            )
        with debug.step(f"{self.name} get_data HdrColor composite"):
            self._trace_source(self._composite, "HdrColor", self.pipeline.hdr_composite)
            composite, _ = self._composite.get_data("HdrColor", out=self.pipeline.hdr_composite)
        with debug.step(f"{self.name} get_data HdrColor ambient"):
            self._trace_source(self._ambient, "HdrColor", self.pipeline.hdr_ambient)
            ambient, _ = self._ambient.get_data("HdrColor", out=self.pipeline.hdr_ambient)
        with debug.step(f"{self.name} get_data distance_to_camera"):
            self._trace_source(self._composite, "distance_to_camera", self._depth_out)
            depth, _ = self._composite.get_data("distance_to_camera", out=self._depth_out)
        if composite is None or ambient is None or depth is None:
            debug.trace_verbose(
                f"{self.name} partial frame: composite={composite is not None} "
                f"ambient={ambient is not None} depth={depth is not None}"
            )
            return False
        # RTX measures distance_to_camera from the near clipping plane, not
        # from the camera origin. Verified against a known wall at 2/3/5 m
        # with three different near clips: the deficit is exactly the near
        # clip every time. Left uncorrected, every range is short by 80 mm.
        with debug.step(f"{self.name} add_offset_2d depth={debug.describe(self.pipeline.depth)}"):
            wp.launch(
                kernels.add_offset_2d,
                dim=self.pipeline.depth.shape,
                inputs=[self.pipeline.depth, self._near_clip_m],
            )
        return True

    @staticmethod
    def _trace_source(camera_sensor, annotator: str, out) -> None:
        """Verbose only: log the annotator buffer that get_data is about to copy from."""
        if not debug.verbose():
            return
        try:
            data = camera_sensor._annotators[annotator].get_data(device=str(out.device))
            if isinstance(data, dict):
                data = data["data"]
            debug.trace(f"  src[{annotator}]={debug.describe(data)} -> dst={debug.describe(out)}")
        except Exception as error:  # noqa: BLE001 - tracing must not alter behaviour
            debug.trace(f"  src[{annotator}] probe failed: {error!r}")

    def outputs(self) -> dict[str, wp.array]:
        """Latest results as GPU arrays. Call :meth:`synchronize` before reading."""
        return self.pipeline.outputs()

    def outputs_postprocessed(
        self, params: postproc.PostProcessParams
    ) -> tuple[wp.array, wp.array]:
        """Enable post-processing and return this sensor's latest post-processed frame.

        Warp-native, GPU-resident, on this sensor's own stream -- runs after
        :meth:`acquire`'s ``pipeline.run()`` has finished, so it never touches
        the CUDA-graph capture region that call uses. Reuses this sensor's own
        :class:`~itof_core.postproc.PostProcessor` buffers. Repeated reads
        of a frame do not advance history. Subsequent acquisitions process all
        frames until :meth:`reset_postprocessing` is called with disable=True.
        Parameter changes start fresh, including changes made in place.
        Call :meth:`synchronize` before host or other-stream consumption.

        Returns ``(depth_out, valid)``, both ``wp.array2d`` -- owned by this
        sensor's processor, valid until the next acquisition or parameter change.
        ``depth_out`` is axial z depth [m] along the camera's optical axis
        (projected with the calibrated intrinsics as the last stage, also under
        ``bypass``); the raw ``outputs()["DepthIToF"]`` stays radial range.
        """
        if self._postproc_params != params:
            self._postproc.reset_temporal()
            self._postproc_frame_index = -1
            self._postproc_params = dataclasses.replace(params)
        if self._postproc_frame_index == self.frame_index and self._postproc_output is not None:
            return self._postproc_output

        out = self.pipeline.outputs()
        with wp.ScopedStream(self._stream):
            self._postproc_output = self._postproc.process(
                out["DepthIToF"],
                out["Amplitude"],
                self._postproc_params,
                freqs=(self.config.mod_freq_0_hz, self.config.mod_freq_1_hz),
                amp1=out["Amp1"],
                amp2=out["Amp2"],
                phase0=out["Phase0"],
                phase1=out["Phase1"],
                exposure_s=self.pipeline.frame_exposure_s,
            )
        self._postproc_frame_index = self.frame_index
        if not self._has_frame:
            self._postproc.reset_temporal()
        return self._postproc_output

    def reset_postprocessing(self, *, disable: bool = False) -> None:
        """Discard history until a new acquisition; optionally stop processing."""
        self._postproc.reset_temporal()
        self._postproc_output = None
        self._postproc_frame_index = -1
        self._has_frame = False
        if disable:
            self._postproc_params = None

    def synchronize(self) -> None:
        """Block until this sensor's pending work has finished."""
        wp.synchronize_stream(self._stream)

    def apply_config(self, config: ToFSensorConfig) -> None:
        """Swap in new sensor parameters, rebuilding the pipeline if needed.

        Resolution changes rebuild the render products too, so prefer changing
        exposure/frequency/noise, which are cheap.
        """
        if not _same_render_grid(config, self.config):
            raise ValueError(
                "changing resolution, supersampling or row binning requires recreating the sensor"
            )
        debug.trace(f"{self.name} apply_config: replacing pipeline {id(self.pipeline):#x}")
        self.synchronize()
        device = self.pipeline.device
        self.config = config
        self.pipeline = ITofPipeline(
            config, device=device, seed=self._seed, transient=self.render_mode == "transient"
        )
        debug.trace(f"{self.name} apply_config: new pipeline {id(self.pipeline):#x}")
        self.reset_postprocessing()
        if self.renderer is not None:
            self.renderer.config = config
        else:
            ss_width, ss_height = config.ss_resolution
            self._depth_out = self.pipeline.depth.reshape((ss_height, ss_width, 1))

    def apply_path_tracer(self, path_tracer: PathTracerConfig) -> None:
        """Retune the path tracer and reset depth history. No-op outside transient mode."""
        if self.renderer is not None:
            self.renderer.apply(path_tracer)
            self.reset_postprocessing()

    @property
    def path_tracer(self) -> PathTracerConfig | None:
        return self.renderer.pt_config if self.renderer is not None else None

    def destroy(self) -> None:
        """Detach the render products. The USD prims are left to the caller."""
        self.reset_postprocessing(disable=True)
        for sensor in (self._composite, self._ambient):
            if sensor is not None:
                try:
                    sensor._invalidate_sensor()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    pass
        self._composite = None
        self._ambient = None
        self.renderer = None
        if self._exposure_override is not None:
            self._exposure_override.close()
            self._exposure_override = None

    def __repr__(self) -> str:
        return (
            f"<ToFSensor {self.name!r} {self.render_mode} "
            f"frame={self.frame_index} at {self.rig.root_path}>"
        )


class SensorManager:
    """Owns a set of independent :class:`ToFSensor` instances."""

    #: Refuse to author more than this. Each sensor costs two RTX render
    #: products at the supersampled resolution, which is the real limit.
    MAX_SENSORS = 8

    def __init__(self, stage=None, parent_path: str = "/World/ToF", device: str = "cuda:0") -> None:
        #: Only set for stages built outside a USD context (offline tests). When
        #: None the live stage is resolved on every access instead.
        self._fixed_stage = stage
        self.parent_path = parent_path
        self.device = device
        self._sensors: dict[str, ToFSensor] = {}
        #: How each sensor was spawned, so it can be re-authored on a resize.
        self._spawn: dict[str, dict] = {}
        self._stage_id = None
        self._subscription = None
        self._timeline_subscription = None
        self._render_lock = None
        self._tick = 0
        #: Per-tick sensor-model timing; None until :meth:`enable_timing`.
        self.timer: FrameTimer | None = None
    @property
    def stage(self):
        """The live USD stage, never a cached handle.

        New/Open Scene destroys the stage and builds another one, and every call
        on a held handle to the old stage then fails with an opaque
        ``Boost.Python.ArgumentError``. So the stage is looked up each time, and
        a swap drops every sensor: their prims and render products died with the
        stage that held them.
        """
        if self._fixed_stage is not None:
            return self._fixed_stage
        import omni.usd

        context = omni.usd.get_context()
        stage_id = context.get_stage_id()
        if stage_id != self._stage_id:
            if self._stage_id is not None:
                self._forget_all()
            self._stage_id = stage_id
        return context.get_stage()

    def _forget_all(self) -> None:
        """Drop every sensor without touching the stage they were authored into."""
        self.stop()
        for sensor in self._sensors.values():
            sensor.destroy()
        self._sensors.clear()
        self._spawn.clear()

    # ── Membership ────────────────────────────────────────────────────────────
    def add(self, name: str | None = None, **kwargs) -> ToFSensor:
        """Author and attach a new sensor. Returns it."""
        # Resolve the stage first: it may retire sensors left over from a
        # closed stage, which frees both a name and a slot.
        stage = self.stage
        if stage is None:
            raise RuntimeError("no USD stage is open")
        if len(self._sensors) >= self.MAX_SENSORS:
            raise RuntimeError(f"at most {self.MAX_SENSORS} sensors are supported")
        if name is None:
            index = 0
            while f"Camera_{index}" in self._sensors:
                index += 1
            name = f"Camera_{index}"
        if name in self._sensors:
            raise ValueError(f"a sensor named {name!r} already exists")
        kwargs.setdefault("parent_path", self.parent_path)
        kwargs.setdefault("device", self.device)
        sensor = ToFSensor(stage, name, **kwargs)
        self._sensors[name] = sensor
        self._spawn[name] = dict(kwargs)
        return sensor

    def remove(self, name: str) -> None:
        """Detach a sensor and delete its prims.

        Removing a name that is already gone is a no-op: a stage swap retires
        sensors behind the UI's back, so the button can outlive the sensor.
        """
        stage = self.stage  # may retire sensors from a stage that was closed
        sensor = self._sensors.pop(name, None)
        self._spawn.pop(name, None)
        if sensor is None:
            return
        sensor.destroy()
        if stage is not None and stage.GetPrimAtPath(sensor.rig.root_path).IsValid():
            stage.RemovePrim(sensor.rig.root_path)

    def reconfigure(self, name: str, config: ToFSensorConfig) -> ToFSensor:
        """Apply *config* to a sensor, re-authoring it if the render size moved.

        Render-product resolution and projection are fixed when the sensor is
        created, so a change to width/height/supersample/row_binning cannot be
        applied in place.
        """
        _ = self.stage  # may retire sensors from a stage that was closed
        sensor = self._sensors[name]
        if _same_render_grid(config, sensor.config):
            sensor.apply_config(config)
            return sensor
        return self.respawn(name, config=config)

    def set_render_mode(self, name: str, render_mode: str) -> ToFSensor:
        """Switch a sensor between RTX and path-traced acquisition.

        Always a respawn: the two modes own different GPU resources (render
        products versus a BVH) and their pipelines allocate different inputs.
        The sensor keeps its settings but takes the new mode's calibration
        preset, because the modes' photon-conversion and noise values are not
        portable between them.
        """
        _ = self.stage
        sensor = self._sensors[name]
        if sensor.render_mode == render_mode:
            return sensor
        old = ToFSensorConfig.for_render_mode(sensor.render_mode)
        new = ToFSensorConfig.for_render_mode(render_mode)
        calibration = {
            field.name: getattr(new, field.name)
            for field in dataclasses.fields(new)
            if getattr(new, field.name) != getattr(old, field.name)
        }
        config = dataclasses.replace(sensor.config, **calibration)
        return self.respawn(name, render_mode=render_mode, config=config)

    def respawn(self, name: str, **overrides) -> ToFSensor:
        """Re-author a sensor from scratch with some spawn arguments replaced.

        Whatever changed since the sensor was added carries over unless it is
        overridden: its config, rig pose, path-tracer settings and enabled flag.
        """
        stage = self.stage
        order = list(self._sensors)
        sensor = self._sensors[name]
        kwargs = dict(self._spawn[name], config=sensor.config,
                      **rig_mod.read_rig_pose(stage, sensor.rig.root_path))
        if sensor.path_tracer is not None:
            kwargs["path_tracer"] = sensor.path_tracer
        kwargs.update(overrides)
        enabled = sensor.enabled
        self.remove(name)
        replacement = self.add(name, **kwargs)
        replacement.enabled = enabled
        # Keep the original ordering so the UI's camera list does not jump.
        self._sensors = {key: self._sensors[key] for key in order}
        return replacement

    def clear(self) -> None:
        """Remove every sensor and its prims."""
        for name in list(self._sensors):
            self.remove(name)

    def __len__(self) -> int:
        return len(self._sensors)

    def __iter__(self):
        return iter(self._sensors.values())

    def __getitem__(self, name: str) -> ToFSensor:
        return self._sensors[name]

    @property
    def names(self) -> list[str]:
        # Touch the stage so a closed one retires its sensors before the UI
        # renders a list of cameras that no longer exist.
        _ = self.stage
        return list(self._sensors)

    # ── Ticking ───────────────────────────────────────────────────────────────
    def acquire_all(self) -> int:
        """Run every enabled sensor once. Returns how many produced a frame."""
        return sum(1 for sensor in self._sensors.values() if sensor.acquire())

    def synchronize(self) -> None:
        """Block until every sensor's pending work has finished."""
        for sensor in self._sensors.values():
            sensor.synchronize()

    def enable_timeline_control(self) -> None:
        """Start acquisition when the Isaac Sim timeline plays and stop it on stop."""
        import omni.timeline
        import omni.replicator.core as rep

        timeline = omni.timeline.get_timeline_interface()
        rep.orchestrator.set_capture_on_play(True)
        self._timeline_subscription = timeline.get_timeline_event_stream().create_subscription_to_pop(
            self._on_timeline_event, name="ifx.sensor.tof.timeline"
        )
        if timeline.is_playing():
            self._start_or_log()

    def _start_or_log(self) -> None:
        """Start capture; report a refusal (missing scene partitioning) in the Kit log."""
        try:
            self.start()
        except RuntimeError as error:
            import carb

            carb.log_error(str(error))

    def _on_timeline_event(self, event) -> None:
        import omni.timeline

        if debug.enabled() and event.type in (
            int(omni.timeline.TimelineEventType.PLAY),
            int(omni.timeline.TimelineEventType.STOP),
            int(omni.timeline.TimelineEventType.PAUSE),
        ):
            debug.trace(f"timeline event type={event.type} playing={omni.timeline.get_timeline_interface().is_playing()}")
        if event.type == int(omni.timeline.TimelineEventType.PLAY):
            self._start_or_log()
        elif event.type == int(omni.timeline.TimelineEventType.STOP):
            self.stop()

    def close(self) -> None:
        """Stop acquisition and remove every sensor."""
        self.stop()
        self._timeline_subscription = None
        self.clear()

    def start(self) -> None:
        """Arm live capture and subscribe the per-tick acquisition callback."""
        import carb.eventdispatcher
        import omni.kit.app

        debug.trace(f"start: sensors={self.names}")
        _ = self.stage  # may retire sensors from a stage that was closed
        self.stop()
        self._tick = 0
        # Both only matter to sensors reading RTX render products. A stage of
        # purely path-traced sensors renders nothing through RTX, so requiring
        # a partitioning flag it does not use would be gratuitous.
        if any(sensor.render_mode == "rtx" for sensor in self._sensors.values()):
            rig_mod.require_scene_partitioning()
            self._render_lock = rig_mod.RenderSettingsLock()
        # order=1 puts this after replicator's own order=0 capture observer, so
        # the AOVs read here belong to the frame just rendered.
        self._subscription = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.kit.app.GLOBAL_EVENT_UPDATE,
            on_event=self._on_update,
            observer_name="ifx.sensor.tof.acquire",
            order=1,
        )
        debug.trace("start: done")

    def _on_update(self, _event) -> None:
        if not self.is_running:
            return
        self._tick += 1
        # Every step of the first ticks after Play, then one tick in 300.
        debug.set_verbose(self._tick <= 40 or self._tick % 300 == 0)
        debug.trace_verbose(f"tick {self._tick} begin")
        if self._render_lock is not None:
            self._render_lock.enforce()
        if self._tick <= _RTX_WARMUP_TICKS and any(
            sensor.render_mode == "rtx" for sensor in self._sensors.values()
        ):
            debug.trace_verbose(f"tick {self._tick} skipped (warm-up)")
            return
        if self.timer is None:
            self.acquire_all()
            debug.trace_verbose(f"tick {self._tick} end")
            return
        started = time.perf_counter()
        self.acquire_all()
        self.synchronize()
        self.timer.record(time.perf_counter() - started)
        debug.trace_verbose(f"tick {self._tick} end")

    def enable_timing(self, enabled: bool = True) -> FrameTimer | None:
        """Time every tick's sensor work (all sensors: model, post-processing, GPU sync).

        The span starts after RTX has rendered the frame and covers
        :meth:`acquire_all` plus a GPU synchronisation, so it is the sensor-model
        cost per scene frame, not the end-to-end frame time. The synchronisation
        removes the overlap of the sensor work with the next render, which is why
        timing is off by default. Returns the (reset) timer, or None when disabled;
        read ``timer.summary()`` for the median and the 95th percentile.
        """
        self.timer = FrameTimer() if enabled else None
        return self.timer

    def invalidate_scene(self) -> int:
        """Force every path-traced sensor to rebuild its BVH from the stage.

        Geometry is flattened once and reused, so this is how edits to the scene
        reach the tracer. Returns how many sensors were affected.
        """
        _ = self.stage
        affected = 0
        for sensor in self._sensors.values():
            if sensor.renderer is not None:
                sensor.renderer.invalidate()
                affected += 1
        return affected

    def stop(self) -> None:
        """Unsubscribe from the update loop and reset every sensor's history."""
        debug.set_verbose(False)
        debug.trace(f"stop: running={self.is_running} lock={self._render_lock is not None}")
        subscription, self._subscription = self._subscription, None
        if subscription is not None:
            reset = getattr(subscription, "reset", None)
            if callable(reset):
                reset()
        lock, self._render_lock = self._render_lock, None
        if lock is not None:
            lock.close()
        for sensor in self._sensors.values():
            sensor.synchronize()
            sensor.reset_postprocessing()
        debug.trace("stop: done")

    @property
    def is_running(self) -> bool:
        return self._subscription is not None

    def render_settings(self) -> dict:
        """The RTX render settings in effect, for recording next to captured data.

        ``rtx`` holds the pinned and recorded Kit settings (see
        :data:`.scene.rig.PINNED_RENDER_SETTINGS`), ``cameras`` the exposure
        attributes of every RTX camera prim. Empty unless capture is running
        with at least one RTX sensor, because only then are the settings held.
        """
        if self._render_lock is None:
            return {}
        stage = self.stage
        cameras = {}
        for sensor in self._sensors.values():
            if sensor.render_mode != "rtx":
                continue
            for label, path in (("composite", sensor.rig.camera_path), ("ambient", sensor.rig.ambient_camera_path)):
                prim = stage.GetPrimAtPath(path)
                cameras[f"{sensor.name}/{label}"] = {
                    attribute: prim.GetAttribute(attribute).Get()
                    for attribute in rig_mod.CAMERA_EXPOSURE_ATTRIBUTES
                    if prim.HasAttribute(attribute)
                }
        return {"rtx": self._render_lock.effective(), "cameras": cameras}
