# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""The "IFX iToF Sensors" window: spawn cameras, tune them, and watch their output."""

from __future__ import annotations

import dataclasses
import time

import omni.kit.app
import omni.ui as ui

from itof_core import USE_CASES
from itof_core import postproc

from . import debug
from .preview import PreviewSurface
from .scene.rig import SCENE_PARTITIONING_SETTING, scene_partitioning_enabled
from .transient import RENDER_MODES

#: (label, source key, colour-mapped, unit) for the AOV selector.
_AOVS = (
    ("Depth (iToF)", "DepthIToF", True, "m"),
    ("Depth (ground truth)", "DepthTruth", True, "m"),
    ("Amplitude", "Amplitude", False, ""),
    ("Grayscale", "Grayscale", False, ""),
    ("Phase 0", "Phase0", True, "rad"),
    ("Phase 1", "Phase1", True, "rad"),
    ("HDR composite", "HdrComposite", False, ""),
    ("HDR ambient", "HdrAmbient", False, ""),
)

#: AOVs that only exist when RTX produced the frame. The path tracer has no HDR
#: render, so these have no source in that mode. (Its grayscale is the active-light
#: luminance equivalent of the pedestal.)
_RTX_ONLY_AOVS = frozenset({"HdrComposite", "HdrAmbient"})

_RENDER_MODE_LABELS = {
    "rtx": "RTX (analytic, single-path)",
    "transient": "Path traced (transient, MPI)",
}

_SUPERSAMPLE_CHOICES = (1, 2, 4)
_REFRESH_HZ = 10.0
_POSTPROC_LIMITS = {
    "saturation_fraction": (0.0, 1.0),
    "temporal_alpha": (0.0, 1.0),
    "temporal_reset_sigma": (0.0, 100.0),
    "filter_levels": (0, postproc.MAX_FILTER_LEVELS),
    "flying_pixel_min_neighbors": (0, 4),
}

#: Warning text colour, ABGR.
_WARNING_COLOR = 0xFF00A5FF


class SensorWindow:
    """Owns the window. All sensor state lives in the SensorManager it drives."""

    def __init__(self, title: str, manager):
        self._manager = manager
        self._previews = [PreviewSurface(), PreviewSurface()]
        self._providers = [ui.ByteImageProvider(), ui.ByteImageProvider()]
        self._selected = 0
        self._aovs_selected = [0, 0]
        #: Index into USE_CASES; follows the selected sensor (see _sync_from_sensor).
        self._use_case = 0
        self._supersample = 0
        self._ranges = [(0.0, 0.0), (0.0, 0.0)]
        self._last_refresh = 0.0
        self._last_frames = 0
        self._last_time = time.perf_counter()
        self._rate = 0.0
        self._status = "ok"
        #: Applies only to the "Depth (iToF)" AOV preview; the sensor's own
        #: raw pipeline output is never mutated by this. On by default: the
        #: filtered depth is the most accurate.
        self._postproc_enabled = True
        self._postproc_params = postproc.PostProcessParams()
        #: Colour the depth preview by the frame's own min/max instead of the
        #: fixed 0..depth-colour-max scale. Display only -- no effect on sensor output.
        self._depth_autorange = False
        #: Upper end of the fixed depth colour scale; None = the sensor's unambiguous range.
        self._depth_max_range: float | None = None
        #: RTX-mode cameras cannot capture without it, and it cannot change at runtime.
        self._partitioning_enabled = scene_partitioning_enabled()
        self._labels: dict[str, ui.Label] = {}
        self._output_labels: list[dict[str, ui.Label]] = [{}, {}]
        self._images: list[ui.ImageWithProvider | None] = [None, None]
        #: Last camera list drawn, so the window can notice sensors that were
        #: retired without a button press (New/Open Scene closes their stage).
        self._known_names: list[str] = []

        self._window = ui.Window(title, width=440, height=760, visible=False)
        self._window.frame.set_build_fn(self._build)

        self._subscription = (
            omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                self._on_update, name="ifx.sensor.tof.ui"
            )
        )

    # ── window plumbing ──────────────────────────────────────────────────────
    @property
    def visible(self) -> bool:
        return bool(self._window and self._window.visible)

    def toggle(self) -> None:
        if self._window:
            self._window.visible = not self._window.visible

    def destroy(self) -> None:
        self._subscription = None
        for sensor in self._manager:
            sensor.reset_postprocessing(disable=True)
        if self._window is not None:
            self._window.destroy()
            self._window = None

    # ── construction ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        names = self._manager.names
        self._known_names = names
        self._selected = min(self._selected, max(len(names) - 1, 0))

        with ui.ScrollingFrame():
            with ui.VStack(spacing=8, height=0):
                if not self._partitioning_enabled:
                    self._build_partitioning_warning()
                self._build_cameras(names)
                if names:
                    self._build_config()
                    self._build_postproc()
                    self._build_preview()
                else:
                    ui.Label("Add a camera to begin, then press Play on the timeline "
                             "to start capture.", height=28, word_wrap=True,
                             alignment=ui.Alignment.CENTER)

    def _build_partitioning_warning(self) -> None:
        ui.Label(
            "RTX scene partitioning is off, so RTX-mode cameras cannot capture. "
            f"Restart Isaac Sim with --{SCENE_PARTITIONING_SETTING}=true (see the README). "
            "Path-traced cameras are not affected.",
            word_wrap=True, style={"color": _WARNING_COLOR})

    def _build_cameras(self, names) -> None:
        with ui.CollapsableFrame("Cameras", height=0):
            with ui.VStack(spacing=6, height=0):
                with ui.HStack(spacing=6, height=24):
                    ui.Button("Add Camera", clicked_fn=self._on_add)
                    ui.Button("Remove Camera", clicked_fn=self._on_remove,
                              enabled=bool(names))
                if names:
                    with ui.HStack(spacing=6, height=22):
                        ui.Label("Camera", width=110)
                        combo = ui.ComboBox(self._selected, *names)
                        combo.model.add_item_changed_fn(self._on_camera_changed)
                self._labels["status"] = ui.Label(self._status_text(), height=20)

    def _build_config(self) -> None:
        sensor = self._current()
        if sensor is None:
            return
        self._sync_from_sensor()
        use_cases = list(USE_CASES)
        with ui.CollapsableFrame("Configuration", height=0):
            with ui.VStack(spacing=6, height=0):
                with ui.HStack(spacing=6, height=22):
                    ui.Label("Use case", width=110)
                    combo = ui.ComboBox(self._use_case, *use_cases)
                    combo.model.add_item_changed_fn(self._on_use_case_changed)
                with ui.HStack(spacing=6, height=22):
                    ui.Label("Supersample", width=110)
                    combo = ui.ComboBox(
                        self._supersample, *(f"{n}x  ({n * n} render px/px)"
                                             for n in _SUPERSAMPLE_CHOICES))
                    combo.model.add_item_changed_fn(self._on_supersample_changed)
                with ui.HStack(spacing=6, height=22):
                    ui.Label("Render mode", width=110)
                    combo = ui.ComboBox(
                        RENDER_MODES.index(sensor.render_mode),
                        *(_RENDER_MODE_LABELS[mode] for mode in RENDER_MODES))
                    combo.model.add_item_changed_fn(self._on_render_mode_changed)
                freqs_mhz = " / ".join(
                    f"{f / 1e6:.3f}"
                    for f in (sensor.config.mod_freq_0_hz, sensor.config.mod_freq_1_hz)[: sensor.config.n_freq]
                )
                ui.Label(
                    f"{freqs_mhz} MHz     "
                    f"unambiguous to {sensor.config.r_beat:.2f} m     "
                    f"{sensor.config.frame_rate_hz:.1f} fps sensor-limited",
                    height=20,
                )
        if sensor.render_mode == "transient":
            self._build_path_tracer(sensor)

    def _build_path_tracer(self, sensor) -> None:
        pt = sensor.path_tracer
        with ui.CollapsableFrame("Path tracer", height=0):
            with ui.VStack(spacing=6, height=0):
                self._int_field("Samples/px", pt.samples_per_pixel, "samples_per_pixel")
                self._int_field("Bounces", pt.max_bounces, "max_bounces")
                self._int_field("Light samples", pt.light_samples, "light_samples")
                self._float_field("Fallback albedo", pt.albedo, "albedo")
                ui.Button("Rebuild scene", height=24,
                          clicked_fn=self._on_rebuild_scene)
                ui.Label(
                    "Bounces 1 is direct-only and matches RTX; 2+ adds multi-path.",
                    height=20,
                )
                ui.Label(self._material_summary(sensor), height=20)

    def _material_summary(self, sensor) -> str:
        """What the tracer resolved the stage's surfaces to, after the last rebuild."""
        renderer = sensor.renderer
        materials = renderer.materials if renderer is not None else []
        if not materials:
            return "Materials: from USD bindings; Albedo is the fallback."
        shown = ", ".join(
            f"{m.name.rsplit('/', 1)[-1]} (d {m.diffuse_reflectance:.2f}"
            f"/s {m.specular_reflectance:.2f})"
            for m in materials[:4]
        )
        more = f" +{len(materials) - 4} more" if len(materials) > 4 else ""
        return f"Materials: {shown}{more}"

    def _int_field(self, label: str, value: int, field: str) -> None:
        with ui.HStack(spacing=6, height=22):
            ui.Label(label, width=110)
            widget = ui.IntDrag(min=1, max=4096)
            widget.model.set_value(int(value))
            widget.model.add_end_edit_fn(
                lambda model, field=field: self._on_path_tracer_changed(
                    field, model.as_int))

    def _float_field(self, label: str, value: float, field: str) -> None:
        with ui.HStack(spacing=6, height=22):
            ui.Label(label, width=110)
            widget = ui.FloatDrag(min=0.0, max=1.0 if field == "albedo" else 1.0e6, step=0.01)
            widget.model.set_value(float(value))
            widget.model.add_end_edit_fn(
                lambda model, field=field: self._on_path_tracer_changed(
                    field, model.as_float))

    def _build_postproc(self) -> None:
        """Post-processing controls, applied to the "Depth (iToF)" preview only.

        One row per :class:`~itof_core.postproc.PostProcessParams` field, built via
        introspection, bounded by ``_POSTPROC_LIMITS`` where listed; the selected
        sensor processes acquisitions, independently of the preview refresh rate.
        """
        with ui.CollapsableFrame("Post-Processing", height=0, collapsed=True):
            with ui.VStack(spacing=6, height=0):
                with ui.HStack(spacing=6, height=22):
                    cb = ui.CheckBox(width=20)
                    cb.model.set_value(self._postproc_enabled)
                    cb.model.add_value_changed_fn(self._on_postproc_enabled_changed)
                    ui.Label("Enable  (applies to the \"Depth (iToF)\" preview)", height=20)
                for field in dataclasses.fields(self._postproc_params):
                    self._postproc_field_row(field)

    def _postproc_field_row(self, field: dataclasses.Field) -> None:
        value = getattr(self._postproc_params, field.name)
        with ui.HStack(spacing=6, height=22):
            ui.Label(field.name, width=220)
            if isinstance(value, bool):
                widget = ui.CheckBox(width=20)
                widget.model.set_value(value)
                widget.model.add_value_changed_fn(
                    lambda m, name=field.name: self._on_postproc_field_changed(name, bool(m.as_bool)))
            elif isinstance(value, int):
                lower, upper = _POSTPROC_LIMITS.get(field.name, (0, 100_000))
                widget = ui.IntDrag(min=lower, max=upper)
                widget.model.set_value(value)
                widget.model.add_end_edit_fn(
                    lambda m, name=field.name: self._on_postproc_field_changed(name, int(m.as_int)))
            else:
                lower, upper = _POSTPROC_LIMITS.get(field.name, (0.0, 100_000.0))
                widget = ui.FloatDrag(min=lower, max=upper, step=0.01)
                widget.model.set_value(float(value))
                widget.model.add_end_edit_fn(
                    lambda m, name=field.name: self._on_postproc_field_changed(name, float(m.as_float)))

    def _build_preview(self) -> None:
        with ui.CollapsableFrame("Output", height=0):
            with ui.VStack(spacing=12, height=0):
                self._build_depth_color_controls()
                options = tuple(a[0] for a in self._aovs())
                maximum = len(options) - 1
                self._aovs_selected = [
                    min(index, maximum) for index in self._aovs_selected]
                for view_index in range(2):
                    with ui.VStack(spacing=6, height=0):
                        with ui.HStack(spacing=6, height=22):
                            ui.Label(f"AOV {view_index + 1}", width=110)
                            combo = ui.ComboBox(
                                self._aovs_selected[view_index], *options)
                            combo.model.add_item_changed_fn(
                                lambda model, item, index=view_index:
                                self._on_aov_changed(index, model, item))
                        image = ui.ImageWithProvider(
                            self._providers[view_index], width=ui.Fraction(1.0),
                            height=self._image_height(view_index, 400),
                            fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
                        image.set_computed_content_size_changed_fn(
                            lambda index=view_index: self._fit_image(index))
                        self._images[view_index] = image
                        labels = self._output_labels[view_index]
                        labels["range"] = ui.Label("", height=20)
                        labels["stats"] = ui.Label("", height=20)

    def _build_depth_color_controls(self) -> None:
        """Display-only controls for how the depth AOVs are coloured."""
        sensor = self._current()
        with ui.HStack(spacing=6, height=22):
            cb = ui.CheckBox(width=20)
            cb.model.set_value(self._depth_autorange)
            cb.model.add_value_changed_fn(self._on_depth_autorange_changed)
            ui.Label("Auto-range depth colors", height=20)
        with ui.HStack(spacing=6, height=22):
            ui.Label("Depth color max (m)", width=220)
            depth_range = ui.FloatDrag(min=0.0, max=sensor.config.r_beat, step=0.1)
            depth_range.model.set_value(self._depth_color_max(sensor))
            depth_range.model.add_end_edit_fn(self._on_depth_max_range_changed)

    def _depth_color_max(self, sensor) -> float:
        """Upper end of the fixed depth colour scale, capped at the unambiguous range."""
        r_beat = sensor.config.r_beat
        return r_beat if self._depth_max_range is None else min(self._depth_max_range, r_beat)

    def _image_height(self, view_index: int, width: float) -> ui.Length:
        preview = self._previews[view_index]
        aspect = preview.height / preview.width if preview.width else 0.75
        sensor = self._current()
        if sensor is not None:
            # Raw renders have binned rows (2:1 pixels); show them at the output's shape.
            aspect = sensor.config.height / sensor.config.width
        return ui.Pixel(max(width * aspect, 1.0))

    def _fit_image(self, view_index: int) -> None:
        """Track the image width (window width) with a matching aspect-correct height."""
        image = self._images[view_index]
        if image is None or image.computed_width <= 0:
            return
        height = self._image_height(view_index, image.computed_width)
        if abs(image.computed_height - height.value) > 0.5:
            image.height = height

    def _aovs(self):
        """The AOVs the current sensor can actually produce."""
        sensor = self._current()
        if sensor is None or sensor.render_mode == "rtx":
            return _AOVS
        return tuple(aov for aov in _AOVS if aov[1] not in _RTX_ONLY_AOVS)

    # ── callbacks ────────────────────────────────────────────────────────────
    def _current(self):
        names = self._manager.names
        if not names:
            return None
        return self._manager[names[min(self._selected, len(names) - 1)]]

    def _rebuild(self) -> None:
        if self._window is not None:
            self._window.frame.rebuild()

    def _clear_previews(self) -> None:
        self._ranges = [(0.0, 0.0), (0.0, 0.0)]
        for preview, provider in zip(self._previews, self._providers):
            preview.clear()
            provider.set_bytes_data_from_gpu(
                preview.ptr, [preview.width, preview.height])

    def _guard(self, action) -> None:
        try:
            action()
            self._status = "ok"
        except Exception as error:  # surfaced in the window, not just the console
            self._status = f"{type(error).__name__}: {error}"

    def _status_text(self) -> str:
        running = self._manager.is_running
        if self._status == "ok":
            return "running" if running else "stopped - press Play on the timeline to start capture"
        return f"{'running' if running else 'stopped'} - {self._status}"

    def _on_add(self) -> None:
        self._guard(lambda: self._manager.add())
        self._selected = max(len(self._manager) - 1, 0)
        if self._status == "ok":
            self._clear_previews()
        self._known_names = self._manager.names
        self._rebuild()

    def _on_remove(self) -> None:
        sensor = self._current()
        if sensor is not None:
            self._guard(lambda: self._manager.remove(sensor.name))
            self._selected = max(self._selected - 1, 0)
            if self._status == "ok":
                self._clear_previews()
            # Recorded here, not only in _build: the rebuild is deferred, and
            # _on_update would otherwise report this as a scene change.
            self._known_names = self._manager.names
            self._rebuild()

    def _on_camera_changed(self, model, _item) -> None:
        previous = self._current()
        if previous is not None:
            previous.reset_postprocessing(disable=True)
        self._selected = model.get_item_value_model().as_int
        self._clear_previews()
        self._sync_from_sensor()
        self._rebuild()

    def _on_aov_changed(self, view_index, model, _item) -> None:
        self._aovs_selected[view_index] = model.get_item_value_model().as_int

    def _on_render_mode_changed(self, model, _item) -> None:
        sensor = self._current()
        if sensor is None:
            return
        mode = RENDER_MODES[model.get_item_value_model().as_int]
        self._guard(lambda: self._manager.set_render_mode(sensor.name, mode))
        # The AOV list shrinks in transient mode, so a selection made in RTX
        # mode can point past its end.
        maximum = len(self._aovs()) - 1
        self._aovs_selected = [min(index, maximum) for index in self._aovs_selected]
        self._rebuild()

    def _on_path_tracer_changed(self, field: str, value) -> None:
        sensor = self._current()
        if sensor is None or sensor.path_tracer is None:
            return
        config = dataclasses.replace(sensor.path_tracer, **{field: value})
        self._guard(lambda: sensor.apply_path_tracer(config))

    def _on_rebuild_scene(self) -> None:
        self._guard(self._manager.invalidate_scene)

    def _on_use_case_changed(self, model, _item) -> None:
        self._use_case = model.get_item_value_model().as_int
        sensor = self._current()
        if sensor is None:
            return
        use_case = USE_CASES[list(USE_CASES)[self._use_case]]
        config = use_case.apply(sensor.config)
        debug.trace(f"use case -> {list(USE_CASES)[self._use_case]} running={self._manager.is_running}")
        self._guard(lambda: self._manager.reconfigure(sensor.name, config))
        debug.trace("use case: reconfigured")
        self._rebuild()

    def _on_supersample_changed(self, model, _item) -> None:
        self._supersample = model.get_item_value_model().as_int
        sensor = self._current()
        if sensor is None:
            return
        factor = _SUPERSAMPLE_CHOICES[self._supersample]
        config = dataclasses.replace(sensor.config, supersample=factor)
        self._guard(lambda: self._manager.reconfigure(sensor.name, config))
        self._rebuild()

    def _on_postproc_enabled_changed(self, model) -> None:
        self._postproc_enabled = bool(model.as_bool)
        if not self._postproc_enabled:
            for sensor in self._manager:
                sensor.reset_postprocessing(disable=True)

    def _on_depth_autorange_changed(self, model) -> None:
        self._depth_autorange = bool(model.as_bool)

    def _on_depth_max_range_changed(self, model) -> None:
        self._depth_max_range = max(float(model.as_float), 1.0e-6)

    def _on_postproc_field_changed(self, name: str, value) -> None:
        limits = _POSTPROC_LIMITS.get(name)
        if limits is not None and not limits[0] <= value <= limits[1]:
            self._status = f"{name} must be finite and in [{limits[0]:g}, {limits[1]:g}]"
            return
        self._postproc_params = dataclasses.replace(self._postproc_params, **{name: value})

    def _sync_from_sensor(self) -> None:
        sensor = self._current()
        if sensor is None:
            return
        factor = sensor.config.supersample
        if factor in _SUPERSAMPLE_CHOICES:
            self._supersample = _SUPERSAMPLE_CHOICES.index(factor)
        for index, use_case in enumerate(USE_CASES.values()):
            if use_case.apply(sensor.config) == sensor.config:
                self._use_case = index
                break

    # ── per-tick refresh ─────────────────────────────────────────────────────
    def _on_update(self, _event) -> None:
        if not self.visible:
            return
        now = time.perf_counter()
        if now - self._last_refresh < 1.0 / _REFRESH_HZ:
            return
        self._last_refresh = now

        # Sensors can disappear without a button press when the stage is
        # replaced, which would otherwise leave dead names in the combo box.
        names = self._manager.names
        if names != self._known_names:
            # Set here as well as in _build: rebuild() is deferred to the next
            # frame, and until it runs this would ask for a rebuild every tick.
            self._known_names = names
            self._selected = min(self._selected, max(len(names) - 1, 0))
            self._clear_previews()
            if not names:
                self._status = "stage changed - cameras were removed"
            self._rebuild()
            return

        frames = sum(sensor.frame_index for sensor in self._manager)
        elapsed = now - self._last_time
        if elapsed > 0.5:
            self._rate = (frames - self._last_frames) / elapsed
            self._last_frames, self._last_time = frames, now

        sensor = self._current()
        if sensor is None:
            return
        if self._manager.is_running:
            self._guard(lambda: self._refresh_previews(sensor))
        self._refresh_labels(sensor)

    def _refresh_previews(self, sensor) -> None:
        with debug.step(f"{sensor.name} preview refresh"):
            sensor.synchronize()
            for view_index in range(2):
                self._refresh_preview(sensor, view_index)

    def _refresh_preview(self, sensor, view_index: int) -> None:
        aovs = self._aovs()
        self._aovs_selected[view_index] = min(
            self._aovs_selected[view_index], len(aovs) - 1)
        _, key, colorize, _ = aovs[self._aovs_selected[view_index]]

        if key == "HdrComposite":
            self._ranges[view_index] = self._previews[view_index].draw_hdr(
                sensor.pipeline.hdr_composite)
        elif key == "HdrAmbient":
            self._ranges[view_index] = self._previews[view_index].draw_hdr(
                sensor.pipeline.hdr_ambient)
        else:
            valid = None
            if key == "DepthTruth":
                source = sensor.pipeline.depth
            elif key == "DepthIToF" and self._postproc_enabled:
                source, valid = sensor.outputs_postprocessed(self._postproc_params)
                sensor.synchronize()
            else:
                source = sensor.outputs()[key]
            if key.startswith("Depth") and not self._depth_autorange:
                lo, hi, wrap = 0.0, self._depth_color_max(sensor), True
            else:
                lo, hi, wrap = None, None, False
            self._ranges[view_index] = self._previews[view_index].draw_scalar(
                source, lo, hi, colorize, valid=valid, wrap=wrap)

        preview = self._previews[view_index]
        self._providers[view_index].set_bytes_data_from_gpu(
            preview.ptr, [preview.width, preview.height])
        self._fit_image(view_index)

    def _refresh_labels(self, sensor) -> None:
        aovs = self._aovs()
        stats = (
            f"frame {sensor.frame_index}   dropped {sensor.frames_dropped}   "
            f"{self._rate:.1f} sensor-frames/s over {len(self._manager)} camera(s)")
        for view_index, labels in enumerate(self._output_labels):
            low, high = self._ranges[view_index]
            unit = aovs[min(self._aovs_selected[view_index], len(aovs) - 1)][3]
            if "range" in labels:
                labels["range"].text = (
                    f"range  {low:.3g} .. {high:.3g} {unit}".rstrip())
            if "stats" in labels:
                labels["stats"].text = stats
        if "status" in self._labels:
            self._labels["status"].text = self._status_text()
