# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""A sensor's window and preview: scene controls, test objects, tactile readouts and the pressure map preview."""

from __future__ import annotations

import asyncio
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import carb
import carb.settings
import carb.tokens
import numpy as np
import omni.kit.actions.core
import omni.kit.app
import omni.timeline
from isaacsim.util.debug_draw import _debug_draw
from omni import ui
from omni.kit.menu.utils import MenuItemDescription, add_menu_items, remove_menu_items
from omni.kit.viewport.utility import get_active_viewport_window
from omni.ui import scene as sc

from ifx_tactile_core import TactileFrame

from .images import placeholder_rgba, pressure_to_rgba, rgba_png_bytes
from .profile import SensorProfile
from .scenario import HydroelasticTactileScenario, PadMaterial, TestObjectState
from .taxel_view import SensorTopView, TaxelHistory, TaxelPlots
from .usd import ASSET_OBJECTS, SIMPLE_SHAPES, TestObjectConfig

LABEL_WIDTH = 112
ROW_HEIGHT = 24
BUTTON_HEIGHT = 28
DIM = 0xFF8C8C8C
BRIGHT = 0xFFE2E2E2
CARD = 0xFF2B2B2B
DISABLED_STYLE = {
    "Button:disabled": {"background_color": 0xFF262626},
    "Button.Label:disabled": {"color": 0xFF5C5C5C},
    "Field:disabled": {"color": 0xFF6E6E6E},
    "ComboBox:disabled": {"color": 0xFF6E6E6E},
}
"""Disabled controls read as inactive instead of looking like the enabled ones."""
VALUE_STYLE = {"background_color": 0x0, "color": BRIGHT, "padding": 4}
DOCK_SPACE_TITLE = "DockSpace"
"""Kit's main dock space: docking into its left side makes a full-height column left of everything else."""
PROPERTY_WINDOW_TITLE = "Property"
SIDEBAR_RATIO = 0.2
"""Share of the main window's width the sensor window takes when docked."""
DOCK_WAIT_FRAMES = 300
"""Frames to wait for the viewport and property windows at startup before giving up on docking."""
PREVIEW_IMAGES = ("pressure", "taxels")
SURFACE_LINE_WIDTH = 1.0
SURFACE_REDRAW_PERIOD = 0.2
"""[s] draw_lines converts every line in Python (~8 ms per 1000 triangles), so the wireframe refreshes at 5 Hz."""


@dataclass(frozen=True)
class ExtensionSettings:
    """Settings of a sensor extension, from ``[settings.exts."<ext id>"]``."""

    enable_test_object_controls: bool
    show_tactile_preview: bool
    show_contact_surface: bool
    contact_surface_on_top: bool
    preview_height: int
    preview_max_pressure: float
    preview_max_counts: float
    show_taxel_background: bool
    tactile_cell_size: float
    test_object_size: float
    test_object: TestObjectConfig
    captures_dir: Path


class TactileSensorWindow:
    """A sensor's window, its pressure map preview and their menu entry.

    A sensor extension creates one on startup with its :class:`SensorProfile` and calls :meth:`shutdown` on shutdown.
    """

    def __init__(self, profile: SensorProfile, ext_id: str) -> None:
        """Build the windows and register the menu entry."""
        self._profile = profile
        self._title = profile.title
        self._ext_id = ext_id
        self._settings = _read_extension_settings(profile)
        self._scenario = HydroelasticTactileScenario(
            profile,
            cell_size=self._settings.tactile_cell_size,
            test_object=self._settings.test_object,
            test_object_size=self._settings.test_object_size,
        )
        self._load_task: asyncio.Task | None = None
        self._is_loading_scene = False
        self._frame: TactileFrame | None = None

        self._preview_visible_model = ui.SimpleBoolModel(self._settings.show_tactile_preview)
        self._preview_visible_model.add_value_changed_fn(self._on_preview_visibility_changed)
        self._preview_frozen_model = ui.SimpleBoolModel(False)
        self._debug_draw = _debug_draw.acquire_debug_draw_interface()
        self._surface_drawn = False
        self._surface_drawn_at = 0.0
        self._surface_viewport_window = None
        self._surface_scene_view: sc.SceneView | None = None
        self._surface_visible_model = ui.SimpleBoolModel(self._settings.show_contact_surface)
        self._surface_on_top_model = ui.SimpleBoolModel(self._settings.contact_surface_on_top)
        for model in (self._surface_visible_model, self._surface_on_top_model):
            model.add_value_changed_fn(lambda _model: self._clear_contact_surface())
        self._pressure_colormap_options = ["Spectral", "Warm"]
        self._pressure_colormap_index = 0
        self._preview_max_pressure_model = _float_model(self._settings.preview_max_pressure / 1000.0)
        self._image_providers = {name: ui.ByteImageProvider() for name in PREVIEW_IMAGES}
        self._preview_image_data: dict[str, tuple[bytes, tuple[int, int]]] = {}
        self._preview_shape = self._pad_grid_shape()
        self._init_taxel_preview()

        self._status_model = _string_model("Idle")
        self._readout_models = {
            name: _string_model("-")
            for name in (
                "field_normal",
                "solver_normal",
                "solver_shear",
                "contact_area",
                "peak_pressure",
                "center_of_pressure",
                "faces",
                "physics_rate",
                "grid",
                "taxel_peak",
                "taxel_total",
            )
        }

        self._pad_stiffness_model = _float_model(0.0)
        self._pad_friction_model = _float_model(0.0)
        self._syncing_models = False
        for model in (self._pad_stiffness_model, self._pad_friction_model):
            model.add_value_changed_fn(self._on_pad_material_changed)
        self._test_object_models: dict[str, tuple[ui.SimpleFloatModel, ...]] = {}
        self._spawn_selection: dict[str, int] = {}

        self._window = ui.Window(
            self._title, width=420, height=720, visible=False, dockPreference=ui.DockPreference.LEFT_BOTTOM
        )
        self._window.set_visibility_changed_fn(self._on_visibility_changed)
        self._preview_window = ui.Window(
            f"{self._title} Preview",
            width=520,
            height=380,
            visible=False,
            dockPreference=ui.DockPreference.RIGHT_BOTTOM,
        )
        self._preview_window.set_visibility_changed_fn(self._on_preview_window_visibility_changed)

        action_registry = omni.kit.actions.core.get_action_registry()
        action_registry.register_action(
            ext_id,
            f"CreateUIExtension:{self._title}",
            self._toggle_window,
            description=f"Open {self._title} window",
        )
        self._menu_items = [
            MenuItemDescription(name=self._title, onclick_action=(ext_id, f"CreateUIExtension:{self._title}"))
        ]
        add_menu_items(self._menu_items, "IFX")

        self._set_placeholder_images()
        self._window.visible = True
        self._preview_window.visible = self._preview_visible_model.as_bool
        self._build_preview_window()
        self._dock_task = asyncio.ensure_future(self._dock_windows())
        self._update_sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self._on_update, name=f"{self._title} update")
        )
        self._timeline_sub = (
            omni.timeline.get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.STOP),
                self._on_timeline_stop,
                order=-1000,
                name=f"{self._title} timeline stop",
            )
        )

    def _init_taxel_preview(self) -> None:
        self._preview_max_counts_model = _float_model(self._settings.preview_max_counts)
        self._taxel_background_model = ui.SimpleBoolModel(self._settings.show_taxel_background)
        self._taxel_background_model.add_value_changed_fn(lambda _model: self._draw_taxels())
        self._taxel_delta: np.ndarray | None = None
        """Latest taxel counts minus the idle counts."""
        self._top_view = SensorTopView(self._profile)
        self._taxel_history = TaxelHistory()
        self._taxel_plots = TaxelPlots(self._profile.taxels)

    def shutdown(self) -> None:
        """Stop the simulation and release the windows and subscriptions."""
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
        self._load_task = None
        if not self._dock_task.done():
            self._dock_task.cancel()
        self._update_sub = None
        self._timeline_sub = None
        self._clear_contact_surface()
        if self._surface_scene_view is not None and self._surface_viewport_window is not None:
            self._surface_viewport_window.viewport_api.remove_scene_view(self._surface_scene_view)
            self._surface_scene_view = None
            self._surface_viewport_window = None
        _debug_draw.release_debug_draw_interface(self._debug_draw)
        self._debug_draw = None
        self._scenario.clear()
        remove_menu_items(self._menu_items, "IFX")
        omni.kit.actions.core.get_action_registry().deregister_action(self._ext_id, f"CreateUIExtension:{self._title}")
        self._preview_window = None
        self._window = None

    # ------------------------------------------------------------------ windows

    async def _dock_windows(self) -> None:
        """Dock the sensor window as the leftmost column and the preview as a tab next to the property panel."""
        app = omni.kit.app.get_app()
        for _ in range(DOCK_WAIT_FRAMES):
            dock_space = ui.Workspace.get_window(DOCK_SPACE_TITLE)
            properties = ui.Workspace.get_window(PROPERTY_WINDOW_TITLE)
            if dock_space is not None and properties is not None:
                break
            await app.next_update_async()
        else:
            return
        await app.next_update_async()
        if self._window is not None:
            self._window.dock_in(dock_space, ui.DockPosition.LEFT, SIDEBAR_RATIO)
        if self._preview_window is not None:
            self._preview_window.dock_in(properties, ui.DockPosition.SAME)
            await app.next_update_async()
            self._preview_window.focus()

    def _toggle_window(self) -> None:
        if self._window is not None:
            self._window.visible = not self._window.visible

    def _on_visibility_changed(self, visible: bool) -> None:
        if visible:
            self._build_ui()

    def _on_preview_visibility_changed(self, model: ui.SimpleBoolModel) -> None:
        if self._preview_window is not None:
            self._preview_window.visible = model.as_bool

    def _on_preview_window_visibility_changed(self, visible: bool) -> None:
        if self._preview_visible_model.as_bool != visible:
            self._preview_visible_model.set_value(visible)
        if visible:
            self._build_preview_window()

    def _rebuild_visible_ui(self) -> None:
        if self._window is not None and self._window.visible:
            self._build_ui()
        if self._preview_window is not None and self._preview_window.visible:
            self._build_preview_window()

    def _build_ui(self) -> None:
        if self._window is None:
            return
        with self._window.frame:
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            ):
                with ui.VStack(spacing=6, height=0, style=DISABLED_STYLE):
                    with _collapsable_group("Scene"):
                        self._build_scene_controls()
                    if self._settings.enable_test_object_controls:
                        with _collapsable_group("Test Objects"):
                            self._build_test_object_controls()
                    with _collapsable_group("Readout"):
                        self._build_readouts()
                    with _collapsable_group("Pad Material"):
                        self._build_pad_material_controls()

    def _build_preview_window(self) -> None:
        if self._preview_window is None:
            return
        rows, cols = self._preview_shape
        height = self._settings.preview_height
        width = max(1, round(height * cols / rows))
        with self._preview_window.frame:
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            ):
                with ui.VStack(spacing=6, height=0, style=DISABLED_STYLE):
                    with ui.HStack(spacing=6, height=22):
                        freeze_button = ui.Button(
                            "Resume" if self._preview_frozen_model.as_bool else "Freeze",
                            clicked_fn=self._toggle_preview_freeze,
                            height=22,
                            width=80,
                        )
                        _set_enabled(freeze_button, self._scenario.is_running)
                        export_button = ui.Button(
                            "Export data (.npz)",
                            clicked_fn=self._export_frame_data,
                            height=22,
                            width=130,
                        )
                        _set_enabled(export_button, self._frame is not None)
                    with ui.HStack(spacing=10, height=0):
                        _preview_image(
                            "Pressure",
                            self._image_providers["pressure"],
                            width,
                            height,
                            self._build_pressure_preview_controls,
                        )
                        view_height, view_width = self._top_view.shape
                        _preview_image(
                            "Taxel diff counts",
                            self._image_providers["taxels"],
                            max(1, round(height * view_width / view_height)),
                            height,
                            self._build_taxel_preview_controls,
                        )
                    with _collapsable_group("Taxel History"):
                        self._taxel_plots.build(0.0, self._preview_max_counts_model.as_float)

    # ------------------------------------------------------------------ scene

    def _build_scene_controls(self) -> None:
        busy = self._is_loading_scene
        loaded = self._scenario.is_loaded
        running = self._scenario.is_running
        with ui.VStack(spacing=6, height=0):
            with ui.HStack(spacing=6, height=BUTTON_HEIGHT):
                load_button = ui.Button(
                    "Loading" if busy else ("Reload" if loaded else "Load"), clicked_fn=self._load_scene
                )
                start_button = ui.Button("Start", clicked_fn=self._start)
                stop_button = ui.Button("Stop", clicked_fn=self._stop)
            _set_enabled(load_button, not busy and not running)
            _set_enabled(start_button, loaded and not busy and not running)
            _set_enabled(stop_button, running)
            _value(self._status_model, color=DIM)

    def _load_scene(self) -> None:
        if self._is_loading_scene:
            return
        self._is_loading_scene = True
        self._set_status("Loading scene...")
        self._rebuild_visible_ui()
        self._load_task = asyncio.ensure_future(self._load_scene_async())

    async def _load_scene_async(self) -> None:
        try:
            await self._scenario.load_async()
            self._set_status("Ready")
        except Exception as exc:
            carb.log_error(f"Failed to load {self._title} scene:\n{traceback.format_exc()}")
            self._set_status(f"Load failed: {exc}")
        finally:
            self._is_loading_scene = False
        self._test_object_models.clear()
        self._sync_pad_material_models()
        self._clear_readouts()
        self._preview_shape = self._pad_grid_shape()
        self._set_placeholder_images()
        self._rebuild_visible_ui()

    def _start(self) -> None:
        try:
            self._scenario.start()
        except Exception as exc:
            carb.log_error(f"Failed to start {self._title}:\n{traceback.format_exc()}")
            self._set_status(f"Start failed: {exc}")
            return
        self._set_status("Starting...")
        self._rebuild_visible_ui()

    def _stop(self) -> None:
        self._scenario.stop()

    def _on_timeline_stop(self, _event: Any) -> None:
        self._scenario.stop()
        self._frame = None
        self._preview_frozen_model.set_value(False)
        self._clear_contact_surface()
        self._clear_readouts()
        self._set_placeholder_images()
        if self._scenario.is_loaded:
            self._set_status("Stopped")
        self._rebuild_visible_ui()

    # ------------------------------------------------------------------ test objects

    def _build_test_object_controls(self) -> None:
        editable = self._scenario.is_loaded and not self._scenario.is_running and not self._is_loading_scene
        mass_editable = self._scenario.is_loaded and not self._is_loading_scene
        with ui.VStack(spacing=6, height=0):
            for label, kinds in (("Shape", SIMPLE_SHAPES), ("Asset", [asset.label for asset in ASSET_OBJECTS])):
                with ui.HStack(spacing=6, height=ROW_HEIGHT):
                    _label(label)
                    names = [kind[0].upper() + kind[1:] for kind in kinds]
                    combo = ui.ComboBox(self._spawn_selection.get(label, 0), *names, height=ROW_HEIGHT)
                    combo.model.add_item_changed_fn(
                        lambda model, _item, label=label: self._spawn_selection.__setitem__(
                            label, model.get_item_value_model().as_int
                        )
                    )
                    button = ui.Button(
                        "Add",
                        clicked_fn=lambda label=label, kinds=kinds: self._spawn_test_object(
                            kinds[self._spawn_selection.get(label, 0)]
                        ),
                        width=64,
                        height=ROW_HEIGHT,
                    )
                    _set_enabled(combo, editable)
                    _set_enabled(button, editable)
            objects = self._scenario.get_test_objects()
            active = {obj.path for obj in objects}
            for path in list(self._test_object_models):
                if path not in active:
                    self._test_object_models.pop(path)
            for obj in objects:
                self._build_test_object_card(obj, editable, mass_editable)

    def _build_test_object_card(self, obj: TestObjectState, editable: bool, mass_editable: bool) -> None:
        models = self._test_object_models.get(obj.path)
        if models is None:
            models = (_float_model(obj.mass), *(_float_model(value) for value in obj.applied_force))
            models[0].add_value_changed_fn(lambda model, path=obj.path: self._on_test_object_mass_changed(path, model))
            for model in models[1:]:
                model.add_value_changed_fn(lambda _model, path=obj.path: self._on_applied_force_changed(path))
            self._test_object_models[obj.path] = models
        with ui.ZStack(height=0):
            ui.Rectangle(style={"background_color": CARD, "border_radius": 4})
            with ui.HStack(height=0):
                ui.Spacer(width=8)
                with ui.VStack(spacing=4, height=0):
                    ui.Spacer(height=4)
                    with ui.HStack(spacing=6, height=ROW_HEIGHT):
                        ui.Label(obj.label, style={"color": BRIGHT})
                        remove_button = ui.Button(
                            "Remove", clicked_fn=lambda path=obj.path: self._remove_test_object(path), width=72
                        )
                        _set_enabled(remove_button, editable)
                    with ui.HStack(spacing=6, height=ROW_HEIGHT):
                        _label("Mass [kg]", width=LABEL_WIDTH - 8)
                        mass_field = ui.FloatField(model=models[0])
                        _set_enabled(mass_field, mass_editable)
                    with ui.HStack(spacing=4, height=ROW_HEIGHT):
                        _label("Force [N]", width=LABEL_WIDTH - 8)
                        for index, (label, model) in enumerate(zip(("x", "y", "push"), models[1:])):
                            if index:
                                ui.Spacer(width=4)
                            _label(label, width=0)
                            ui.FloatField(model=model)
                    ui.Spacer(height=4)
                ui.Spacer(width=8)

    def _spawn_test_object(self, kind: str) -> None:
        try:
            self._scenario.spawn_test_object(kind)
        except Exception as exc:
            carb.log_error(f"Failed to spawn test {kind}:\n{traceback.format_exc()}")
            self._set_status(f"Spawn {kind} failed: {exc}")
            return
        self._set_status(f"Spawned {kind}")
        self._rebuild_visible_ui()

    def _remove_test_object(self, path: str) -> None:
        try:
            self._scenario.remove_test_object(path)
        except Exception as exc:
            self._set_status(f"Remove failed: {exc}")
            return
        self._test_object_models.pop(path, None)
        self._set_status("Removed object")
        self._rebuild_visible_ui()

    def _on_test_object_mass_changed(self, path: str, model: ui.SimpleFloatModel) -> None:
        try:
            self._scenario.set_test_object_mass(path, model.as_float)
        except Exception as exc:
            self._set_status(f"Mass update failed: {exc}")

    def _on_applied_force_changed(self, path: str) -> None:
        models = self._test_object_models.get(path)
        if models is not None:
            self._scenario.set_applied_force(path, tuple(model.as_float for model in models[1:]))

    # ------------------------------------------------------------------ pad material

    def _build_pad_material_controls(self) -> None:
        editable = self._scenario.is_loaded and not self._scenario.is_running
        with ui.VStack(spacing=4, height=0):
            for label, model in (
                ("Stiffness [Pa/m]", self._pad_stiffness_model),
                ("Friction", self._pad_friction_model),
            ):
                with ui.HStack(spacing=6, height=ROW_HEIGHT):
                    _label(label)
                    _set_enabled(ui.FloatField(model=model), editable)

    def _sync_pad_material_models(self) -> None:
        material = self._scenario.get_pad_material()
        self._syncing_models = True
        try:
            self._pad_stiffness_model.set_value(material.stiffness if material else 0.0)
            self._pad_friction_model.set_value(material.friction if material else 0.0)
        finally:
            self._syncing_models = False

    def _on_pad_material_changed(self, _model: Any) -> None:
        if self._syncing_models or not self._scenario.is_loaded:
            return
        try:
            self._scenario.set_pad_material(
                PadMaterial(stiffness=self._pad_stiffness_model.as_float, friction=self._pad_friction_model.as_float)
            )
        except Exception as exc:
            self._set_status(f"Material update failed: {exc}")
        self._sync_pad_material_models()

    # ------------------------------------------------------------------ readouts

    def _build_readouts(self) -> None:
        models = self._readout_models
        with ui.VStack(spacing=2, height=0):
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _checkbox(self._preview_visible_model, "Preview window")
                ui.Spacer()
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _checkbox(self._surface_visible_model, "Contact surface")
                ui.Spacer(width=12)
                _checkbox(self._surface_on_top_model, "On top")
                ui.Spacer()
            ui.Spacer(height=4)
            for label, name in (
                ("Normal (field)", "field_normal"),
                ("Normal (solver)", "solver_normal"),
                ("Shear (solver)", "solver_shear"),
                ("Contact area", "contact_area"),
                ("Peak pressure", "peak_pressure"),
                ("Pressure center", "center_of_pressure"),
                ("Taxel peak", "taxel_peak"),
                ("Taxel force", "taxel_total"),
                ("Contact faces", "faces"),
                ("Physics rate", "physics_rate"),
                ("Grid", "grid"),
            ):
                with ui.HStack(spacing=6, height=ROW_HEIGHT - 2):
                    _label(label)
                    _value(models[name])

    def _set_readouts(self, frame: TactileFrame) -> None:
        models = self._readout_models
        models["field_normal"].set_value(f"{frame.normal_force:.4f} N")
        models["solver_normal"].set_value(f"{frame.solver_normal_force:.4f} N")
        shear = frame.shear_force
        models["solver_shear"].set_value(f"{_signed(shear[0], 3)}, {_signed(shear[1], 3)} N")
        models["contact_area"].set_value(f"{frame.contact_area * 1.0e6:.2f} mm²")
        pressure = frame.pressure
        models["peak_pressure"].set_value(f"{pressure.max() / 1000.0:.1f} kPa")
        center = frame.center_of_pressure
        models["center_of_pressure"].set_value(
            "-" if center is None else f"{_signed(center[0] * 1000.0, 2)}, {_signed(center[1] * 1000.0, 2)} mm"
        )
        models["faces"].set_value(str(frame.face_count))
        rate = self._scenario.physics_rate
        models["physics_rate"].set_value("-" if rate is None else f"{rate:.0f} Hz")
        grid = frame.grid
        models["grid"].set_value(f"{grid.cols} x {grid.rows} cells, {grid.cell_size * 1000.0:.3f} mm")
        if frame.filtered_counts is not None and frame.taxel_force is not None:
            delta = frame.filtered_counts - self._scenario.idle_counts
            row, col = np.unravel_index(int(np.argmax(delta)), delta.shape)
            models["taxel_peak"].set_value(f"{delta[row, col]:+d} diff counts at ({row}, {col})")
            models["taxel_total"].set_value(f"{frame.taxel_force.sum():.4f} N")

    def _clear_readouts(self) -> None:
        for model in self._readout_models.values():
            model.set_value("-")

    def _set_status(self, text: str) -> None:
        self._status_model.set_value(text)

    # ------------------------------------------------------------------ update loop and previews

    def _on_update(self, _event: Any) -> None:
        if not self._scenario.is_running or not self._scenario.is_playing:
            return
        frame = self._scenario.read_frame()
        if frame is None:
            self._set_status("Waiting for Newton")
            return
        self._frame = frame
        self._set_status("Running")
        self._set_readouts(frame)
        if self._surface_visible_model.as_bool and time.monotonic() - self._surface_drawn_at >= SURFACE_REDRAW_PERIOD:
            self._draw_contact_surface()
        if frame.grid.shape != self._preview_shape:
            self._preview_shape = frame.grid.shape
            self._build_preview_window()
        if not self._preview_frozen_model.as_bool:
            colormap = self._pressure_colormap_options[self._pressure_colormap_index]
            self._set_preview_image(
                "pressure",
                pressure_to_rgba(frame.pressure, self._preview_max_pressure_model.as_float * 1000.0, colormap),
            )
            if frame.filtered_counts is not None:
                delta = (frame.filtered_counts - self._scenario.idle_counts).astype(np.float64)
                self._taxel_delta = delta
                self._draw_taxels()
                self._taxel_history.add(omni.timeline.get_timeline_interface().get_current_time(), delta)
                self._taxel_plots.update(
                    self._taxel_history.series(),
                    0.0,
                    self._preview_max_counts_model.as_float,
                )

    def _draw_contact_surface(self) -> None:
        self._clear_contact_surface()
        surface = self._scenario.read_contact_surface()
        if surface is None or len(surface[1]) == 0:
            return
        vertices, pressure = surface
        starts = vertices.reshape(-1, 3)  # Triangle edges a-b, b-c, c-a.
        ends = np.roll(vertices, -1, axis=1).reshape(-1, 3)
        rgba = pressure_to_rgba(
            pressure[None],
            self._preview_max_pressure_model.as_float * 1000.0,
            self._pressure_colormap_options[self._pressure_colormap_index],
        )[0]
        colors = np.repeat(rgba / 255.0, 3, axis=0)
        if self._surface_on_top_model.as_bool:
            self._draw_surface_overlay(starts, colors)
        else:
            self._debug_draw.draw_lines(
                starts.tolist(), ends.tolist(), colors.tolist(), [SURFACE_LINE_WIDTH] * len(starts)
            )
        self._surface_drawn = True
        self._surface_drawn_at = time.monotonic()

    def _draw_surface_overlay(self, points: np.ndarray, colors: np.ndarray) -> None:
        """Draw the triangles in a viewport scene view, which is composited over the rendered image."""
        if self._surface_scene_view is None:
            window = get_active_viewport_window()
            if window is None:
                return
            with window.get_frame(f"{self._ext_id}.contact_surface"):
                self._surface_scene_view = sc.SceneView()
            window.viewport_api.add_scene_view(self._surface_scene_view)
            self._surface_viewport_window = window
        with self._surface_scene_view.scene:
            sc.PolygonMesh(
                points.tolist(),
                colors.tolist(),
                [3] * (len(points) // 3),
                list(range(len(points))),
                wireframe=True,
                thicknesses=[SURFACE_LINE_WIDTH] * len(points),
            )

    def _clear_contact_surface(self) -> None:
        if self._surface_drawn:
            self._debug_draw.clear_lines()
            if self._surface_scene_view is not None:
                self._surface_scene_view.scene.clear()
            self._surface_drawn = False

    def _set_preview_image(self, name: str, rgba: np.ndarray) -> None:
        height, width = rgba.shape[:2]
        data = rgba.tobytes()
        self._image_providers[name].set_bytes_data(bytearray(data), [width, height])
        self._preview_image_data[name] = (data, (width, height))

    def _set_placeholder_images(self) -> None:
        self._set_preview_image("pressure", placeholder_rgba(*self._preview_shape))
        self._taxel_delta = None
        self._draw_taxels()
        self._taxel_history.clear()
        self._taxel_plots.update(None, 0.0, self._preview_max_counts_model.as_float)

    def _draw_taxels(self) -> None:
        """Draw the latest taxel diff counts, or the idle sensor before the first reading."""
        delta = self._taxel_delta if self._taxel_delta is not None else np.zeros(self._profile.taxels.shape)
        image = self._top_view.draw(
            delta,
            0.0,
            self._preview_max_counts_model.as_float,
            self._pressure_colormap_options[self._pressure_colormap_index],
            background=self._taxel_background_model.as_bool,
        )
        self._set_preview_image("taxels", image)

    def _pad_grid_shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the pressure map of the loaded sensor (or of the sensor asset)."""
        try:
            return self._scenario.pad_grid().shape
        except Exception:
            carb.log_warn(f"Failed to read the sensor pad:\n{traceback.format_exc()}")
            return (1, 1)

    def _toggle_preview_freeze(self) -> None:
        self._preview_frozen_model.set_value(not self._preview_frozen_model.as_bool)
        self._build_preview_window()

    def _build_pressure_preview_controls(self) -> None:
        with ui.VStack(spacing=4, height=0):
            with ui.HStack(spacing=6, height=22):
                ui.Label("Map", height=20, width=40)
                combo = ui.ComboBox(
                    self._pressure_colormap_index, *self._pressure_colormap_options, height=20, width=80
                )
                combo.model.add_item_changed_fn(self._on_pressure_colormap_changed)
            with ui.HStack(spacing=6, height=22):
                ui.Label("Max kPa", height=20, width=40)
                ui.FloatField(model=self._preview_max_pressure_model, height=20, width=80)
            self._build_export_button("pressure")

    def _build_taxel_preview_controls(self) -> None:
        with ui.VStack(spacing=4, height=0):
            with ui.HStack(spacing=6, height=22):
                ui.Label("Max diff", height=20, width=80)
                ui.FloatField(model=self._preview_max_counts_model, height=20, width=80)
            with ui.HStack(spacing=6, height=22):
                ui.CheckBox(model=self._taxel_background_model, height=20, width=20)
                ui.Label("Sensor image", height=20)
            self._build_export_button("taxels")

    def _on_pressure_colormap_changed(self, model: Any, _item: Any) -> None:
        index = model.get_item_value_model().as_int
        if 0 <= index < len(self._pressure_colormap_options):
            self._pressure_colormap_index = index

    def _build_export_button(self, image_name: str) -> None:
        ui.Button(
            "Export PNG",
            clicked_fn=lambda name=image_name: self._export_preview_image(name),
            height=20,
            width=90,
        )

    def _export_preview_image(self, image_name: str) -> None:
        image = self._preview_image_data.get(image_name)
        if image is None:
            self._set_status("Nothing to export")
            return
        rgba, (width, height) = image
        path = self._settings.captures_dir / f"{_timestamp()}_{image_name}.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rgba_png_bytes(rgba, width, height))
        except Exception as exc:
            carb.log_error(f"Failed to export {image_name} preview:\n{traceback.format_exc()}")
            self._set_status(f"Export failed: {exc}")
            return
        self._set_status(f"Exported {path}")

    def _export_frame_data(self) -> None:
        frame = self._frame
        if frame is None:
            self._set_status("Nothing to export")
            return
        path = self._settings.captures_dir / f"{_timestamp()}_tactile.npz"
        grid = frame.grid
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "pressure": frame.pressure,
                "traction": frame.traction,
                "solver_force": frame.solver_force,
                "cell_size": grid.cell_size,
                "x_min": grid.x_min,
                "y_max": grid.y_max,
                "top_z": grid.top_z,
            }
            if frame.counts is not None:
                data |= {
                    "taxel_force": frame.taxel_force,
                    "taxel_capacitance": frame.capacitance,
                    "taxel_counts": frame.counts,
                    "taxel_filtered_counts": frame.filtered_counts,
                }
            np.savez_compressed(path, **data)
        except Exception as exc:
            carb.log_error(f"Failed to export tactile frame:\n{traceback.format_exc()}")
            self._set_status(f"Export failed: {exc}")
            return
        self._set_status(f"Exported {path}")


def _signed(value: float, digits: int) -> str:
    """Signed fixed-point text; a value that rounds to zero reads +0, not -0."""
    return f"{round(float(value), digits) + 0.0:+.{digits}f}"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


# ---------------------------------------------------------------------- settings


def _read_extension_settings(profile: SensorProfile) -> ExtensionSettings:
    settings = _Settings(carb.settings.get_settings(), profile.settings_path)
    object_defaults = TestObjectConfig()
    captures_dir = settings.string("capturesDir", f"${{data}}/{profile.ext_id}/captures")
    return ExtensionSettings(
        enable_test_object_controls=settings.boolean("enableTestObjectControls", True),
        show_tactile_preview=settings.boolean("showTactilePreview", True),
        show_contact_surface=settings.boolean("showContactSurface", False),
        contact_surface_on_top=settings.boolean("contactSurfaceOnTop", True),
        preview_height=int(settings.number("previewHeight", 240, minimum=16)),
        preview_max_pressure=settings.number("previewMaxPressure", 1.0e4, minimum=1.0),
        preview_max_counts=settings.number("previewMaxCounts", 100.0, minimum=1.0),
        show_taxel_background=settings.boolean("showTaxelBackground", True),
        tactile_cell_size=settings.number("tactileCellSize", 1.0e-4, minimum=1.0e-6),
        test_object_size=settings.number("testObjectSize", 0.005, minimum=1.0e-4),
        test_object=TestObjectConfig(
            mass=settings.number("defaultTestObjectMass", object_defaults.mass, minimum=1.0e-6),
            hydroelastic_stiffness=settings.number(
                "testObjectStiffness", object_defaults.hydroelastic_stiffness, minimum=1.0
            ),
            friction=settings.number("testObjectFriction", object_defaults.friction, minimum=0.0),
        ),
        captures_dir=Path(carb.tokens.get_tokens_interface().resolve(captures_dir)),
    )


@dataclass(frozen=True)
class _Settings:
    """Typed reads of the settings under one extension's settings path, with defaults."""

    settings: carb.settings.ISettings
    root: str

    def boolean(self, name: str, default: bool) -> bool:
        value = self.settings.get(f"{self.root}/{name}")
        return default if value is None else bool(value)

    def string(self, name: str, default: str) -> str:
        value = self.settings.get(f"{self.root}/{name}")
        return default if not value else str(value)

    def number(self, name: str, default: float, *, minimum: float) -> float:
        value = self.settings.get(f"{self.root}/{name}")
        try:
            result = float(default if value is None else value)
        except (TypeError, ValueError):
            result = float(default)
        return max(minimum, result)


# ---------------------------------------------------------------------- widgets


def _string_model(value: str) -> ui.SimpleStringModel:
    model = ui.SimpleStringModel()
    model.set_value(value)
    return model


def _float_model(value: float) -> ui.SimpleFloatModel:
    model = ui.SimpleFloatModel()
    model.set_value(value)
    return model


def _collapsable_group(title: str) -> ui.CollapsableFrame:
    return ui.CollapsableFrame(title=title, height=0, collapsed=False)


def _set_enabled(widget: ui.Widget, enabled: bool) -> None:
    try:
        widget.enabled = enabled
    except Exception:
        pass


def _preview_image(
    label: str, provider: ui.ByteImageProvider, width: int, height: int, footer_fn: Callable[[], None]
) -> None:
    with ui.VStack(spacing=4, width=max(width, 130), height=0):
        ui.Label(label, height=20)
        ui.ImageWithProvider(provider, width=width, height=height, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        footer_fn()


def _label(text: str, *, width: ui.Length = LABEL_WIDTH) -> ui.Label:
    return ui.Label(text, width=width, style={"color": DIM})


def _value(model: ui.AbstractValueModel, *, color: int = BRIGHT) -> ui.StringField:
    return ui.StringField(model=model, read_only=True, style={**VALUE_STYLE, "color": color})


def _checkbox(model: ui.SimpleBoolModel, text: str) -> None:
    ui.CheckBox(model=model, width=18)
    ui.Label(text, width=0)
