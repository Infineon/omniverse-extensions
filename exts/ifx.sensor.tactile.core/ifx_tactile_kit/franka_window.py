# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""The Franka demo's window: scene controls, the grip settings, and what both finger sensors feel."""

from __future__ import annotations

import asyncio
import time
import traceback
from typing import Any

import carb
import carb.settings
import numpy as np
import omni.kit.actions.core
import omni.kit.app
import omni.timeline
from omni import ui
from omni.kit.menu.utils import MenuItemDescription, add_menu_items, remove_menu_items

from .franka import OBJECTS, DemoObject, DemoSettings, DemoState, FrankaTactileDemo
from .images import pressure_to_rgba
from .profile import SensorProfile
from .taxel_view import SensorTopView, TaxelHistory

LABEL_WIDTH = 104
ROW_HEIGHT = 22
BUTTON_HEIGHT = 28
DIM = 0xFF8C8C8C
BRIGHT = 0xFFE2E2E2
VALUE_STYLE = {"background_color": 0x0, "color": BRIGHT, "padding": 2}
DISABLED_STYLE = {
    "Button:disabled": {"background_color": 0xFF262626},
    "Button.Label:disabled": {"color": 0xFF5C5C5C},
    "ComboBox:disabled": {"color": 0xFF6E6E6E},
}
IMAGE_HEIGHT = 190
PLOT_WIDTH = 400
PLOT_HEIGHT = 120
PLOT_POINTS = 200
PLOT_BACKGROUND = 0xFF1E1E1E
LEFT_COLOR, RIGHT_COLOR, SET_POINT_COLOR = 0xFFE09A3C, 0xFF3C8CF0, 0xFF8C8C8C  # ABGR: blue, orange, grey
VIEWS = ("Taxels", "Pressure")
SHEAR_SMOOTHING = 0.1
"""[s] time constant of the shown shear: frame to frame it fluctuates around the force actually carried."""


class FrankaDemoWindow:
    """The demo's window and its menu entry (IFX > Franka Demo (<sensor>)), for one sensor extension."""

    def __init__(
        self,
        profile: SensorProfile,
        ext_id: str,
        *,
        cell_size: float,
        max_counts: float,
        objects: tuple[DemoObject, ...] = OBJECTS,
    ) -> None:
        """Build the window and register the menu entry; ``objects`` are those the sensor's pads can grasp."""
        self._profile = profile
        self._ext_id = ext_id
        self._title = f"Franka Demo ({profile.title})"
        self._demo = FrankaTactileDemo(profile, cell_size=cell_size, objects=objects)
        self._top_view = SensorTopView(profile)
        self._busy = False
        self._task: asyncio.Task | None = None
        self._object_model = ui.SimpleIntModel(0)
        self._grip_model = ui.SimpleFloatModel(self._demo.settings.grip_force)
        self._repeat_model = ui.SimpleBoolModel(self._demo.settings.repeat)
        self._view_model = ui.SimpleIntModel(0)
        self._max_counts_model = ui.SimpleFloatModel(max_counts)
        self._max_pressure_model = ui.SimpleFloatModel(100.0)
        for model in (self._max_counts_model, self._max_pressure_model):
            model.add_value_changed_fn(lambda _model: self._draw_images())
        self._pad_shape = _pad_grid_shape(profile, cell_size)
        for model in (self._grip_model, self._repeat_model):
            model.add_value_changed_fn(lambda _model: self._apply_settings())
        self._status_model = ui.SimpleStringModel("Not loaded")
        self._readouts = {
            (name, side): ui.SimpleStringModel("-")
            for name in ("grip", "shear", "area", "peak")
            for side in ("left", "right")
        }
        self._providers = {side: ui.ByteImageProvider() for side in ("left", "right")}
        self._history = TaxelHistory(seconds=10.0, points=PLOT_POINTS)
        self._plots: list[ui.Plot] = []
        self._plot_max = 0.0
        self._max_label: ui.Label | None = None
        self._shear = np.zeros(2)
        self._last_time = 0.0
        self._wall_start = 0.0
        self._shown_state = DemoState.EMPTY
        self._needs_rebuild = False

        self._window = ui.Window(
            self._title, width=460, height=820, visible=False, dockPreference=ui.DockPreference.RIGHT
        )
        self._window.set_visibility_changed_fn(self._on_visibility_changed)
        action_registry = omni.kit.actions.core.get_action_registry()
        action_registry.register_action(
            ext_id, f"CreateUIExtension:{self._title}", self._toggle, description=f"Open {self._title}"
        )
        self._menu_items = [
            MenuItemDescription(name=self._title, onclick_action=(ext_id, f"CreateUIExtension:{self._title}"))
        ]
        add_menu_items(self._menu_items, "IFX")
        self._clear_images()
        self._update_sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self._on_update, name=self._title)
        )
        self._timeline_sub = (
            omni.timeline.get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.STOP),
                self._on_timeline_stop,
                order=-1000,
                name=f"{self._title} stop",
            )
        )

    @classmethod
    def from_settings(
        cls, profile: SensorProfile, ext_id: str, objects: tuple[DemoObject, ...] = OBJECTS
    ) -> FrankaDemoWindow:
        """The window with the sensor extension's settings: ``tactileCellSize`` and ``frankaMaxCounts``."""
        settings = carb.settings.get_settings()
        root = profile.settings_path
        return cls(
            profile,
            ext_id,
            cell_size=float(settings.get(f"{root}/tactileCellSize") or 1.0e-4),
            max_counts=float(settings.get(f"{root}/frankaMaxCounts") or 1000.0),
            objects=objects,
        )

    def shutdown(self) -> None:
        """Stop the demo, remove the menu entry and close the window."""
        self._update_sub = None
        self._timeline_sub = None
        if self._task is not None:
            self._task.cancel()
        self._demo.stop()
        remove_menu_items(self._menu_items, "IFX")
        omni.kit.actions.core.get_action_registry().deregister_action(self._ext_id, f"CreateUIExtension:{self._title}")
        self._window.destroy()

    # ------------------------------------------------------------------ layout

    def _on_visibility_changed(self, visible: bool) -> None:
        if visible:
            self._rebuild()

    def _toggle(self) -> None:
        self._window.visible = not self._window.visible
        if self._window.visible:
            # A tab next to the sensor's window, which docks as the leftmost column.
            sensor_window = ui.Workspace.get_window(self._profile.title)
            if sensor_window is not None and not self._window.docked:
                self._window.dock_in(sensor_window, ui.DockPosition.SAME)
            self._window.focus()

    def _rebuild(self) -> None:
        """Rebuild the window's widgets at the next update (not inside a widget's callback)."""
        self._needs_rebuild = True

    def _build(self) -> None:
        with self._window.frame:
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            ):
                with ui.VStack(spacing=8, height=0, style=DISABLED_STYLE):
                    with ui.CollapsableFrame("Scene", height=0):
                        self._build_scene()
                    with ui.CollapsableFrame("Grip", height=0):
                        self._build_settings()
                    with ui.CollapsableFrame("Finger Sensors", height=0):
                        self._build_sensors()
                    with ui.CollapsableFrame("Grip Force", height=0):
                        self._build_plot()

    def _build_scene(self) -> None:
        loaded, running = self._demo.is_loaded, self._demo.is_running
        with ui.VStack(spacing=6, height=0):
            with ui.HStack(spacing=6, height=BUTTON_HEIGHT):
                load = ui.Button("Loading" if self._busy else ("Reload" if loaded else "Load"), clicked_fn=self._load)
                start = ui.Button("Start", clicked_fn=self._start)
                stop = ui.Button("Stop", clicked_fn=self._demo.stop)
            load.enabled = not self._busy and not running
            start.enabled = loaded and not self._busy and not running
            stop.enabled = running
            ui.StringField(model=self._status_model, read_only=True, style={**VALUE_STYLE, "color": DIM})

    def _build_settings(self) -> None:
        stopped = not self._demo.is_running and not self._busy
        with ui.VStack(spacing=4, height=0):
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _label("Object")
                combo = ui.ComboBox(self._object_model.as_int, *[spec.label for spec in self._demo.objects])
                combo.model.get_item_value_model().add_value_changed_fn(self._on_object_changed)
                combo.enabled = stopped
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _label("Grip force")
                ui.FloatDrag(model=self._grip_model, min=0.3, max=8.0, step=0.05, format="%.2f N")
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _label("Repeat")
                ui.CheckBox(model=self._repeat_model, width=18)
                ui.Spacer()

    def _build_sensors(self) -> None:
        height, width = self._top_view.shape
        image_width = round(IMAGE_HEIGHT * width / height)
        with ui.VStack(spacing=6, height=0):
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _label("View")
                view = ui.ComboBox(self._view_model.as_int, *VIEWS)
                view.model.get_item_value_model().add_value_changed_fn(self._on_view_changed)
            with ui.HStack(spacing=12, height=0):
                for side, title in (("left", "Left finger"), ("right", "Right finger")):
                    with ui.VStack(spacing=2, width=image_width, height=0):
                        ui.Label(title, height=18)
                        ui.ImageWithProvider(
                            self._providers[side],
                            width=image_width,
                            height=IMAGE_HEIGHT,
                            fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT,
                            tooltip="Pad seen from the object, fingertip down",
                        )
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                if self._view_model.as_int == 0:
                    _label("Max diff counts")
                    ui.FloatDrag(model=self._max_counts_model, min=10.0, max=20000.0, format="%.0f")
                else:
                    _label("Max pressure")
                    ui.FloatDrag(model=self._max_pressure_model, min=1.0, max=2000.0, format="%.0f kPa")
            ui.Spacer(height=2)
            with ui.HStack(spacing=6, height=ROW_HEIGHT):
                _label("")
                ui.Label("Left", style={"color": DIM})
                ui.Label("Right", style={"color": DIM})
            for name, title in (
                ("grip", "Grip force"),
                ("shear", "Shear"),
                ("area", "Contact area"),
                ("peak", "Taxel peak"),
            ):
                with ui.HStack(spacing=6, height=ROW_HEIGHT):
                    _label(title)
                    for side in ("left", "right"):
                        ui.StringField(model=self._readouts[(name, side)], read_only=True, style=VALUE_STYLE)

    def _build_plot(self) -> None:
        self._plots = []
        with ui.VStack(spacing=4, height=0):
            with ui.HStack(spacing=4, height=PLOT_HEIGHT):
                with ui.VStack(width=36):
                    self._max_label = ui.Label("", height=0, alignment=ui.Alignment.RIGHT_TOP)
                    ui.Spacer()
                    ui.Label("0 N", height=0, alignment=ui.Alignment.RIGHT_BOTTOM)
                with ui.ZStack(width=PLOT_WIDTH, height=PLOT_HEIGHT):
                    ui.Rectangle(style={"background_color": PLOT_BACKGROUND})
                    for color in (SET_POINT_COLOR, LEFT_COLOR, RIGHT_COLOR):
                        self._plots.append(
                            ui.Plot(
                                ui.Type.LINE,
                                0.0,
                                1.0,
                                *([0.0] * PLOT_POINTS),
                                width=PLOT_WIDTH,
                                height=PLOT_HEIGHT,
                                style={"color": color, "background_color": 0x0},
                            )
                        )
            with ui.HStack(height=16):
                ui.Spacer(width=40)
                ui.Label("-10 s", width=0, style={"color": DIM})
                ui.Spacer()
                ui.Label("now", width=0, style={"color": DIM})
            with ui.HStack(spacing=14, height=16):
                ui.Spacer(width=40)
                for color, text in ((LEFT_COLOR, "Left"), (RIGHT_COLOR, "Right"), (SET_POINT_COLOR, "Set point")):
                    with ui.HStack(spacing=4, width=0):
                        ui.Rectangle(width=14, height=3, style={"background_color": color})
                        ui.Label(text, width=0, style={"color": DIM})
        self._draw_plot()

    # ------------------------------------------------------------------ actions

    def _load(self) -> None:
        self._busy = True
        self._status_model.set_value("Loading")
        self._rebuild()
        self._task = asyncio.ensure_future(self._run(self._demo.load_async(), "Load"))

    def _start(self) -> None:
        self._apply_settings()
        self._busy = True
        self._history.clear()
        self._shear[:] = 0.0
        self._last_time = 0.0
        self._wall_start = time.monotonic()
        self._status_model.set_value("Starting")
        self._rebuild()
        self._task = asyncio.ensure_future(self._run(self._demo.start_async(), "Start"))

    async def _run(self, coroutine: Any, what: str) -> None:
        try:
            await coroutine
        except Exception as exc:
            carb.log_error(f"{self._title}: {what} failed:\n{traceback.format_exc()}")
            self._status_model.set_value(f"{what} failed: {exc}")
        finally:
            self._busy = False
        if self._demo.state is DemoState.LOADED:
            self._status_model.set_value("Loaded")
        self._rebuild()

    def _apply_settings(self) -> None:
        self._demo.set_settings(
            DemoSettings(
                object_index=self._object_model.as_int,
                grip_force=max(0.3, self._grip_model.as_float),
                repeat=self._repeat_model.as_bool,
            )
        )

    def _on_object_changed(self, model: ui.AbstractValueModel) -> None:
        self._object_model.set_value(model.as_int)
        self._apply_settings()

    def _on_view_changed(self, model: ui.AbstractValueModel) -> None:
        self._view_model.set_value(model.as_int)
        self._draw_images()
        self._rebuild()

    def _on_timeline_stop(self, _event: Any) -> None:
        if self._demo.is_running:
            self._demo.stop()
        self._clear_images()
        for model in self._readouts.values():
            model.set_value("-")
        if self._demo.is_loaded and not self._busy:
            self._status_model.set_value("Stopped")
        self._rebuild()

    # ------------------------------------------------------------------ update loop

    def _on_update(self, _event: Any) -> None:
        if self._needs_rebuild and self._window.visible:
            self._needs_rebuild = False
            self._build()
        demo = self._demo
        if not demo.is_running:
            return
        frames = demo.frames()
        self._status_model.set_value(self._status())
        if frames is None:
            return
        now = demo.sim_time
        dt = max(0.0, now - self._last_time)
        self._last_time = now
        weight = 1.0 - np.exp(-dt / SHEAR_SMOOTHING)
        shear = np.array([float(np.linalg.norm(frame.shear_force)) for frame in frames])
        self._shear += weight * (shear - self._shear)
        idle = self._profile.idle_counts
        for side, frame, shear_value in zip(("left", "right"), frames, self._shear, strict=True):
            self._readouts[("grip", side)].set_value(f"{frame.normal_force:.2f} N")
            self._readouts[("shear", side)].set_value(f"{shear_value:.2f} N")
            self._readouts[("area", side)].set_value(f"{frame.contact_area * 1.0e6:.1f} mm²")
            delta = frame.filtered_counts - idle if frame.filtered_counts is not None else None
            self._readouts[("peak", side)].set_value("-" if delta is None else f"{int(delta.max()):+d} counts")
        self._draw_images()
        self._history.add(now, np.array([demo.settings.grip_force, frames[0].normal_force, frames[1].normal_force]))
        self._draw_plot()
        if demo.state is not self._shown_state:
            self._shown_state = demo.state
            self._rebuild()

    def _status(self) -> str:
        demo = self._demo
        if demo.state is DemoState.FAILED:
            return f"Failed: {demo.message}"
        if demo.state is DemoState.DONE:
            return "Done"
        phase = demo.phase.name.replace("_", " ").capitalize() if demo.phase is not None else "Starting"
        wall = max(1.0e-6, time.monotonic() - self._wall_start)
        rate = demo.sim_time / wall
        return f"{phase}  |  cycle {demo.cycles + 1}  |  t = {demo.sim_time:.1f} s  |  {rate:.2f}x real time"

    def _draw_images(self) -> None:
        """Both sensors in the selected view: the latest frames, or the idle sensor."""
        frames = self._demo.frames() if self._demo.is_running else None
        for index, side in enumerate(("left", "right")):
            self._providers_set(side, self._image(frames[index] if frames is not None else None))

    def _image(self, frame: Any) -> np.ndarray:
        if self._view_model.as_int == 0:
            delta = (
                np.zeros(self._profile.taxels.shape)
                if frame is None
                else (frame.filtered_counts - self._profile.idle_counts).astype(np.float64)
            )
            image = self._top_view.draw(delta, 0.0, max(1.0, self._max_counts_model.as_float), "Spectral")
        else:
            pressure = np.zeros(self._pad_shape) if frame is None else frame.pressure
            image = pressure_to_rgba(pressure, max(1.0, self._max_pressure_model.as_float) * 1000.0, "Spectral")
        # The maps are seen from outside the pad with the fingertip at the top: turn them so the fingertips point down.
        return np.ascontiguousarray(image[::-1, ::-1])

    def _providers_set(self, side: str, rgba: np.ndarray) -> None:
        height, width = rgba.shape[:2]
        self._providers[side].set_bytes_data(bytearray(rgba.tobytes()), [width, height])

    def _clear_images(self) -> None:
        for side in ("left", "right"):
            self._providers_set(side, self._image(None))

    def _draw_plot(self) -> None:
        series = self._history.series()
        top = max(1.0, 1.25 * self._demo.settings.grip_force)
        if self._max_label is not None:
            self._max_label.text = f"{top:.1f} N"
        for index, plot in enumerate(self._plots):
            plot.scale_min, plot.scale_max = 0.0, top
            data = np.zeros(PLOT_POINTS) if series is None else np.clip(series[:, index], 0.0, top)
            plot.set_data(*data.tolist())


def _pad_grid_shape(profile: SensorProfile, cell_size: float) -> tuple[int, int]:
    """``(rows, cols)`` of a pad's pressure map."""
    from pxr import Usd, UsdGeom  # noqa: PLC0415

    from ifx_tactile_core import TactileGrid  # noqa: PLC0415

    from .usd import pad_path  # noqa: PLC0415

    asset = Usd.Stage.Open(str(profile.asset_path))
    pad = asset.GetPrimAtPath(pad_path(str(asset.GetDefaultPrim().GetPath())))
    return TactileGrid.from_pad_points(np.asarray(UsdGeom.Mesh(pad).GetPointsAttr().Get()), cell_size).shape


def _label(text: str) -> ui.Label:
    return ui.Label(text, width=LABEL_WIDTH, style={"color": DIM})
