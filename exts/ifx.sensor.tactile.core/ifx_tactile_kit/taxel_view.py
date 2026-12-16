# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Taxel counts drawn on a top view of the sensor, and their recent history as running plots."""

from __future__ import annotations

import colorsys
import json
from collections import deque
from collections.abc import Iterable

import numpy as np
from omni import ui
from PIL import Image

from ifx_tactile_core import TaxelLayout

from .images import pressure_to_rgba
from .profile import SensorProfile

TOP_VIEW = "sensor_top"
"""Orthographic render of the sensor's sensing face: ``sensor_top.png`` and its scale in ``sensor_top.json``."""
IDLE_ALPHA = 0.15
ACTIVE_ALPHA = 0.85
OUTLINE_RGB = (30, 30, 30)

HISTORY_SECONDS = 10.0
PLOT_POINTS = 200
PLOT_WIDTH = 420
PLOT_HEIGHT = 180
AXIS_WIDTH = 48
PLOT_BACKGROUND = 0xFF1E1E1E
SWATCH_SIZE = 16
SWATCH_OFF = 0xFF3A3A3A


class SensorTopView:
    """The rendered top view of the sensor, with its taxels drawn on it."""

    def __init__(self, profile: SensorProfile) -> None:
        data_dir = profile.data_dir
        crop = profile.top_view_crop_mm
        layout = profile.taxels
        metadata = json.loads((data_dir / f"{TOP_VIEW}.json").read_text(encoding="utf-8"))
        with Image.open(data_dir / metadata["image"]) as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        scale = float(metadata["pixels_per_mm"])
        width, height = metadata["size_px"]
        center_x, center_y = metadata["center_mm"]

        def pixel(x_mm: float, y_mm: float) -> tuple[float, float]:
            return 0.5 * width + (x_mm - center_x) * scale, 0.5 * height - (y_mm - center_y) * scale

        left, top = pixel(crop[0], crop[3])
        right, bottom = pixel(crop[1], crop[2])
        x0, y0 = round(left), round(top)
        self._base = np.ascontiguousarray(rgba[y0 : round(bottom), x0 : round(right)])
        self.layout = layout
        lower, upper = layout.cell_bounds()
        self._cells = []
        for low, high in zip(lower * 1.0e3, upper * 1.0e3, strict=True):
            cell_left, cell_top = pixel(low[0], high[1])
            cell_right, cell_bottom = pixel(high[0], low[1])
            self._cells.append(
                (round(cell_top) - y0, round(cell_bottom) - y0, round(cell_left) - x0, round(cell_right) - x0)
            )

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the drawn image [px]."""
        return self._base.shape[0], self._base.shape[1]

    def draw(
        self, values: np.ndarray, min_value: float, max_value: float, colormap: str, *, background: bool = True
    ) -> np.ndarray:
        """Color every taxel by its value on a scale from ``min_value`` to ``max_value``; uint8 RGBA.

        With ``background`` the taxels are drawn over the sensor, otherwise on a transparent image.
        """
        image = self._base.astype(np.float32) if background else np.zeros((*self.shape, 4), dtype=np.float32)
        span = max(max_value - min_value, 1.0e-9)
        normalized = np.clip((np.asarray(values, dtype=np.float64).reshape(-1) - min_value) / span, 0.0, 1.0)
        colors = pressure_to_rgba(normalized, 1.0, colormap)[..., :3].astype(np.float32)
        for (top, bottom, left, right), level, color in zip(self._cells, normalized, colors, strict=True):
            # Over the sensor, idle taxels let it show through; on their own, taxels are opaque.
            alpha = IDLE_ALPHA + (ACTIVE_ALPHA - IDLE_ALPHA) * np.sqrt(level) if background else 1.0
            cell = image[top:bottom, left:right]
            cell[..., :3] = cell[..., :3] * (1.0 - alpha) + color * alpha
            cell[..., 3] = np.maximum(cell[..., 3], 255.0 * alpha)
            for edge in (cell[0], cell[-1], cell[:, 0], cell[:, -1]):
                edge[..., :3] = OUTLINE_RGB
                edge[..., 3] = 255.0
        return np.ascontiguousarray(image.astype(np.uint8))


class TaxelHistory:
    """Taxel values of the last ``seconds`` of simulation time, resampled for plotting."""

    def __init__(self, seconds: float = HISTORY_SECONDS, points: int = PLOT_POINTS) -> None:
        self.seconds = seconds
        self.points = points
        self._samples: deque[tuple[float, np.ndarray]] = deque()

    def clear(self) -> None:
        """Forget all samples."""
        self._samples.clear()

    def add(self, time: float, values: np.ndarray) -> None:
        """Record the values at a simulation time [s]; an earlier time than the last one starts a new history."""
        if self._samples and time < self._samples[-1][0]:
            self._samples.clear()
        if self._samples and time == self._samples[-1][0]:
            return
        self._samples.append((time, np.asarray(values, dtype=np.float64).reshape(-1)))
        while self._samples and self._samples[0][0] < time - self.seconds - 1.0:
            self._samples.popleft()

    def series(self) -> np.ndarray | None:
        """Values on a uniform time grid over the last ``seconds``, shape ``(points, taxels)``.

        Before the first sample, the first values.
        """
        if not self._samples:
            return None
        times = np.array([time for time, _ in self._samples])
        values = np.stack([value for _, value in self._samples])
        grid = np.linspace(times[-1] - self.seconds, times[-1], self.points)
        return np.stack([np.interp(grid, times, values[:, i]) for i in range(values.shape[1])], axis=1)


class TaxelPlots:
    """Running plot of the taxels in one chart, with a selection of the taxels shown, laid out like the taxels."""

    def __init__(self, layout: TaxelLayout) -> None:
        self.layout = layout
        self._count = layout.rows * layout.cols
        self.shown = [True] * self._count
        self._colors = [_line_color(index) for index in range(self._count)]
        self._plots: list[ui.Plot] = []
        self._swatches: list[ui.Rectangle] = []
        self._max_label: ui.Label | None = None
        self._min_label: ui.Label | None = None

    def build(self, min_value: float, max_value: float) -> None:
        """Create the widgets in the current UI container."""
        self._plots = []
        self._swatches = []
        with ui.VStack(spacing=4, height=0):
            ui.Label("Diff counts", height=16)
            with ui.HStack(spacing=4, height=PLOT_HEIGHT):
                with ui.VStack(width=AXIS_WIDTH):
                    self._max_label = ui.Label("", height=0, alignment=ui.Alignment.RIGHT_TOP)
                    ui.Spacer()
                    self._min_label = ui.Label("", height=0, alignment=ui.Alignment.RIGHT_BOTTOM)
                with ui.ZStack(width=PLOT_WIDTH, height=PLOT_HEIGHT):
                    ui.Rectangle(style={"background_color": PLOT_BACKGROUND})
                    for index, color in enumerate(self._colors):
                        plot = ui.Plot(
                            ui.Type.LINE,
                            min_value,
                            max_value,
                            *([min_value] * PLOT_POINTS),
                            width=PLOT_WIDTH,
                            height=PLOT_HEIGHT,
                            style={"color": color, "background_color": 0x0},
                        )
                        plot.visible = self.shown[index]
                        self._plots.append(plot)
            with ui.HStack(height=16):
                ui.Spacer(width=AXIS_WIDTH + 4)
                with ui.HStack(width=PLOT_WIDTH):
                    ui.Label(f"-{HISTORY_SECONDS:g} s", width=0)
                    ui.Spacer()
                    ui.Label("simulation time", width=0)
                    ui.Spacer()
                    ui.Label("now", width=0)
            with ui.HStack(spacing=12, height=0):
                ui.Spacer(width=AXIS_WIDTH + 4)
                with ui.VStack(spacing=2, width=0, height=0):
                    for row in range(self.layout.rows):
                        with ui.HStack(spacing=2, height=SWATCH_SIZE):
                            for col in range(self.layout.cols):
                                index = row * self.layout.cols + col
                                swatch = ui.Rectangle(
                                    width=SWATCH_SIZE,
                                    height=SWATCH_SIZE,
                                    tooltip=f"Taxel ({row}, {col})",
                                    mouse_pressed_fn=lambda *_args, index=index: self._set_shown(
                                        [index], not self.shown[index]
                                    ),
                                )
                                self._swatches.append(swatch)
                with ui.VStack(spacing=4, width=0, height=0):
                    ui.Label("Shown taxels", height=18)
                    with ui.HStack(spacing=4, height=20):
                        ui.Button("All", width=48, clicked_fn=lambda: self._set_shown(range(self._count), True))
                        ui.Button("None", width=48, clicked_fn=lambda: self._set_shown(range(self._count), False))
        for index in range(self._count):
            self._style_swatch(index)
        self._set_axis(min_value, max_value)

    def update(self, series: np.ndarray | None, min_value: float, max_value: float) -> None:
        """Show the history of the selected taxels, ``(points, taxels)``, on a scale from min to max value."""
        self._set_axis(min_value, max_value)
        for index, plot in enumerate(self._plots):
            plot.scale_min = min_value
            plot.scale_max = max_value
            if not self.shown[index]:
                continue
            data = np.full(PLOT_POINTS, min_value) if series is None else series[:, index]
            plot.set_data(*np.clip(data, min_value, max_value).tolist())

    def _set_shown(self, indices: Iterable[int], shown: bool) -> None:
        for index in indices:
            self.shown[index] = shown
            if index < len(self._plots):
                self._plots[index].visible = shown
                self._style_swatch(index)

    def _style_swatch(self, index: int) -> None:
        if index < len(self._swatches):
            color = self._colors[index] if self.shown[index] else SWATCH_OFF
            self._swatches[index].style = {"background_color": color, "border_radius": 2}

    def _set_axis(self, min_value: float, max_value: float) -> None:
        if self._max_label is not None and self._min_label is not None:
            self._max_label.text = f"{max_value:g}"
            self._min_label.text = f"{min_value:g}"


def _line_color(index: int) -> int:
    """Distinct line color of a taxel, as an omni.ui ABGR integer."""
    hue = (index * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.65, 1.0)
    return 0xFF000000 | round(blue * 255) << 16 | round(green * 255) << 8 | round(red * 255)
