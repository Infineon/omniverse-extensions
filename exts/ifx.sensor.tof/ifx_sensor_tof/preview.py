# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""GPU-resident preview surfaces for the sensor view window.

omni.ui can upload a texture straight from a device pointer
(ByteImageProvider.set_bytes_data_from_gpu), so a preview never leaves the GPU:
the sensor output is colour-mapped into an RGBA8 Warp array in place and only
its pointer is handed to the UI.
"""

from __future__ import annotations

import warp as wp

#: Threads used for the auto-range reduction. One small readback per refresh.
_PARTIALS = 256
_HISTOGRAM_BINS = 256

#: Sentinel seeding the min/max reduction, so an all-invalid field is detectable.
_FLOAT_MAX = 3.4e38


@wp.func
def _ramp(t: float) -> wp.vec3:
    """Blue -> cyan -> green -> yellow -> red, for scalar fields."""
    u = wp.clamp(t, 0.0, 1.0)
    r = wp.clamp(1.5 - wp.abs(4.0 * u - 3.0), 0.0, 1.0)
    g = wp.clamp(1.5 - wp.abs(4.0 * u - 2.0), 0.0, 1.0)
    b = wp.clamp(1.5 - wp.abs(4.0 * u - 1.0), 0.0, 1.0)
    return wp.vec3(r, g, b)


@wp.kernel
def _scalar_to_rgba(
    src: wp.array2d(dtype=wp.float32),
    valid: wp.array2d(dtype=wp.uint8),
    dst: wp.array3d(dtype=wp.uint8),
    lo: wp.float32,
    hi: wp.float32,
    colorize: wp.int32,
    wrap: wp.int32,
):
    i, j = wp.tid()
    value = src[i, j]
    if value != value or valid[i, j] == 0:  # invalid pixels stay black
        dst[i, j, 0] = wp.uint8(0)
        dst[i, j, 1] = wp.uint8(0)
        dst[i, j, 2] = wp.uint8(0)
        dst[i, j, 3] = wp.uint8(255)
        return

    t = (value - lo) / wp.max(hi - lo, 1.0e-9)
    if wrap == 1:
        t = t - wp.floor(t)
    if colorize == 1:
        rgb = _ramp(t)
    else:
        g = wp.clamp(t, 0.0, 1.0)
        rgb = wp.vec3(g, g, g)

    dst[i, j, 0] = wp.uint8(wp.clamp(rgb[0] * 255.0, 0.0, 255.0))
    dst[i, j, 1] = wp.uint8(wp.clamp(rgb[1] * 255.0, 0.0, 255.0))
    dst[i, j, 2] = wp.uint8(wp.clamp(rgb[2] * 255.0, 0.0, 255.0))
    dst[i, j, 3] = wp.uint8(255)


@wp.kernel
def _rgba16_to_rgba(
    src: wp.array3d(dtype=wp.float16),
    dst: wp.array3d(dtype=wp.uint8),
    scale: wp.float32,
):
    i, j = wp.tid()
    for c in range(3):
        # HDR radiance spans decades, so display it gamma-encoded.
        v = wp.clamp(float(src[i, j, c]) * scale, 0.0, 1.0)
        dst[i, j, c] = wp.uint8(wp.clamp(wp.pow(v, 1.0 / 2.2) * 255.0, 0.0, 255.0))
    dst[i, j, 3] = wp.uint8(255)


@wp.kernel
def _absmax_partial(src: wp.array2d(dtype=wp.float32), valid: wp.array2d(dtype=wp.uint8), partials: wp.array(dtype=wp.float32)):
    t = wp.tid()
    stride = partials.shape[0]
    width = src.shape[1]
    total = src.shape[0] * width

    peak = float(0.0)
    idx = t
    while idx < total:
        row = idx / width
        value = wp.abs(src[row, idx - row * width])
        if value == value and valid[row, idx - row * width] != 0:
            peak = wp.max(peak, value)
        idx += stride
    partials[t] = peak


@wp.kernel
def _absmax_partial_rgba16(src: wp.array3d(dtype=wp.float16), partials: wp.array(dtype=wp.float32)):
    t = wp.tid()
    stride = partials.shape[0]
    width = src.shape[1]
    total = src.shape[0] * width

    peak = float(0.0)
    idx = t
    while idx < total:
        row = idx / width
        col = idx - row * width
        for c in range(3):
            value = float(src[row, col, c])
            if value == value:
                peak = wp.max(peak, value)
        idx += stride
    partials[t] = peak


@wp.kernel
def _absmax_reduce(partials: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
    wp.atomic_max(out, 0, partials[wp.tid()])


@wp.kernel
def _minmax_partial(
    src: wp.array2d(dtype=wp.float32),
    valid: wp.array2d(dtype=wp.uint8),
    lo_partials: wp.array(dtype=wp.float32),
    hi_partials: wp.array(dtype=wp.float32),
):
    t = wp.tid()
    stride = lo_partials.shape[0]
    width = src.shape[1]
    total = src.shape[0] * width

    lo = float(3.4e38)
    hi = float(-3.4e38)
    idx = t
    while idx < total:
        row = idx / width
        value = src[row, idx - row * width]
        if value == value and valid[row, idx - row * width] != 0:
            lo = wp.min(lo, value)
            hi = wp.max(hi, value)
        idx += stride
    lo_partials[t] = lo
    hi_partials[t] = hi


@wp.kernel
def _minmax_reduce(
    lo_partials: wp.array(dtype=wp.float32),
    hi_partials: wp.array(dtype=wp.float32),
    out: wp.array(dtype=wp.float32),
):
    t = wp.tid()
    wp.atomic_min(out, 0, lo_partials[t])
    wp.atomic_max(out, 1, hi_partials[t])


@wp.kernel
def _histogram(
    src: wp.array2d(dtype=wp.float32),
    valid: wp.array2d(dtype=wp.uint8),
    lo: wp.float32,
    hi: wp.float32,
    histogram: wp.array(dtype=wp.int32),
):
    i, j = wp.tid()
    value = src[i, j]
    if value == value and valid[i, j] != 0:
        position = (value - lo) / wp.max(hi - lo, 1.0e-9)
        bin_index = wp.int32(wp.clamp(position * float(_HISTOGRAM_BINS), 0.0,
                                      float(_HISTOGRAM_BINS - 1)))
        wp.atomic_add(histogram, bin_index, 1)


class PreviewSurface:
    """An RGBA8 device texture that any sensor AOV can be rendered into."""

    def __init__(self, device: str = "cuda:0"):
        self._device = device
        self._rgba: wp.array | None = None
        self._partials = wp.zeros(_PARTIALS, dtype=wp.float32, device=device)
        self._peak = wp.zeros(1, dtype=wp.float32, device=device)
        self._lo_partials = wp.zeros(_PARTIALS, dtype=wp.float32, device=device)
        self._hi_partials = wp.zeros(_PARTIALS, dtype=wp.float32, device=device)
        self._bounds = wp.zeros(2, dtype=wp.float32, device=device)
        self._histogram = wp.zeros(_HISTOGRAM_BINS, dtype=wp.int32, device=device)
        self._valid = None
        self._all_valid = None
        self.width = 0
        self.height = 0

    @property
    def ptr(self) -> int:
        return 0 if self._rgba is None else self._rgba.ptr

    @property
    def rgba(self):
        """The RGBA8 device array, or None before the first draw."""
        return self._rgba

    def clear(self) -> None:
        if self._rgba is None:
            self._ensure(1, 1)
        self._rgba.zero_()

    def _ensure(self, height: int, width: int) -> None:
        if self._rgba is None or (self.height, self.width) != (height, width):
            self._rgba = wp.zeros((height, width, 4), dtype=wp.uint8, device=self._device)
            self.height, self.width = height, width

    def _absmax(self, src, kernel) -> float:
        self._peak.zero_()
        if kernel is _absmax_partial:
            inputs = [src, self._valid, self._partials]
        else:
            inputs = [src, self._partials]
        wp.launch(kernel, dim=_PARTIALS, inputs=inputs, device=self._device)
        wp.launch(_absmax_reduce, dim=_PARTIALS, inputs=[self._partials, self._peak],
                  device=self._device)
        return float(self._peak.numpy()[0])

    def _minmax(self, src) -> tuple[float, float]:
        """Smallest and largest finite value in *src*, ignoring NaN pixels."""
        self._bounds.assign([_FLOAT_MAX, -_FLOAT_MAX])
        wp.launch(_minmax_partial, dim=_PARTIALS,
                  inputs=[src, self._valid, self._lo_partials, self._hi_partials], device=self._device)
        wp.launch(_minmax_reduce, dim=_PARTIALS,
                  inputs=[self._lo_partials, self._hi_partials, self._bounds],
                  device=self._device)
        lo, hi = (float(v) for v in self._bounds.numpy())
        if lo > hi:  # every pixel was invalid
            return 0.0, 0.0
        return lo, hi

    def _percentile_range(self, src, lo: float, hi: float) -> tuple[float, float]:
        """Approximate the central range from a small GPU histogram."""
        if hi <= lo:
            return lo, hi
        self._histogram.zero_()
        wp.launch(_histogram, dim=(src.shape[0], src.shape[1]),
                  inputs=[src, self._valid, lo, hi, self._histogram],
                  device=self._device)
        counts = self._histogram.numpy()
        total = int(counts.sum())
        if total == 0:
            return 0.0, 0.0
        low_target = max(0, int(total * 0.01) - 1)
        high_target = min(total - 1, int(total * 0.99))
        cumulative = 0
        low_bin = high_bin = -1
        for index, count in enumerate(counts):
            cumulative += int(count)
            if cumulative > low_target and low_bin < 0:
                low_bin = index
            if cumulative > high_target:
                high_bin = index
                break
        step = (hi - lo) / _HISTOGRAM_BINS
        return lo + low_bin * step, lo + (high_bin + 1) * step

    def draw_scalar(self, src, lo: float | None = 0.0, hi: float | None = None,
                    colorize: bool = True, valid=None, wrap: bool = False) -> tuple[float, float]:
        """Colour-map a 2D float field.

        ``lo=None`` auto-ranges both ends over the valid pixels; ``hi=None``
        alone keeps the low end fixed and auto-ranges the top to the peak
        magnitude. ``wrap=True`` repeats values above ``hi`` cyclically.
        Returns the (lo, hi) actually used.
        """
        self._ensure(src.shape[0], src.shape[1])
        if valid is None:
            if self._all_valid is None or self._all_valid.shape != src.shape:
                self._all_valid = wp.ones(src.shape, dtype=wp.uint8, device=self._device)
            self._valid = self._all_valid
        else:
            self._valid = valid
        if lo is None:
            lo, auto_hi = self._minmax(src)
            if hi is None:
                lo, hi = self._percentile_range(src, lo, auto_hi)
        elif hi is None:
            hi = self._absmax(src, _absmax_partial)
        if hi <= lo:
            hi = lo + 1.0e-6
        wp.launch(_scalar_to_rgba, dim=(self.height, self.width),
                  inputs=[src, self._valid, self._rgba, float(lo), float(hi),
                          1 if colorize else 0, 1 if wrap else 0],
                  device=self._device)
        return lo, hi

    def draw_hdr(self, src) -> tuple[float, float]:
        """Tone-map a (H, W, 4) float16 radiance buffer. Returns (0, peak)."""
        self._ensure(src.shape[0], src.shape[1])
        peak = self._absmax(src, _absmax_partial_rgba16)
        wp.launch(_rgba16_to_rgba, dim=(self.height, self.width),
                  inputs=[src, self._rgba, 1.0 / max(peak, 1.0e-9)], device=self._device)
        return 0.0, peak
