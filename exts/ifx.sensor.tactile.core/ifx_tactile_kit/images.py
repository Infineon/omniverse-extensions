# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Image helpers of the previews: color maps, placeholders and PNG encoding."""

from __future__ import annotations

import struct
import zlib

import numpy as np


def pressure_to_rgba(pressure: np.ndarray, max_pressure: float, colormap: str) -> np.ndarray:
    """Color a map on a scale from 0 to ``max_pressure``, as ``(rows, cols, 4)`` uint8 RGBA."""
    normalized = np.clip(pressure / max(max_pressure, 1.0e-6), 0.0, 1.0)
    if colormap == "Warm":
        rgb = np.stack(
            [255.0 * normalized, 210.0 * np.power(normalized, 1.5), 60.0 * normalized * (1.0 - normalized)], axis=-1
        )
    else:
        colors = np.array([[0, 0, 0], [0, 80, 255], [0, 220, 255], [255, 220, 0], [255, 30, 0]], dtype=np.float32)
        scaled = normalized * float(len(colors) - 1)
        lower = np.floor(scaled).astype(np.int32)
        upper = np.clip(lower + 1, 0, len(colors) - 1)
        t = (scaled - lower)[..., None]
        rgb = colors[lower] * (1.0 - t) + colors[upper] * t
    return rgb_to_rgba(rgb)


def rgb_to_rgba(rgb: np.ndarray) -> np.ndarray:
    """Opaque uint8 RGBA from float RGB in [0, 255]."""
    rgba = np.empty((*rgb.shape[:-1], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def placeholder_rgba(height: int, width: int) -> np.ndarray:
    """Checkerboard shown before the first reading."""
    y, x = np.indices((height, width), dtype=np.int32)
    tile = ((x // 12 + y // 12) % 2).astype(bool)
    edge = 2  # Border width [px].
    border = (x < edge) | (x >= width - edge) | (y < edge) | (y >= height - edge)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[...] = (30, 36, 42, 255)
    rgba[tile] = (42, 48, 54, 255)
    rgba[border] = (95, 105, 115, 255)
    return rgba


def rgba_png_bytes(rgba: bytes, width: int, height: int) -> bytes:
    """Encode 8-bit RGBA pixels as a PNG file."""
    row_stride = int(width) * 4
    raw = b"".join(b"\x00" + rgba[row * row_stride : (row + 1) * row_stride] for row in range(int(height)))
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", struct.pack(">IIBBBBB", int(width), int(height), 8, 6, 0, 0, 0)),
            _png_chunk(b"IDAT", zlib.compress(raw)),
            _png_chunk(b"IEND", b""),
        ]
    )


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)
