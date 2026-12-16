# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Per-frame timing: median and 95th percentile of wall-clock durations.

The runtime protocol judges a configuration by the median and the 95th percentile of
the per-frame time against the camera's frame period, so those two are what this
keeps. Dependency-free so it can be tested offline.
"""

from __future__ import annotations

import math


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an ascending list (``fraction`` in (0, 1])."""
    if not sorted_values:
        raise ValueError("no samples")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    return sorted_values[max(math.ceil(fraction * len(sorted_values)) - 1, 0)]


class FrameTimer:
    """Collects frame durations in seconds and summarises them in milliseconds."""

    def __init__(self) -> None:
        self._samples: list[float] = []

    def record(self, seconds: float) -> None:
        self._samples.append(float(seconds))

    def reset(self) -> None:
        self._samples.clear()

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> tuple[float, ...]:
        """The raw durations in seconds, in capture order."""
        return tuple(self._samples)

    def summary(self) -> dict[str, float]:
        """``count``, ``mean_ms``, ``median_ms``, ``p95_ms`` and ``max_ms``; empty without samples.

        The median is the mean of the two middle samples for an even count; the 95th
        percentile is the nearest-rank one (the smallest sample with at least 95 % of
        the samples at or below it).
        """
        if not self._samples:
            return {}
        ordered = sorted(self._samples)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])
        return {
            "count": len(ordered),
            "mean_ms": 1e3 * sum(ordered) / len(ordered),
            "median_ms": 1e3 * median,
            "p95_ms": 1e3 * percentile(ordered, 0.95),
            "max_ms": 1e3 * ordered[-1],
        }
