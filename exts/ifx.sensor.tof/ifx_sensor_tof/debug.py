# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Crash diagnostics: a flushed event trace plus Python tracebacks for native faults.

``enable()`` opens ``itof_trace_<utc time>_<pid>.log`` in the Kit log directory.
Every line is flushed as it is written, so the last line names the last step
that started before a crash. ``faulthandler`` writes the Python stack of every
thread into the same file when the process takes a native signal (SIGSEGV,
SIGABRT, ...), then hands over to Kit's own crash handler. Off by default; set
the environment variable ``IFX_ITOF_TRACE=1`` before starting Isaac Sim to
switch it on.

In verbose mode (see :func:`set_verbose`) :func:`step` additionally
synchronises the GPU after each step, so an asynchronous CUDA error is
reported at the step that caused it.
"""

from __future__ import annotations

import contextlib
import datetime
import faulthandler
import os
import tempfile
import threading

_ENV_SWITCH = "IFX_ITOF_TRACE"

_file = None
_verbose = False


def _log_dir() -> str:
    try:
        import carb.tokens

        path = carb.tokens.get_tokens_interface().resolve("${logs}")
        if path and os.path.isdir(path):
            return path
    except Exception:  # noqa: BLE001 - diagnostics must never break startup
        pass
    return tempfile.gettempdir()


def enable() -> str | None:
    """Open the trace file and arm ``faulthandler``. Returns the file path."""
    global _file
    if _file is not None or os.environ.get(_ENV_SWITCH) != "1":
        return None
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = os.path.join(_log_dir(), f"itof_trace_{stamp}_{os.getpid()}.log")
    try:
        _file = open(path, "a", buffering=1, encoding="utf-8")
    except OSError:
        return None
    faulthandler.enable(file=_file, all_threads=True)
    trace(f"trace enabled, pid={os.getpid()}")
    try:
        import warp as wp

        device = wp.get_device()
        trace(f"warp {wp.config.version} device={device} arch={getattr(device, 'arch', '?')}")
        import omni.kit.app

        trace(f"kit {omni.kit.app.get_app().get_kit_version()}")
    except Exception as error:  # noqa: BLE001
        trace(f"environment probe failed: {error!r}")
    try:
        import carb

        carb.log_warn(f"[ifx.sensor.tof] debug trace: {path}")
    except Exception:  # noqa: BLE001
        pass
    return path


def disable() -> None:
    global _file
    if _file is None:
        return
    trace("trace disabled")
    faulthandler.disable()
    _file.close()
    _file = None


def enabled() -> bool:
    return _file is not None


def trace(message: str) -> None:
    if _file is None:
        return
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    try:
        _file.write(f"{now} [{threading.current_thread().name}] {message}\n")
    except (OSError, ValueError):
        pass


def set_verbose(flag: bool) -> None:
    global _verbose
    _verbose = bool(flag) and _file is not None


def verbose() -> bool:
    return _verbose


def trace_verbose(message: str) -> None:
    if _verbose:
        trace(message)


def describe(obj) -> str:
    """One-line summary of an array: type, shape, device pointer, device and dtype."""
    if obj is None:
        return "None"
    ptr = getattr(obj, "ptr", None)
    shape = getattr(obj, "shape", None)
    return (
        f"{type(obj).__name__}{tuple(shape) if shape is not None else ''}"
        f" ptr={hex(ptr) if ptr is not None else '-'}"
        f" device={getattr(obj, 'device', '-')} dtype={getattr(obj, 'dtype', '-')}"
    )


@contextlib.contextmanager
def step(label: str):
    """Trace a step and, in verbose mode, synchronise the GPU when it ends."""
    if not _verbose:
        yield
        return
    trace(f"> {label}")
    try:
        yield
        import warp as wp

        wp.synchronize_device()
    except BaseException as error:
        trace(f"! {label} raised {error!r}")
        raise
    trace(f"< {label}")
