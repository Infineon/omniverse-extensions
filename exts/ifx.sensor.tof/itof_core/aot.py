# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import json
import types
from pathlib import Path
import warp as wp
_BIN_DIR = Path(__file__).with_name('_bin')
_MANIFEST_PATH = _BIN_DIR / 'manifest.json'
_MANIFEST = json.loads(_MANIFEST_PATH.read_text(encoding='utf-8')) if _MANIFEST_PATH.is_file() else None
_loaded: dict[tuple[str, str], types.ModuleType] = {}

def precompiled() -> bool:
    return _MANIFEST is not None

def _binary_arch(device_arch: int) -> int:
    usable = [a for a in _MANIFEST['archs'] if a // 10 == device_arch // 10 and a <= device_arch]
    if not usable:
        shipped = ', '.join((f'sm_{a}' for a in _MANIFEST['archs']))
        raise RuntimeError(f'The iToF sensor model has no kernel binary for this GPU (sm_{device_arch}); this package ships {shipped}. Rebuild it with CUDA_ARCHS including {device_arch}.')
    return max(usable)

def ensure_loaded(module: types.ModuleType, device) -> None:
    if _MANIFEST is None:
        return
    device = wp.get_device(device)
    key = (module.__name__, device.alias)
    if _loaded.get(key) is module:
        return
    if module.__name__ not in _MANIFEST['modules']:
        raise RuntimeError(f'{module.__name__} has no precompiled kernel binary in this package')
    if not device.is_cuda:
        raise RuntimeError('The iToF sensor model ships CUDA kernel binaries only; run it on a CUDA device.')
    if wp.config.version != _MANIFEST['warp']:
        raise RuntimeError(f"The iToF sensor model was built for Warp {_MANIFEST['warp']}, but Warp {wp.config.version} is loaded; use the matching Isaac Sim release or rebuild the package.")
    wp.load_aot_module(module, device=device, arch=_binary_arch(device.arch), module_dir=str(_BIN_DIR), use_ptx=False, strip_hash=True)
    _loaded[key] = module
