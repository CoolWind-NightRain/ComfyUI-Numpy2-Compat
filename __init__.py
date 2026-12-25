"""Side-effect-only ComfyUI custom node providing NumPy 2.x compatibility.

The actual shim is installed earlier by prestartup_script.py. This module
re-applies it idempotently (harmless) and exposes empty node mappings so
ComfyUI treats the custom node as loaded successfully.
"""

from __future__ import annotations

import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CORE_PATH = os.path.join(_HERE, "numpy2_compat.py")
_MODULE_NAME = "comfy_numpy2_compat"


def _load_core():
    mod = sys.modules.get(_MODULE_NAME)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"numpy2-compat: cannot load shim from {_CORE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    _load_core().apply()
except Exception as exc:  # keep ComfyUI loading even if shim fails
    print(f"[numpy2-compat] WARNING: failed to apply shim: {exc}", flush=True)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
