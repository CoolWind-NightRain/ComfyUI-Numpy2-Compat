"""ComfyUI prestartup hook: install NumPy 2.x shim before any custom node.

ComfyUI's main.py executes every custom node's prestartup_script.py before
nodes are imported / loaded, independent of os.listdir() order. If this file
is renamed to *.disabled, neither prestartup nor node loading runs.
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


_load_core().apply()
