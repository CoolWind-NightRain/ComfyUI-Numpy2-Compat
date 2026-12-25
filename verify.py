"""Verification for the ComfyUI NumPy 2.x compatibility custom node.

Run with the active ComfyUI interpreter:
  "E:\\ComfyUI\\.kano\\venv\\Scripts\\python.exe" verify.py
"""

from __future__ import annotations

import importlib.util
import os
import py_compile
import subprocess
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
CORE_PATH = os.path.join(HERE, "numpy2_compat.py")
PRESTARTUP_PATH = os.path.join(HERE, "prestartup_script.py")
PATCH_SCRIPT = os.path.join(HERE, "patch_controlnet_aux.py")


def load_core():
    spec = importlib.util.spec_from_file_location("_comfy_verify_shim", CORE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_patch_module():
    spec = importlib.util.spec_from_file_location("_comfy_verify_patch", PATCH_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    import numpy as np

    warnings.simplefilter("ignore", DeprecationWarning)
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | {sys.executable}")
    assert np.__version__.startswith("2."), "expected NumPy 2.x runtime (no downgrade)"

    before_float = "float" in vars(np)
    before_bool = "bool" in vars(np)
    before_lib = "numpy.lib.function_base" in sys.modules
    try:
        np.array([1, 2, 3], copy=False)
        copy_false_before = "ok"
    except ValueError as exc:
        copy_false_before = "ValueError" if "Unable to avoid copy" in str(exc) else f"ValueError: {exc}"
    print(f"Before shim: np.float={before_float}, np.bool={before_bool}, "
          f"numpy.lib.function_base_loaded={before_lib}, copy=False(list)={copy_false_before}")

    core = load_core()
    stats = core.apply()
    print(f"Shim stats: aliases={len(stats['aliases'])}, submodules={len(stats['lib_aliases'])}, "
          f"copy_wrappers={len(stats['copy_false_wrappers'])}")
    assert stats["active"] and stats["version"] == core.SHIM_VERSION
    assert stats["copy_false_wrappers"], "copy=False compatibility wrapper was not installed"

    # 1) Removed aliases and constants
    assert np.int is int
    assert np.float is float
    assert np.complex is complex
    assert np.object is object
    assert np.str is str
    assert np.unicode is np.str_
    assert np.float_ is np.float64
    assert np.complex_ is np.complex128
    assert np.string_ is np.bytes_
    assert np.unicode_ is np.str_
    assert np.bool8 is np.bool_
    assert np.NaN != np.NaN and np.NAN != np.NAN
    assert np.Inf == float("inf") and np.Infinity == float("inf") and np.infty == float("inf")
    assert np.PINF == float("inf") and np.NINF == float("-inf")
    assert np.PZERO == 0.0 and str(np.NZERO).startswith("-")

    # 2) Old dtype expressions seen in comfyui_controlnet_aux now work
    assert np.zeros(2, dtype=np.float).dtype == np.float64
    assert np.zeros(2, dtype=np.int).dtype == np.dtype(int)
    assert np.zeros(2, dtype=np.bool).dtype == np.bool_

    # 3) Removed function aliases
    assert np.product([2, 3, 4]) == 24
    assert list(np.cumproduct([2, 3, 4])) == [2, 6, 24]
    assert np.array_equal(np.row_stack([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]]))
    assert np.array_equal(np.in1d([1, 2, 3], [2, 3]), np.array([False, True, True]))
    assert np.trapz([0.0, 1.0, 2.0], dx=1.0) == 2.0
    assert np.asfarray([1, 2]).dtype == np.float64
    assert np.find_common_type([np.int32], [np.float32]) == np.dtype(np.float64)
    assert np.issubsctype(np.dtype(np.float32), np.floating)
    assert np.array_equal(np.msort(np.array([[2, 1], [1, 2]])), np.array([[1, 1], [2, 2]]))
    assert np.round_(1.6) == 2.0
    assert np.alltrue([True, True]) and np.sometrue([False, True])

    # 4) Relocated numpy.lib submodules
    import numpy.lib.function_base as function_base
    import numpy.lib.type_check as type_check
    import numpy.lib.arraysetops as arraysetops
    import numpy.lib.polynomial as polynomial
    import numpy.lib.shape_base as shape_base
    import numpy.lib.nanfunctions as nanfunctions
    import numpy.lib.index_tricks as index_tricks
    import numpy.lib.twodim_base as twodim_base

    assert function_base.average([1, 2, 3]) == 2.0
    assert type_check.isrealobj(1.0)
    assert hasattr(arraysetops, "unique")
    assert hasattr(polynomial, "polyval")
    assert hasattr(shape_base, "atleast_3d")
    assert hasattr(nanfunctions, "nanmean")
    assert hasattr(index_tricks, "r_")
    assert hasattr(twodim_base, "eye")

    # 5) copy=False semantics (NumPy 1.x "copy if needed"; used by some old nodes)
    arr = np.arange(4)
    assert np.array(arr, copy=False) is arr
    assert np.array([1, 2, 3], copy=False).tolist() == [1, 2, 3]
    assert np.array([1, 2, 3], dtype=np.float32, copy=False).dtype == np.float32
    assert np.asarray([1, 2, 3], copy=False).tolist() == [1, 2, 3]
    copied = np.array(arr, copy=True)
    assert copied is not arr and np.array_equal(copied, arr)

    # 6) Idempotence / warnings-free old attribute access
    stats2 = core.apply()
    assert stats2.get("already_applied") is True
    assert np._numpy2_compat_version == core.SHIM_VERSION
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = np.object, np.str
    assert not [w for w in caught if issubclass(w.category, FutureWarning)], caught

    # 7) Direct on-disk patches for comfyui_controlnet_aux
    patch_mod = load_patch_module()
    root = patch_mod.DEFAULT_ROOT
    for rel_parts, old, new, expect in patch_mod.EDITS:
        path = os.path.join(root, *rel_parts)
        assert os.path.isfile(path), path
        data = open(path, "rb").read()
        state = patch_mod._classify(data, old.encode(), new.encode(), expect)
        print(f"Patch state: {'/'.join(rel_parts)} -> {state}")
        assert state == "patched", f"{rel_parts} is {state}; run patch_controlnet_aux.py --apply"
        py_compile.compile(path, doraise=True)
    renderer = os.path.join(root, *patch_mod.EDITS[3][0])
    renderer_text = open(renderer, encoding="utf-8").read()
    assert "np.issubdtype(image.dtype, np.floating)" in renderer_text
    assert np.issubdtype(np.float32, np.floating) and np.issubdtype(np.float64, np.floating)

    # 8) Fresh process: ComfyUI prestartup hook and node package import
    code = (
        "import runpy, sys, numpy as np; "
        "runpy.run_path(sys.argv[1], run_name='comfy_prestartup_test'); "
        "assert 'float' in vars(np) and np.float is float; "
        "assert np.array([1, 2], copy=False).tolist() == [1, 2]; "
        "import numpy.lib.type_check; print('FRESH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code, PRESTARTUP_PATH],
                          capture_output=True, text=True)
    print("Fresh prestartup process:", proc.stdout.strip().replace("\n", " | "))
    if proc.returncode != 0:
        print(proc.stderr)
        return 1
    assert "FRESH_OK" in proc.stdout and "[numpy2-compat]" in proc.stdout

    node_code = (
        "import importlib.util, sys, numpy as np, runpy; "
        "ns = runpy.run_path(sys.argv[1], run_name='ComfyUI_Numpy2_Compat'); "
        "assert ns['NODE_CLASS_MAPPINGS'] == {}; "
        "assert 'float' in vars(np); print('NODE_OK')"
    )
    proc2 = subprocess.run([sys.executable, "-c", node_code, os.path.join(HERE, "__init__.py")],
                           capture_output=True, text=True)
    print("Fresh node __init__ process:", proc2.stdout.strip().replace("\n", " | "))
    if proc2.returncode != 0:
        print(proc2.stderr)
        return 1
    assert "NODE_OK" in proc2.stdout

    print("COMFY_NUMPY2_COMPAT_VERIFY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
