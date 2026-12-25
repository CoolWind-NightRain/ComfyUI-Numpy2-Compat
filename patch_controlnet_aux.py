"""Apply or revert NumPy 2.x source patches for comfyui_controlnet_aux.

Only five concrete uses of removed NumPy 1.x aliases are patched (with the
semantically correct replacements, e.g. ``np.floating`` rather than
``np.float`` inside ``np.issubdtype``). Original files are backed up byte for
byte under ``backups/comfyui_controlnet_aux/`` inside this custom node.

Usage (from anywhere):
  python patch_controlnet_aux.py --status
  python patch_controlnet_aux.py --apply
  python patch_controlnet_aux.py --revert [--force]
  python patch_controlnet_aux.py --root <path-to-comfyui_controlnet_aux>
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.normpath(os.path.join(HERE, "..", "comfyui_controlnet_aux"))
BACKUP_DIR = os.path.join(HERE, "backups", "comfyui_controlnet_aux")

# (relative path parts, original snippet, fixed snippet, expected count)
EDITS = [
    (
        ("src", "custom_mmpkg", "custom_mmcv", "ops", "nms.py"),
        "return [np.array(m, dtype=np.int) for m in matched]",
        "return [np.array(m, dtype=int) for m in matched]",
        1,
    ),
    (
        ("src", "custom_mmpkg", "custom_mmcv", "ops", "pixel_group.py"),
        "dtype=np.float))",
        "dtype=float))",
        1,
    ),
    (
        ("src", "custom_mmpkg", "custom_mmcv", "cnn", "bricks", "generalized_attention.py"),
        "(max_len, max_len, max_len_kv, max_len_kv), dtype=np.int)",
        "(max_len, max_len, max_len_kv, max_len_kv), dtype=int)",
        1,
    ),
    (
        ("src", "custom_mesh_graphormer", "utils", "renderer.py"),
        "np.issubdtype(image.dtype, np.float)",
        "np.issubdtype(image.dtype, np.floating)",
        2,
    ),
    (
        ("src", "custom_controlnet_aux", "diffusion_edge", "taming", "data", "coco.py"),
        "dtype=np.bool)",
        "dtype=bool)",
        1,
    ),
]


def _backup_path(root: str, rel_parts: tuple[str, ...]) -> str:
    return os.path.join(BACKUP_DIR, *rel_parts)


def _classify(data: bytes, old_b: bytes, new_b: bytes, expect: int) -> str:
    old_count = data.count(old_b)
    new_count = data.count(new_b)
    if old_count == expect and new_count == 0:
        return "original"
    if old_count == 0 and new_count == expect:
        return "patched"
    return "modified/unknown"


def _patched_bytes(orig: bytes, old_b: bytes, new_b: bytes, expect: int) -> bytes | None:
    if orig.count(old_b) != expect or orig.count(new_b) != 0:
        return None
    result = orig.replace(old_b, new_b)
    if result.count(new_b) != expect or result.count(old_b) != 0:
        return None
    return result


def apply_patches(root: str) -> int:
    failures = 0
    for rel_parts, old, new, expect in EDITS:
        rel = "/".join(rel_parts)
        path = os.path.join(root, *rel_parts)
        old_b, new_b = old.encode("utf-8"), new.encode("utf-8")
        if not os.path.isfile(path):
            print(f"[SKIP] {rel}: file not found at {path}")
            failures += 1
            continue
        data = open(path, "rb").read()
        state = _classify(data, old_b, new_b, expect)
        if state == "patched":
            print(f"[OK]   {rel}: already patched")
            continue
        if state != "original":
            print(f"[FAIL] {rel}: unexpected content (not original nor patched); left untouched")
            failures += 1
            continue
        patch_data = _patched_bytes(data, old_b, new_b, expect)
        if patch_data is None:
            print(f"[FAIL] {rel}: replacement verification failed; left untouched")
            failures += 1
            continue
        backup = _backup_path(root, rel_parts)
        if not os.path.exists(backup):
            os.makedirs(os.path.dirname(backup), exist_ok=True)
            with open(backup, "wb") as f:
                f.write(data)
        with open(path, "wb") as f:
            f.write(patch_data)
        print(f"[PATCHED] {rel}: {expect} occurrence(s); backup -> {backup}")
    return failures


def revert_patches(root: str, force: bool = False) -> int:
    failures = 0
    for rel_parts, old, new, expect in EDITS:
        rel = "/".join(rel_parts)
        path = os.path.join(root, *rel_parts)
        backup = _backup_path(root, rel_parts)
        old_b, new_b = old.encode("utf-8"), new.encode("utf-8")
        if not os.path.isfile(path):
            print(f"[SKIP] {rel}: file not found at {path}")
            failures += 1
            continue
        data = open(path, "rb").read()
        if os.path.isfile(backup):
            orig = open(backup, "rb").read()
            expected_patched = _patched_bytes(orig, old_b, new_b, expect)
            if data == orig:
                os.remove(backup)
                print(f"[OK]   {rel}: already original; removed stale backup")
                continue
            if expected_patched is not None and data == expected_patched:
                with open(path, "wb") as f:
                    f.write(orig)
                os.remove(backup)
                print(f"[REVERTED] {rel}: restored from backup")
                continue
            if force:
                with open(path, "wb") as f:
                    f.write(orig)
                os.remove(backup)
                print(f"[FORCED REVERT] {rel}: restored backup over locally modified file")
                continue
            print(
                f"[FAIL] {rel}: current file differs from both backup and expected patch; "
                "left untouched (use --force only if you accept losing local edits)"
            )
            failures += 1
            continue

        # No backup available: reverse the snippet if the file is cleanly patched.
        state = _classify(data, old_b, new_b, expect)
        if state == "original":
            print(f"[OK]   {rel}: already original")
            continue
        if state == "patched":
            restored = data.replace(new_b, old_b)
            with open(path, "wb") as f:
                f.write(restored)
            print(f"[REVERTED] {rel}: reversed patch text (no backup present)")
            continue
        print(f"[FAIL] {rel}: unexpected content and no backup; left untouched")
        failures += 1
    return failures


def show_status(root: str) -> int:
    unknown = 0
    for rel_parts, old, new, expect in EDITS:
        rel = "/".join(rel_parts)
        path = os.path.join(root, *rel_parts)
        backup = _backup_path(root, rel_parts)
        if not os.path.isfile(path):
            print(f"[MISSING] {rel}")
            unknown += 1
            continue
        data = open(path, "rb").read()
        state = _classify(data, old.encode("utf-8"), new.encode("utf-8"), expect)
        print(f"[{state.upper()}] {rel} (backup={'yes' if os.path.isfile(backup) else 'no'})")
        if state == "modified/unknown":
            unknown += 1
    return unknown


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="apply the five NumPy 2.x patches")
    group.add_argument("--revert", action="store_true", help="restore original files")
    group.add_argument("--status", action="store_true", help="show patch state (default)")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="comfyui_controlnet_aux directory")
    parser.add_argument("--force", action="store_true", help="with --revert, restore backup even if file was edited")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"comfyui_controlnet_aux directory not found: {root}", file=sys.stderr)
        return 2
    if args.apply:
        failures = apply_patches(root)
    elif args.revert:
        failures = revert_patches(root, force=args.force)
    else:
        failures = show_status(root)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
