"""ComfyUI-Manager installer hook: intentionally does not touch pip."""


def install():
    try:
        import numpy

        print(
            f"[numpy2-compat] install hook: no pip changes; NumPy {numpy.__version__} "
            "is shimmed at startup by prestartup_script.py."
        )
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"[numpy2-compat] install hook: NumPy check skipped: {exc}")


if __name__ == "__main__":
    install()
