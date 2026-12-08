"""Measure a smoke script inside the Linux sandbox venv."""

import json
import runpy
import sys
import time
import traceback


def main() -> int:
    if sys.platform != "linux":
        raise RuntimeError("The measurement harness requires the Linux sandbox")
    import resource

    error = None
    started = time.perf_counter()
    try:
        if len(sys.argv) != 3:
            raise ValueError("usage: measure.py <smoke_script_path> <module_or_package>")
        # Forward the original package spec, including pins, to the smoke script.
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code is not None and exc.code != 0:
            error = f"SystemExit: {exc.code}"
    except BaseException:  # noqa: BLE001 - report even an interrupt raised by the smoke script.
        error = traceback.format_exc()

    result = {
        "import_time_ms": (time.perf_counter() - started) * 1000,
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "smoke_test_passed": error is None,
        "error": error,
    }
    # Start a fresh line even when the script printed a partial line.
    print("\n__RADAR_SANDBOX_JSON__:" + json.dumps(result), flush=True)
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
