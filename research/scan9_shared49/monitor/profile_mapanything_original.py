"""Observe the unchanged A-v4 runner, without changing inference arguments or results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
import traceback


DEFAULT_RUNNER = Path(__file__).resolve().parents[3] / "scripts/run_mapanything_batched.py"


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    Path(temporary.name).replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--work-root", type=Path, required=True, help="Work directory of the new comparison Scene")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("original_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    original = args.runner.resolve(strict=True)
    if original.name != "run_mapanything_batched.py":
        raise ValueError("Expected the original run_mapanything_batched.py entrypoint")
    work_root = args.work_root.resolve(strict=True)
    arguments = args.original_arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    if not arguments or Path(arguments[0]).resolve() != original.resolve():
        raise ValueError("Only the existing run_mapanything_batched.py entrypoint may be profiled")
    if (arguments.count("--output") != 1 or any(arg.startswith("--output=") for arg in arguments)
            or "--skip-tsdf" not in arguments):
        raise ValueError("Expected the original A-v4 offline depth-only command")
    depth_output = Path(arguments[arguments.index("--output") + 1]).resolve()
    target = args.output.resolve()
    if not target.is_relative_to(work_root) or not depth_output.is_relative_to(work_root):
        raise ValueError("Profiling and depth output must remain inside the new Scene work directory")
    if depth_output.exists() and any(depth_output.iterdir()):
        raise FileExistsError("A new empty raw depth directory is required")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch(exist_ok=False)  # Exclusive claim before any inference or report replacement.
    start = time.perf_counter()
    report = {"schema": "re3d-original-a4-profile-v1", "status": "running",
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "original_script": str(original), "original_script_sha256": checksum(original),
              "original_arguments": arguments, "calls": [],
              "instrumentation": "transparent MapAnything.infer wrapper; identical args/kwargs/return; CUDA synchronize around call; no precision, masking, grouping, camera or model changes"}
    torch = None
    original_infer = None
    model_class = None
    old_argv = sys.argv[:]
    try:
        import torch
        from mapanything.models import MapAnything

        if not torch.cuda.is_available():
            raise RuntimeError("This GPU comparison requires CUDA; a CPU fallback would not be comparable")
        model_class = MapAnything
        original_infer = MapAnything.infer
        report["runtime"] = {"python": sys.executable, "torch": torch.__version__,
                             "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}

        @functools.wraps(original_infer)
        def measured_infer(model, *positional, **keyword):
            views = positional[0] if positional else keyword.get("views", [])
            shapes = [list(view["img"].shape) for view in views if isinstance(view, dict) and "img" in view]
            call = {"index": len(report["calls"]), "status": "running", "input_views": len(views),
                    "input_image_tensor_shapes": shapes,
                    "keyword_arguments": {key: value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)
                                          for key, value in keyword.items()}}
            report["calls"].append(call)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            call_start = time.perf_counter()
            try:
                result = original_infer(model, *positional, **keyword)
                torch.cuda.synchronize()
                call["elapsed_seconds"] = time.perf_counter() - call_start
                call["status"] = "completed"
                call["output_depth_shapes"] = [list(view["depth_z"].shape) for view in result]
                return result
            except BaseException as error:
                call.update(status="failed", elapsed_seconds=time.perf_counter() - call_start,
                            error_type=type(error).__name__, error=str(error))
                raise
            finally:
                call["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                call["gpu_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
                write_report(target, report)

        MapAnything.infer = measured_infer
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        sys.path.insert(0, str(original.parent))
        sys.argv = arguments
        runpy.run_path(str(original), run_name="__main__")
        if checksum(original) != report["original_script_sha256"]:
            raise RuntimeError("Original A-v4 script changed during profiling")
        if not (depth_output / "prediction_manifest.json").is_file():
            raise RuntimeError("Original runner did not publish its completion manifest")
        report.update(status="completed", original_script_unchanged=True,
                      elapsed_seconds=time.perf_counter() - start,
                      inference_calls_seconds_sum=sum(call["elapsed_seconds"] for call in report["calls"]),
                      gpu_peak_allocated_bytes=max(call["gpu_peak_allocated_bytes"] for call in report["calls"]),
                      gpu_peak_reserved_bytes=max(call["gpu_peak_reserved_bytes"] for call in report["calls"]))
        write_report(target, report)
        print(json.dumps({key: report[key] for key in ("status", "elapsed_seconds", "inference_calls_seconds_sum", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes")}), flush=True)
    except BaseException as error:
        report.update(status="failed", elapsed_seconds=time.perf_counter() - start,
                      error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        write_report(target, report)
        raise
    finally:
        sys.argv = old_argv
        if model_class is not None and original_infer is not None:
            model_class.infer = original_infer


if __name__ == "__main__":
    main()
