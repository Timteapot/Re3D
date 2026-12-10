"""Run one Python stage driver in a Windows Job and record historical resource metrics."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from windows_job import WindowsJob


# EOF also exits the waiting process if the supervisor dies before assigning the Job.
GATED_RUNNER = """import pathlib, runpy, sys
if sys.stdin.buffer.readline() != b'run\\n':
    raise SystemExit(92)
sys.argv = sys.argv[1:]
sys.path.insert(0, str(pathlib.Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def gpu_snapshot() -> dict:
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
        name, total, used, utilization = probe.stdout.splitlines()[0].rsplit(",", 3)
        return {"name": name.strip(), "total_mib": float(total), "used_mib": float(used),
                "utilization_percent": float(utilization)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as error:
        return {"unavailable": type(error).__name__}


def tree_rss(pid: int) -> int:
    total = 0
    try:
        root = psutil.Process(pid)
        for proc in [root, *root.children(recursive=True)]:
            try:
                total += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except psutil.NoSuchProcess:
        pass
    return total


def observe(command: list[str], directory: Path, minimum_ram: int) -> int:
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {
        "schema": "re3d-shared49-observation-v1", "command": command, "cwd": str(Path.cwd()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "driver_sha256": hashlib.sha256(Path(command[1]).read_bytes()).hexdigest(),
        "minimum_available_ram_guard_bytes": minimum_ram, "sample_interval_seconds": 2,
        "samples": 0, "minimum_available_ram_bytes": None, "peak_process_tree_sum_rss_bytes": None,
        "peak_device_wide_gpu_used_mib": None, "guard_stop_reason": None, "exit_code": None,
        "containment": None, "status": "starting",
    }
    job = None
    process = None
    try:
        initial_ram = psutil.virtual_memory().available
        if initial_ram < minimum_ram:
            report.update(status="guard_stopped", guard_stop_reason="available_ram_below_guard_before_start",
                          minimum_available_ram_bytes=initial_ram)
            return 90
        job = WindowsJob()
        report["gpu_before"] = gpu_snapshot()
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                           HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        with (directory / "pipeline.stdout.log").open("xb") as log, (
                directory / "samples.jsonl").open("x", encoding="utf-8") as samples:
            process = subprocess.Popen([command[0], "-c", GATED_RUNNER, *command[1:]], env=environment,
                                       stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                job.assign(process)
                process.stdin.write(b"run\n")
            finally:
                process.stdin.close()
            while True:
                available = psutil.virtual_memory().available
                rss = tree_rss(process.pid)
                gpu = gpu_snapshot()
                sample = {"elapsed_seconds": round(time.monotonic() - start, 3),
                          "available_ram_bytes": available, "process_tree_sum_rss_bytes": rss,
                          "gpu_device_wide": gpu}
                samples.write(json.dumps(sample) + "\n")
                samples.flush()
                report["samples"] += 1
                last_minimum = report["minimum_available_ram_bytes"]
                report["minimum_available_ram_bytes"] = available if last_minimum is None else min(available, last_minimum)
                report["peak_process_tree_sum_rss_bytes"] = max(report["peak_process_tree_sum_rss_bytes"] or 0, rss)
                if "used_mib" in gpu:
                    report["peak_device_wide_gpu_used_mib"] = max(report["peak_device_wide_gpu_used_mib"] or 0, gpu["used_mib"])
                if process.poll() is not None:
                    break
                if available < minimum_ram:
                    report.update(status="guard_stopped", guard_stop_reason="available_ram_below_configured_guard")
                    break
                time.sleep(2)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            if job is not None:
                report["containment"] = job.terminate_and_verify()
        except BaseException as error:
            report.update(status="failed", cleanup_error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if job is not None:
                job.close()
            if process is not None:
                report["exit_code"] = process.wait(timeout=10)
                if report["status"] == "starting":
                    report["status"] = "completed" if process.returncode == 0 else "failed"
            report["elapsed_seconds"] = time.monotonic() - start
            (directory / "observation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 90 if report["guard_stop_reason"] else report["exit_code"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="A new observation directory")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--minimum-available-ram-gib", type=float, default=8.0)
    parser.add_argument("driver_args", nargs=argparse.REMAINDER, help="-- driver.py [driver arguments]")
    args = parser.parse_args()
    driver_args = args.driver_args[1:] if args.driver_args[:1] == ["--"] else args.driver_args
    if not driver_args or not math.isfinite(args.minimum_available_ram_gib) or args.minimum_available_ram_gib <= 0:
        parser.error("supply a driver script and a finite positive RAM guard")
    if os.name != "nt":
        parser.error("the historical process-tree boundary requires Windows")
    driver = Path(driver_args[0]).resolve(strict=True)
    command = [str(args.python.resolve(strict=True)), str(driver), *driver_args[1:]]
    return observe(command, args.output_dir.resolve(), int(args.minimum_available_ram_gib * 1024**3))


if __name__ == "__main__":
    sys.exit(main())
