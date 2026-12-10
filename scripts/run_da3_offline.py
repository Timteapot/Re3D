"""Isolated DA3 experiment using Re3D's existing camera and OpenMVS tools.

The default is a read-only command plan. Execution creates a new Scene; only a
matching --resume can reuse completed stages. An incomplete stage is deliberately
not retried over partial output: use a new Scene after diagnosing it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from run_pipeline import Pipeline, ROOT, read_json, resolve_runtime_path


LABEL = "DA3-Large-1.1"
SCHEMA = "re3d-da3-offline-v1"
SUPPORTED = {".png", ".jpg", ".jpeg"}
IDENTITY_SCRIPTS = (
    "run_da3_offline.py", "run_depthanything3_batched.py", "da3_adapter.py", "run_pipeline.py",
    "prepare_dataset.py", "run_colmap_shared.py", "sfm_quality.py", "extract_colmap_cameras.py",
    "prepare_openmvs_texture_input.py", "calibrate_depths_to_colmap_sparse.py",
    "optimize_multiview_depths.py", "export_model_depths_to_openmvs.py", "openmvs_dmap.py",
    "validate_openmvs_handoff.py", "stage_openmvs_handoff.py", "normalize_openmvs_output.py",
    "normalized_artifact.py", "validate_scan9_normals.py", "appearance_pixel_frames.py", "validate_outputs.py",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_record(path: Path) -> dict:
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError(f"Reparse/symlink input is not accepted: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def tree_records(path: Path) -> dict[str, dict]:
    if not path.is_dir():
        raise FileNotFoundError(path)
    records = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ValueError(f"Reparse/symlink input is not accepted: {item}")
        if item.is_file():
            records[item.relative_to(path).as_posix()] = file_record(item)
    if not records:
        raise ValueError(f"Expected a nonempty artifact directory: {path}")
    return records


def image_records(directory: Path) -> dict[str, dict]:
    paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in SUPPORTED)
    if len(paths) < 3:
        raise ValueError("At least three input images are required")
    if len({path.stem.casefold() for path in paths}) != len(paths):
        raise ValueError("Image stems must be unique across extensions and case")
    return {path.name: file_record(path) for path in paths}


def model_records(directory: Path) -> dict[str, dict]:
    # Bind actual inference payloads, not changing Hub download-cache metadata.
    paths = sorted({*directory.glob("*.safetensors"), *directory.glob("*.json")})
    if not (directory / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in paths):
        raise FileNotFoundError(f"Expected config.json and local safetensors weights: {directory}")
    return {path.relative_to(directory).as_posix(): file_record(path) for path in paths}


def source_records(directory: Path) -> dict[str, dict]:
    paths = sorted({directory / "pyproject.toml", *directory.glob("src/**/*.py"),
                    *directory.glob("src/**/*.yaml"), *directory.glob("src/**/*.yml")})
    return {path.relative_to(directory).as_posix(): file_record(path) for path in paths}


def environment_snapshot(python: Path) -> dict:
    result = subprocess.run([str(python), "-m", "pip", "freeze", "--all"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"Cannot bind Python dependency identity ({python}), exit code {result.returncode}: {result.stderr}")
    return {"python": str(python.resolve()), "packages": sorted(result.stdout.splitlines())}


class RunJournal:
    """Fail-closed stage resume with immutable identity and artifact hashes."""

    def __init__(self, work: Path, outputs: Path, logs: Path, identity: dict,
                 resume: bool, dry_run: bool = False) -> None:
        self.work, self.outputs, self.logs = work, outputs, logs
        self.directory = work / "da3-offline"
        self.identity = identity
        self.fingerprint = object_hash(identity)
        self.resume, self.dry_run = resume, dry_run

    def initialize(self) -> None:
        if self.dry_run:
            return
        manifest = self.directory / "run-identity.json"
        if self.resume:
            if not manifest.is_file():
                raise FileNotFoundError("--resume requires an existing DA3 run-identity.json")
            saved = read_json(manifest)
            if saved.get("identity") != self.identity or saved.get("fingerprint") != self.fingerprint:
                raise ValueError("Scene identity changed (input/model/code/config/runtime); use a new Scene")
        else:
            occupied = [path for path in (self.work, self.outputs, self.logs)
                        if path.exists() and any(path.iterdir())]
            if occupied:
                raise FileExistsError(f"New Scene directories must be empty: {occupied}; use --resume only for this run")
            for path in (self.work, self.outputs, self.logs):
                path.mkdir(parents=True, exist_ok=True)
            atomic_json(manifest, {"schema": SCHEMA, "created_at_utc": utc_now(),
                                   "fingerprint": self.fingerprint, "identity": self.identity})

    def snapshot(self, path: Path) -> dict:
        resolved = path.resolve()
        if not any(resolved.is_relative_to(root.resolve()) for root in (self.work, self.outputs)):
            raise ValueError(f"Artifact is outside the new Scene: {resolved}")
        if path.is_dir():
            return {"path": str(resolved), "kind": "directory", "files": tree_records(path)}
        return {"path": str(resolved), "kind": "file", **file_record(path)}

    def verify_artifacts(self, artifacts: list[dict]) -> None:
        for saved in artifacts:
            current = self.snapshot(Path(saved["path"]))
            if current != saved:
                raise ValueError(f"Completed stage artifact changed: {saved['path']}; use a new Scene")

    def bind(self, name: str, value: dict) -> None:
        if self.dry_run:
            return
        path = self.directory / f"{name}-binding.json"
        expected = {"run_fingerprint": self.fingerprint, "value": value}
        if path.exists():
            if read_json(path) != expected:
                raise ValueError(f"{name} identity changed; use a new Scene")
        else:
            atomic_json(path, expected)

    def step(self, name: str, command: list[Path | str], marker: Path,
             artifacts: Callable[[], list[Path]], execute: Callable[[], None],
             camera_hash: str | None = None) -> None:
        stage_identity = {"run_fingerprint": self.fingerprint,
                          "command": [str(value) for value in command], "camera_sha256": camera_hash}
        receipt_path = self.directory / "stages" / f"{name}.json"
        started_path = receipt_path.with_suffix(".started.json")
        if self.dry_run:
            execute()
            return
        if receipt_path.exists():
            saved = read_json(receipt_path)
            if saved.get("identity") != stage_identity or saved.get("status") != "complete":
                raise ValueError(f"Stage identity mismatch: {name}")
            self.verify_artifacts(saved["artifacts"])
            print(f"[verified-skip] {name}", flush=True)
            return
        if started_path.exists() or marker.exists():
            raise FileExistsError(f"Unreceipted/partial stage {name}; inspect it and use a new Scene instead of mixing output")
        atomic_json(started_path, {"started_at_utc": utc_now(), "identity": stage_identity})
        started = time.monotonic()
        try:
            execute()
        except Exception as error:
            match = re.search(r"exit code (-?\d+)", str(error))
            atomic_json(started_path, {"status": "failed", "identity": stage_identity,
                                      "elapsed_seconds": time.monotonic() - started,
                                      "exit_code": int(match.group(1)) if match else None,
                                      "error": str(error), "failed_at_utc": utc_now()})
            raise
        if not marker.is_file():
            raise RuntimeError(f"Stage {name} did not create its marker: {marker}")
        snapshots = [self.snapshot(path) for path in artifacts()]
        atomic_json(receipt_path, {"status": "complete", "completed_at_utc": utc_now(),
                                   "identity": stage_identity, "artifacts": snapshots,
                                   "elapsed_seconds": time.monotonic() - started, "exit_code": 0})


class DA3OfflinePipeline(Pipeline):
    def __init__(self, scene: str, images: Path, offline_config: Path, paths_path: Path,
                 *, da3_python: Path | None = None, resume: bool = False,
                 dry_run: bool = True, stop_after: str = "complete") -> None:
        self.offline_config_path = offline_config.resolve()
        self.offline = read_json(self.offline_config_path)
        if self.offline.get("schema") != SCHEMA:
            raise ValueError(f"offline config schema must be {SCHEMA}")
        self.validate_offline_config()
        baseline = resolve_runtime_path(self.offline["pipeline_config"]).resolve()
        # Explicit directories prevent inherited RE3D_*_DIR from touching another run.
        super().__init__(scene, images, {"a"}, baseline, paths_path, dry_run,
                         work_dir=ROOT / "work" / scene, output_dir=ROOT / "outputs" / scene,
                         log_dir=ROOT / "logs" / scene)
        self.da3_python = (da3_python or resolve_runtime_path(self.offline["da3_python"])).resolve()
        self.model = resolve_runtime_path(self.offline["model"]).resolve()
        self.source_dir = resolve_runtime_path(self.offline["source_dir"]).resolve()
        self.da3_depth = self.branch_root / "da3_large11"
        self.raw = self.da3_depth / "raw"
        self.calibrated = self.da3_depth / "depth-sparse-calibrated"
        self.optimized = self.da3_depth / "depth-crossview"
        self.canonical = self.branch_root / "da3_openmvs_input"
        self.staging = self.branch_root / "da3_openmvs"
        self.stop_after = stop_after
        self.camera_hash: str | None = None
        identity = self.make_identity(baseline, paths_path) if not dry_run else {"scene": scene, "plan_only": True}
        self.journal = RunJournal(self.work, self.outputs, self.logs, identity, resume, dry_run)

    def validate_offline_config(self) -> None:
        cfg = self.offline
        for key in ("pipeline_config", "da3_python", "model", "source_dir", "model_source_id"):
            if not isinstance(cfg.get(key), str) or not cfg[key].strip():
                raise ValueError(f"Missing nonempty offline setting: {key}")
        for key in ("batch_size", "process_res", "output_max_size", "openmvs_threads"):
            if type(cfg.get(key)) is not int or cfg[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if cfg["batch_size"] < 3:
            raise ValueError("DA3 offline batches require at least three views")
        if not 0 <= float(cfg.get("conf_percentile", 0)) < 100:
            raise ValueError("conf_percentile must be in [0, 100)")
        if cfg.get("device") not in {"cuda", "cpu"}:
            raise ValueError("device must be cuda or cpu")
        scale = cfg.get("scale_calibration", {})
        if scale.get("mode") not in {"image", "group"} or int(scale.get("minimum_points", 0)) < 1:
            raise ValueError("scale_calibration requires image/group mode and positive minimum_points")
        cross = cfg.get("cross_view", {})
        for key in ("neighbors", "minimum_support", "edge_minimum_support", "minimum_component_area_pixels"):
            if type(cross.get(key)) is not int or cross[key] < 1:
                raise ValueError(f"cross_view.{key} must be a positive integer")
        for key in ("edge_relative_gradient", "relative_depth_threshold", "reprojection_threshold_pixels",
                    "normal_angle_threshold_degrees"):
            value = float(cross.get(key, -1))
            if not 0 <= value < float("inf"):
                raise ValueError(f"cross_view.{key} must be finite and nonnegative")

    def make_identity(self, baseline: Path, paths_path: Path) -> dict:
        return {"schema": SCHEMA, "scene": self.scene, "label": LABEL,
                "images_source": str(self.images), "images": image_records(self.images),
                "offline_config": self.offline, "offline_config_sha256": sha256(self.offline_config_path),
                "baseline_config_sha256": sha256(baseline), "paths_config_sha256": sha256(paths_path),
                "model_directory": str(self.model), "model_files": model_records(self.model),
                "source_directory": str(self.source_dir), "source_files": source_records(self.source_dir),
                "scripts": {name: file_record(self.script(name)) for name in IDENTITY_SCRIPTS},
                "runtimes": {str(path): file_record(path) for path in
                             (self.map_python, self.da3_python, self.exe("InterfaceCOLMAP.exe"),
                              self.exe("DensifyPointCloud.exe"), self.exe("ReconstructMesh.exe"), self.texturemesh)}}

    def artifacts_for(self, name: str, marker: Path) -> list[Path]:
        if name == "00-prepare-input":
            return [self.input]
        if name == "01-colmap":
            return [marker, self.shared / "colmap/mapper/0", self.shared / "colmap/refined_text"]
        if name == "03-prepare-openmvs-input":
            return [self.shared / "openmvs_input"]
        if name == "11-c-densify":
            dmaps = sorted(self.c_openmvs.glob("depth*.dmap"))
            if not dmaps:
                raise FileNotFoundError("C produced no camera-consistent DMAP templates")
            return [marker, *dmaps]
        roots = {"40-da3-inference": self.raw, "41-da3-sparse-calibration": self.calibrated,
                 "42-da3-crossview": self.optimized, "43-da3-export-dmap": self.canonical,
                 "46-da3-normalize": self.outputs / LABEL}
        if name in roots:
            return [roots[name]]
        if name == "46-da3-texture":
            return [marker, self.staging / "scene_textured_final.mtl",
                    self.staging / "scene_textured_final_material_00_map_Kd.jpg"]
        return [marker]

    def step(self, name: str, command: list[Path | str], marker: Path | None = None) -> None:
        if marker is None:
            raise ValueError("Every offline stage must declare an artifact marker")
        self.journal.step(name, command, marker, lambda: self.artifacts_for(name, marker),
                          lambda: Pipeline.step(self, name, command, None), self.camera_hash)

    def da3_branch(self, cameras: Path, width: int, height: int) -> None:
        cfg = self.offline
        self.step("40-da3-inference", [self.da3_python, self.script("run_depthanything3_batched.py"),
                  "--images", self.input / "images", "--cameras", cameras, "--output", self.raw,
                  "--model", self.model, "--source-dir", self.source_dir,
                  "--model-source-id", cfg["model_source_id"], "--batch-size", str(cfg["batch_size"]),
                  "--process-res", str(cfg["process_res"]), "--output-max-size", str(cfg["output_max_size"]),
                  "--conf-percentile", str(cfg["conf_percentile"]), "--device", cfg["device"]],
                  self.raw / "prediction_manifest.json")
        if self.stop_after == "raw":
            return
        scale = cfg["scale_calibration"]
        self.step("41-da3-sparse-calibration", [self.map_python, self.script("calibrate_depths_to_colmap_sparse.py"),
                  "--depth", self.raw / "depth", "--reconstruction", self.shared / "colmap/mapper/0",
                  "--output", self.calibrated, "--manifest", self.raw / "prediction_manifest.json",
                  "--source-width", str(width), "--source-height", str(height), "--scale-mode", scale["mode"],
                  "--minimum-points", str(scale["minimum_points"])],
                  self.calibrated / "sparse_calibration_manifest.json")
        if self.stop_after == "scale":
            return
        cross = cfg["cross_view"]
        command = [self.map_python, self.script("optimize_multiview_depths.py"), "--depth", self.calibrated,
                   "--cameras", cameras, "--manifest", self.raw / "prediction_manifest.json",
                   "--output", self.optimized, "--source-width", str(width), "--source-height", str(height)]
        for key, flag in (("neighbors", "--neighbors"), ("minimum_support", "--min-support"),
                          ("edge_minimum_support", "--edge-min-support"),
                          ("edge_relative_gradient", "--edge-relative-gradient"),
                          ("relative_depth_threshold", "--relative-depth-threshold"),
                          ("reprojection_threshold_pixels", "--reprojection-threshold"),
                          ("normal_angle_threshold_degrees", "--normal-angle-threshold"),
                          ("minimum_component_area_pixels", "--min-component-area")):
            command.extend([flag, str(cross[key])])
        self.step("42-da3-crossview", command, self.optimized / "consistency_manifest.json")
        if self.stop_after == "crossview":
            return
        self.prepare_external_handoff("da3", "43", self.optimized, self.canonical, self.staging)
        if self.stop_after == "handoff":
            return
        threads = int(cfg["openmvs_threads"])
        self.external_fusion("44-da3", self.staging, threads)
        self.verify_external_handoff("da3", "44a", self.staging)
        self.reconstruct("45-da3", self.staging, threads)
        if self.stop_after == "mesh":
            return
        self.texture("46-da3", self.staging, LABEL)
        self.step("90-da3-validate", [self.map_python, self.script("validate_outputs.py"),
                  "--outputs", self.outputs, "--branches", LABEL, "--report", self.outputs / "validation.json"],
                  self.outputs / "validation.json")

    def run_offline(self) -> dict:
        self.journal.initialize()
        lock = self.journal.directory / "active.lock"
        acquired = False
        if not self.dry_run:
            # An abandoned lock requires inspection, never automatic process killing.
            with lock.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps({"pid": os.getpid(), "started_at_utc": utc_now()}))
            acquired = True
        status = "failed"
        try:
            if not self.dry_run:
                self.journal.bind("tool-environment", environment_snapshot(self.map_python))
            width, height = self.prepare()
            if self.stop_after == "prepare":
                status = "stopped_after_prepare"
            else:
                cameras = self.cameras()
                if not self.dry_run:
                    self.camera_hash = sha256(cameras)
                    self.journal.bind("cameras", {"npz": file_record(cameras),
                                                "sparse": tree_records(self.shared / "colmap/mapper/0"),
                                                "refined_text": tree_records(self.shared / "colmap/refined_text")})
                if self.stop_after == "cameras":
                    status = "stopped_after_cameras"
                else:
                    self.c_geometry()
                    if self.stop_after != "templates":
                        if not self.dry_run:
                            self.journal.bind("da3-environment", environment_snapshot(self.da3_python))
                        self.da3_branch(cameras, width, height)
                    status = "structural_complete" if self.stop_after == "complete" else f"stopped_after_{self.stop_after}"
            result = {"schema": SCHEMA, "scene": self.scene, "label": LABEL, "status": status,
                      "completed_at_utc": utc_now(), "run_fingerprint": self.journal.fingerprint,
                      "camera_sha256": self.camera_hash, "geometry_quality_accepted": False,
                      "dry_run": self.dry_run, "output": str(self.outputs / LABEL)}
            if not self.dry_run:
                atomic_json(self.journal.directory / "terminal.json", result)
                if status == "structural_complete":
                    atomic_json(self.outputs / "da3-offline-receipt.json", result)
            return result
        except Exception as error:
            if not self.dry_run:
                atomic_json(self.journal.directory / "terminal.json",
                            {"schema": SCHEMA, "scene": self.scene, "status": "failed",
                             "failed_at_utc": utc_now(), "error": str(error),
                             "run_fingerprint": self.journal.fingerprint, "geometry_quality_accepted": False})
            raise
        finally:
            if acquired:
                lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/da3-offline.example.json")
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.local.json")
    parser.add_argument("--da3-python", type=Path)
    parser.add_argument("--resume", action="store_true")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--execute", action="store_true", help="Actually run the new Scene")
    execution.add_argument("--dry-run", action="store_true", help="Print commands without creating the Scene (default)")
    parser.add_argument("--stop-after", choices=("prepare", "cameras", "templates", "raw", "scale", "crossview", "handoff", "mesh", "complete"), default="complete")
    args = parser.parse_args()
    pipeline = DA3OfflinePipeline(args.scene, args.images, args.config, args.paths,
                                 da3_python=args.da3_python, resume=args.resume,
                                 dry_run=not args.execute, stop_after=args.stop_after)
    print(json.dumps(pipeline.run_offline(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
