"""Offline, pose-conditioned DA3 inference for a separate Re3D Scene.

No dependencies or entrypoints from MapAnything/A-v4 are imported. Completion is
published only as the final prediction_manifest.json after all groups succeed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

from da3_adapter import (
    ADAPTER_VERSION,
    c2w_to_w2c,
    camera_group_geometry,
    canonical_grid,
    map_prediction_to_canonical,
    measure_applied_depth_scale,
    nearest_groups,
    sha256_file,
    validate_intrinsics,
    write_json,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local checkpoint directory; remote model IDs are rejected")
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parents[1] / "vendor" / "depth-anything-3")
    parser.add_argument("--model-source-id", default="depth-anything/DA3-LARGE-1.1", help="Provenance label only; never passed to the loader")
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--output-max-size", type=int, default=504)
    parser.add_argument("--conf-percentile", type=float, default=0.0)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--use-ray-pose", action="store_true")
    return parser


def checkpoint_inventory(model_dir: Path) -> list[dict]:
    model_dir = model_dir.resolve(strict=True)
    required = [model_dir / "config.json", model_dir / "model.safetensors"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Local checkpoint requires {path}")
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in required
    ]


def source_provenance(source: Path) -> dict:
    api = source / "src" / "depth_anything_3" / "api.py"
    if not api.is_file():
        raise FileNotFoundError(f"Missing DA3 source API: {api}")
    result = subprocess.run(
        ["git", "-c", f"safe.directory={source.as_posix()}", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    status = subprocess.run(
        ["git", "-c", f"safe.directory={source.as_posix()}", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True, text=True, check=True,
    )
    if status.stdout.strip():
        raise RuntimeError("DA3 tracked source files are modified; preserve source identity before inference")
    return {"directory": str(source), "commit": result.stdout.strip(), "api_sha256": sha256_file(api), "tracked_source_clean": True}


def load_inputs(images: Path, cameras_path: Path) -> tuple[list[str], np.ndarray, np.ndarray, list[dict]]:
    with np.load(cameras_path, allow_pickle=False) as camera_data:
        names = [str(value) for value in camera_data["names"]]
        intrinsics = np.asarray(camera_data["intrinsics"], dtype=np.float64)
        poses = np.asarray(camera_data["camera_poses"], dtype=np.float64)
    if len(names) != len(set(names)) or len({Path(name).stem.casefold() for name in names}) != len(names):
        raise ValueError("Image names and stems must be unique")
    if intrinsics.shape != (len(names), 3, 3) or poses.shape != (len(names), 4, 4):
        raise ValueError("Camera array dimensions must match names")
    c2w_to_w2c(poses)
    entries = []
    for name, k in zip(names, intrinsics):
        validate_intrinsics(k)
        relative = Path(name)
        path = (images / relative).resolve(strict=True)
        if relative.is_absolute() or not path.is_relative_to(images):
            raise ValueError(f"Image name escapes the input directory: {name}")
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(274, 1) not in (1, None):
                raise ValueError(f"Image {name} has an EXIF orientation; use explicit upright canonical input")
        entries.append({"name": name, "path": str(path), "source_hw": [height, width], "sha256": sha256_file(path)})
    return names, intrinsics, poses, entries


def aligned_extrinsics_match(actual: np.ndarray, expected: np.ndarray) -> None:
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape[-2:] == (4, 4):
        actual = actual[:, :3, :]
    if actual.shape != expected[:, :3, :].shape or not np.allclose(actual, expected[:, :3, :], rtol=1e-5, atol=1e-5):
        raise ValueError("DA3 did not preserve the provided world-to-camera poses")


def run(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"DA3 inference needs a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "re3d-da3-inference-v1", "adapter_version": ADAPTER_VERSION,
        "status": "running", "started_at": utc_now(), "groups": [], "images_written": 0,
        "depth_convention": "camera_z", "input_camera_convention": "camera_to_world",
        "model_camera_convention": "opencv_world_to_camera", "output": str(output),
        "cross_group_scale_reuse": False, "automatic_retry": False,
    }
    torch = None
    try:
        if args.batch_size < 3 or args.process_res < 14 or args.output_max_size < 1 or not 0 <= args.conf_percentile < 100:
            raise ValueError("Invalid batch size, process resolution, output size, or confidence percentile")
        images = args.images.resolve(strict=True)
        cameras_path = args.cameras.resolve(strict=True)
        model_dir = args.model.resolve(strict=True)
        source = args.source_dir.resolve(strict=True)
        if not images.is_dir() or not model_dir.is_dir():
            raise ValueError("Images and model must be local directories")
        report["source"] = source_provenance(source)
        report["checkpoint"] = {"source_id": args.model_source_id, "local_only": True, "files": checkpoint_inventory(model_dir)}
        names, intrinsics, poses, image_entries = load_inputs(images, cameras_path)
        groups = nearest_groups(poses, args.batch_size)
        world_to_camera = c2w_to_w2c(poses)
        report["inputs"] = {"images": image_entries, "cameras": str(cameras_path), "cameras_sha256": sha256_file(cameras_path)}
        report["parameters"] = {
            "batch_size": args.batch_size, "process_res": args.process_res,
            "process_res_method": "upper_bound_resize", "output_max_size": args.output_max_size,
            "confidence_percentile": args.conf_percentile, "device": args.device,
            "align_to_input_ext_scale": True, "use_ray_pose": args.use_ray_pose,
            "infer_gs": False, "ref_view_strategy": "saddle_balanced",
        }
        write_json(output / "inference_report.json", report)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        sys.path.insert(0, str(source / "src"))
        torch = importlib.import_module("torch")
        da3_api = importlib.import_module("depth_anything_3.api")
        imported_api = Path(da3_api.__file__).resolve()
        if not imported_api.is_relative_to(source):
            raise RuntimeError(f"DA3 import resolved outside the declared source: {imported_api}")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable; no CPU fallback was attempted")
        report["runtime"] = {"python": sys.version, "python_executable": sys.executable, "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "imported_api": str(imported_api)}
        if args.device == "cuda":
            report["runtime"]["gpu"] = torch.cuda.get_device_name(0)
        load_start = time.perf_counter()
        # Only the resolved local directory reaches Hugging Face's loader.
        model = da3_api.DepthAnything3.from_pretrained(str(model_dir), local_files_only=True).to(args.device).eval()
        if args.device == "cuda":
            torch.cuda.synchronize()
        report["model_load_seconds"] = time.perf_counter() - load_start
        depth_dir, raw_dir = output / "depth", output / "raw_model"
        depth_dir.mkdir()
        raw_dir.mkdir()
        manifest = []
        captured = {}

        def capture_raw(_module, _inputs, model_output):
            # Capture before the official API divides depth by its fitted scale.
            # No upstream source or API behavior is changed by this read-only hook.
            for key in ("depth", "depth_conf", "extrinsics", "intrinsics"):
                value = model_output.get(key)
                if value is None:
                    raise ValueError(f"DA3 raw output is missing {key}")
                captured[key] = value.detach().float().cpu().numpy().copy()[0]

        hook = model.model.register_forward_hook(capture_raw)
        try:
            for group_index, (core, context) in enumerate(groups):
                indices = core + context
                entry = {"batch": group_index, "status": "running", "core": [names[i] for i in core], "context": [names[i] for i in context], "input_geometry": camera_group_geometry(poses[indices])}
                report["groups"].append(entry)
                write_json(output / "inference_report.json", report)
                captured.clear()
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                group_start = time.perf_counter()
                prediction = model.inference(
                    image=[str(images / names[i]) for i in indices],
                    extrinsics=world_to_camera[indices].astype(np.float32),
                    intrinsics=intrinsics[indices].astype(np.float32),
                    align_to_input_ext_scale=True,
                    infer_gs=False, use_ray_pose=args.use_ray_pose,
                    ref_view_strategy="saddle_balanced", process_res=args.process_res,
                    process_res_method="upper_bound_resize", export_dir=None,
                )
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    entry["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                    entry["gpu_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
                entry["inference_seconds"] = time.perf_counter() - group_start
                aligned_extrinsics_match(prediction.extrinsics, world_to_camera[indices])
                aligned_depth = np.asarray(prediction.depth, dtype=np.float32)
                raw_depth = np.asarray(captured["depth"], dtype=np.float32)
                if raw_depth.ndim == 4 and raw_depth.shape[-1] == 1:
                    raw_depth = raw_depth[..., 0]
                entry.update(measure_applied_depth_scale(raw_depth, aligned_depth))
                raw_poses = np.asarray(captured["extrinsics"], dtype=np.float64)
                if raw_poses.shape[-2:] == (3, 4):
                    homogeneous = np.repeat(np.eye(4)[None], len(indices), axis=0)
                    homogeneous[:, :3, :] = raw_poses
                    raw_poses = homogeneous
                entry["raw_predicted_geometry"] = camera_group_geometry(np.linalg.inv(raw_poses))
                if aligned_depth.ndim != 3 or aligned_depth.shape[0] != len(indices):
                    raise ValueError("DA3 returned an unexpected view/depth shape")
                conf = np.asarray(prediction.conf, dtype=np.float32)
                pred_k = np.asarray(prediction.intrinsics, dtype=np.float64)
                if conf.shape != aligned_depth.shape or pred_k.shape != (len(indices), 3, 3):
                    raise ValueError("DA3 returned mismatched confidence/intrinsics")
                raw_path = raw_dir / f"batch_{group_index:04d}.npz"
                np.savez_compressed(raw_path, names=np.asarray([names[i] for i in indices]), depth_before_input_alignment=raw_depth, depth_aligned=aligned_depth, raw_confidence=conf, raw_extrinsics=captured["extrinsics"], raw_intrinsics=captured["intrinsics"], aligned_extrinsics=np.asarray(prediction.extrinsics), processed_intrinsics=pred_k, input_w2c=world_to_camera[indices], input_intrinsics=intrinsics[indices])
                entry["raw_prediction_file"] = {"path": str(raw_path), "sha256": sha256_file(raw_path)}
                for local_index, global_index in enumerate(core):
                    name, path = names[global_index], images / names[global_index]
                    with Image.open(path) as image:
                        source_hw = (image.height, image.width)
                        alpha = np.asarray(image.getchannel("A")) if "A" in image.getbands() else None
                        rgb_image = image.convert("RGB")
                    target_hw = canonical_grid(source_hw, args.output_max_size)
                    sky = None if prediction.sky is None else prediction.sky[local_index]
                    mapped, mask, raw_conf, weights, mapping = map_prediction_to_canonical(
                        aligned_depth[local_index], conf[local_index], pred_k[local_index],
                        intrinsics[global_index], source_hw, target_hw,
                        source_alpha=alpha, sky=sky, confidence_percentile=args.conf_percentile,
                    )
                    if not mask.any():
                        raise ValueError(f"{name}: mapping has no valid depth pixels")
                    stem = Path(name).stem
                    files = {}
                    for suffix, values in (("depth", mapped), ("mask", mask), ("rawconf", raw_conf), ("confidence", weights)):
                        file_path = depth_dir / f"{stem}_{suffix}.npy"
                        np.save(file_path, values, allow_pickle=False)
                        files[suffix] = {"path": str(file_path), "sha256": sha256_file(file_path)}
                    rgb_path = depth_dir / f"{stem}_rgb.png"
                    rgb_image.resize((target_hw[1], target_hw[0]), Image.Resampling.LANCZOS).save(rgb_path)
                    files["rgb"] = {"path": str(rgb_path), "sha256": sha256_file(rgb_path)}
                    manifest.append({
                        "name": name, "batch": group_index, "model": args.model_source_id,
                        "depth_convention": "camera_z", "scale_to_colmap": entry["scale_to_colmap"],
                        "scale_already_applied": True, "coordinate_system": "input_colmap",
                        "confidence_semantics": "within_image_raw_confidence_midrank_weight_not_probability",
                        "files": files, **mapping,
                    })
                    report["images_written"] += 1
                entry["status"] = "completed"
                entry["total_group_seconds"] = time.perf_counter() - group_start
                write_json(output / "inference_report.json", report)
                print(json.dumps({"batch": group_index, "core_images": len(core), "context_images": len(context), "scale_to_colmap_already_applied": entry["scale_to_colmap"], "inference_seconds": entry["inference_seconds"]}), flush=True)
                del prediction
                captured.clear()
        finally:
            hook.remove()
        by_name = {entry["name"]: entry for entry in manifest}
        if set(by_name) != set(names) or len(manifest) != len(names):
            raise RuntimeError("Complete input coverage was not produced")
        manifest = [by_name[name] for name in names]
        provenance = {
            "schema": "re3d-da3-depth-provenance-v1", "adapter_version": ADAPTER_VERSION,
            "checkpoint": report["checkpoint"], "source": report["source"], "inputs": report["inputs"],
            "parameters": report["parameters"], "depth_convention": "camera_z",
            "scale_reference": "provided COLMAP camera trajectory, not guaranteed physical meters",
            "group_scales_already_applied": [{"batch": g["batch"], "scale_to_colmap": g["scale_to_colmap"]} for g in report["groups"]],
            "confidence_semantics": "within_image_raw_confidence_midrank_weight_not_probability",
            "full_source_field_of_view": True, "invalid_or_cropped_pixels": "zero depth and false mask",
            "inference_report": str(output / "inference_report.json"),
        }
        write_json(output / "depth_provenance.json", provenance)
        report.update(status="completed", finished_at=utc_now(), elapsed_seconds=time.perf_counter() - start, images=len(names), group_count=len(groups))
        write_json(output / "inference_report.json", report)
        # This is the sole completion manifest; no partial result publishes it.
        write_json(output / "prediction_manifest.json", manifest)
        return report
    except BaseException as error:
        report.update(status="failed", finished_at=utc_now(), elapsed_seconds=time.perf_counter() - start, error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        if report["groups"] and report["groups"][-1]["status"] == "running":
            report["groups"][-1]["status"] = "failed"
        if torch is not None and args.device == "cuda" and torch.cuda.is_available():
            try:
                report["failure_gpu_allocated_bytes"] = int(torch.cuda.memory_allocated())
                report["failure_gpu_reserved_bytes"] = int(torch.cuda.memory_reserved())
            except Exception:
                pass
        report["out_of_memory"] = isinstance(error, MemoryError) or "out of memory" in str(error).lower()
        write_json(output / "inference_report.json", report)
        raise


def main() -> None:
    result = run(build_parser().parse_args())
    print(json.dumps({"status": result["status"], "images": result["images"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
