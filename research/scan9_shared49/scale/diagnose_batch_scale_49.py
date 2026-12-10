"""CPU-only fixed-pair diagnostics for the complete 49-view scan9 experiment.

Native batch scales depend on input normalization. Their variation is not by
itself scale drift. The main diagnostics use already aligned delivered depths,
both before and after sparse scale calibration, before consistency filtering.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image


NAMES = [f"{index:08d}.jpg" for index in range(49)]
SOURCE_HW = (1200, 1600)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def statistics(values) -> dict | None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {"count": int(len(values)), "minimum": float(values.min()), "mean": float(values.mean()), "median": float(np.median(values)), "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)), "maximum": float(values.max())}


def fixed_source_pixels(source_hw=SOURCE_HW, step=32) -> np.ndarray:
    if step < 1 or min(source_hw) < 1:
        raise ValueError("Invalid fixed sampling grid")
    y, x = np.meshgrid(np.arange(step / 2, source_hw[0], step), np.arange(step / 2, source_hw[1], step), indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()]).astype(np.float64)


def fixed_camera_pairs(poses: np.ndarray, neighbors: int) -> list[dict]:
    if neighbors < 1 or neighbors >= len(poses):
        raise ValueError("neighbors must lie between 1 and N-1")
    centers = poses[:, :3, 3]
    pairs = []
    for target in range(len(poses)):
        distance = np.linalg.norm(centers - centers[target], axis=1)
        others = sorted((index for index in range(len(poses)) if index != target), key=lambda index: (float(distance[index]), index))[:neighbors]
        for neighbor in others:
            optical_dot = np.clip(np.dot(poses[target, :3, 2], poses[neighbor, :3, 2]), -1, 1)
            pairs.append({"target": target, "neighbor": neighbor, "baseline_colmap_units": float(distance[neighbor]), "optical_axis_angle_degrees": float(np.degrees(np.arccos(optical_dot)))})
    boundaries = np.percentile([pair["baseline_colmap_units"] for pair in pairs], [25, 50, 75])
    for pair in pairs:
        pair["baseline_quartile"] = int(np.searchsorted(boundaries, pair["baseline_colmap_units"], side="right") + 1)
    return pairs


def sample_masked(values: np.ndarray, mask: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.ndim != 2 or mask.shape != values.shape:
        raise ValueError("Sample values/mask must have matching HxW grids")
    valid = mask.astype(bool) & np.isfinite(values) & (values > 0)
    maps = [xy[:, axis].astype(np.float32).reshape(-1, 1) for axis in (0, 1)]
    support = cv2.remap(valid.astype(np.float32), *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1)
    numerator = cv2.remap(np.where(valid, values, 0).astype(np.float32), *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1)
    in_bounds = (xy[:, 0] >= 0) & (xy[:, 0] <= values.shape[1] - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= values.shape[0] - 1)
    accepted = in_bounds & (support >= 1 - 1e-5)
    return np.where(accepted, numerator / np.maximum(support, 1e-6), 0).astype(np.float64), accepted


def source_to_delivered_grid(xy: np.ndarray, depth_hw: tuple[int, int], source_hw=SOURCE_HW) -> np.ndarray:
    # This is the delivered branch convention used by the existing backend.
    # In particular, do not silently correct the historical A loader crop here.
    return xy * [depth_hw[1] / source_hw[1], depth_hw[0] / source_hw[0]]


def pair_observations(target_depth, target_mask, neighbor_depth, neighbor_mask, k_target, k_neighbor, pose_target, pose_neighbor, pixels, *, source_hw=SOURCE_HW, relative_threshold=0.04, pixel_threshold=2.0) -> dict:
    z_target, target_valid = sample_masked(target_depth, target_mask, source_to_delivered_grid(pixels, target_depth.shape, source_hw))
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(k_target).T
    target_points = rays * z_target[:, None]
    world_points = target_points @ pose_target[:3, :3].T + pose_target[:3, 3]
    neighbor_w2c = np.linalg.inv(pose_neighbor)
    neighbor_points = world_points @ neighbor_w2c[:3, :3].T + neighbor_w2c[:3, 3]
    projected = neighbor_points @ k_neighbor.T
    positive_z = neighbor_points[:, 2] > 1e-8
    safe_z = np.where(positive_z, projected[:, 2], 1.0)
    neighbor_xy = projected[:, :2] / safe_z[:, None]
    in_view = positive_z & (neighbor_xy[:, 0] >= 0) & (neighbor_xy[:, 0] <= source_hw[1] - 1) & (neighbor_xy[:, 1] >= 0) & (neighbor_xy[:, 1] <= source_hw[0] - 1)
    z_neighbor, neighbor_valid = sample_masked(neighbor_depth, neighbor_mask, source_to_delivered_grid(neighbor_xy, neighbor_depth.shape, source_hw))
    observable = target_valid & in_view & neighbor_valid
    relative_error = np.abs(z_neighbor - neighbor_points[:, 2]) / np.maximum(np.maximum(z_neighbor, neighbor_points[:, 2]), 1e-8)
    log_depth_ratio = np.log(np.maximum(z_neighbor, 1e-8) / np.maximum(neighbor_points[:, 2], 1e-8))
    neighbor_rays = np.column_stack([neighbor_xy, np.ones(len(pixels))]) @ np.linalg.inv(k_neighbor).T
    observed_world = (neighbor_rays * z_neighbor[:, None]) @ pose_neighbor[:3, :3].T + pose_neighbor[:3, 3]
    target_w2c = np.linalg.inv(pose_target)
    back_target = observed_world @ target_w2c[:3, :3].T + target_w2c[:3, 3]
    back_projected = back_target @ k_target.T
    back_positive = back_target[:, 2] > 1e-8
    back_xy = back_projected[:, :2] / np.where(back_positive, back_projected[:, 2], 1.0)[:, None]
    cycle_error = np.linalg.norm(back_xy - pixels, axis=1)
    supported = observable & back_positive & (relative_error <= relative_threshold) & (cycle_error <= pixel_threshold)
    return {
        "fixed_samples": len(pixels), "target_valid": target_valid, "in_view": in_view,
        "observable": observable, "supported": supported,
        "relative_error": relative_error, "pixel_cycle_error": cycle_error,
        "log_depth_ratio": log_depth_ratio,
        "occlusion_candidate": observable & (z_neighbor < neighbor_points[:, 2] * (1 - relative_threshold)),
        "front_mismatch_candidate": observable & (z_neighbor > neighbor_points[:, 2] * (1 + relative_threshold)),
    }


def summarize_observations(observations: list[dict]) -> dict:
    total = sum(item["fixed_samples"] for item in observations)
    target = sum(int(item["target_valid"].sum()) for item in observations)
    observable = sum(int(item["observable"].sum()) for item in observations)
    supported = sum(int(item["supported"].sum()) for item in observations)
    relative = [item["relative_error"][item["observable"]] for item in observations]
    cycle = [item["pixel_cycle_error"][item["observable"]] for item in observations]
    logs = [item["log_depth_ratio"][item["observable"]] for item in observations]
    return {
        "pairs": len(observations), "fixed_source_samples": total, "target_valid_samples": target,
        "observable_samples_before_consistency_filter": observable, "supported_samples": supported,
        "projected_in_view_target_valid_samples": sum(int((item["target_valid"] & item["in_view"]).sum()) for item in observations),
        "target_valid_projected_outside_or_behind": sum(int((item["target_valid"] & ~item["in_view"]).sum()) for item in observations),
        "target_valid_in_view_but_neighbor_invalid": sum(int((item["target_valid"] & item["in_view"] & ~item["observable"]).sum()) for item in observations),
        "target_valid_fraction_of_fixed_samples": target / total if total else None,
        "observable_fraction_of_fixed_samples": observable / total if total else None,
        "support_fraction_of_fixed_samples": supported / total if total else None,
        "support_fraction_of_target_valid": supported / target if target else None,
        "support_fraction_of_observable": supported / observable if observable else None,
        "relative_depth_error_all_observable_unfiltered": statistics(np.concatenate(relative)) if relative else None,
        "pixel_cycle_error_all_observable_unfiltered": statistics(np.concatenate(cycle)) if cycle else None,
        "signed_log_neighbor_over_projected_depth_all_observable": statistics(np.concatenate(logs)) if logs else None,
        "absolute_log_neighbor_over_projected_depth_all_observable": statistics(np.abs(np.concatenate(logs))) if logs else None,
        "occlusion_candidate_samples_not_dropped": sum(int(item["occlusion_candidate"].sum()) for item in observations),
        "front_mismatch_candidate_samples_not_dropped": sum(int(item["front_mismatch_candidate"].sum()) for item in observations),
    }


def input_normalization_factor(c2w: np.ndarray) -> float:
    distance = np.linalg.norm(c2w[:, :3, 3] - c2w[0, :3, 3], axis=1)
    # torch.median returns the lower middle value for an even-sized set.
    return max(0.1, float(np.sort(distance)[(len(distance) - 1) // 2]))


def sim3_pose_residual(raw_w2c: np.ndarray, input_c2w: np.ndarray) -> dict:
    raw_w2c = np.asarray(raw_w2c, dtype=np.float64)
    if raw_w2c.shape[-2:] == (3, 4):
        homogeneous = np.repeat(np.eye(4)[None], len(raw_w2c), axis=0)
        homogeneous[:, :3, :] = raw_w2c
        raw_w2c = homogeneous
    predicted = np.linalg.inv(raw_w2c)
    source, target = predicted[:, :3, 3], input_c2w[:, :3, 3]
    x, y = source - source.mean(axis=0), target - target.mean(axis=0)
    denominator = float(np.mean(np.sum(x * x, axis=1)))
    if denominator <= 1e-16:
        return {"status": "degenerate_raw_camera_centers"}
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / denominator)
    translation = target.mean(axis=0) - scale * (rotation @ source.mean(axis=0))
    aligned = scale * (source @ rotation.T) + translation
    residual = np.linalg.norm(aligned - target, axis=1)
    rotation_aligned = np.einsum("ij,njk->nik", rotation, predicted[:, :3, :3])
    difference = np.einsum("nji,njk->nik", input_c2w[:, :3, :3], rotation_aligned)
    angles = np.degrees(np.arccos(np.clip((np.trace(difference, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    extent = float(np.sqrt(np.mean(np.sum(y * y, axis=1))))
    return {"status": "fitted_all_camera_centers", "raw_to_input_fit_scale": scale, "center_residual_colmap_units": statistics(residual), "center_residual_relative_to_input_center_rms_extent": statistics(residual / max(extent, 1e-12)), "rotation_residual_degrees": statistics(angles), "interpretation": "internal camera consistency after an all-pose Sim3 diagnostic fit; not the official RANSAC fit and not independent geometric ground truth"}


@dataclass
class Stage:
    depth: list[np.ndarray]
    mask: list[np.ndarray]
    directory: Path


def read_stage(directory: Path, names: list[str]) -> Stage:
    depths, masks = [], []
    for name in names:
        stem = Path(name).stem
        depth = np.load(directory / f"{stem}_depth.npy", allow_pickle=False).astype(np.float32)
        mask = np.load(directory / f"{stem}_mask.npy", allow_pickle=False).astype(bool)
        if depth.ndim != 2 or mask.shape != depth.shape:
            raise ValueError(f"Invalid delivered grid for {name}")
        if np.any(mask & (~np.isfinite(depth) | (depth <= 0))):
            raise ValueError(f"Mask includes nonpositive/nonfinite depth for {name}")
        depths.append(depth)
        masks.append(mask)
    return Stage(depths, masks, directory)


def verify_calibration_only(raw: Stage, calibrated: Stage, factors: list[float]) -> dict:
    if len(raw.depth) != len(calibrated.depth) or len(raw.depth) != len(factors):
        raise ValueError("Raw/calibrated image counts and calibration factor counts differ")
    maximum = 0.0
    for index, (before, after, before_mask, after_mask, factor) in enumerate(zip(raw.depth, calibrated.depth, raw.mask, calibrated.mask, factors)):
        if before.shape != after.shape or not np.array_equal(before_mask, after_mask):
            raise ValueError(f"Calibration changed grid or mask for image {index}; filtered inputs cannot replace calibrated inputs")
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"Nonpositive or nonfinite calibration factor for image {index}")
        if before_mask.any():
            residual = np.abs(after[before_mask] / (before[before_mask] * factor) - 1)
            maximum = max(maximum, float(residual.max()))
    if maximum > 1e-4:
        raise ValueError(f"Calibrated depths are not raw depths times recorded per-image factors: maximum relative residual={maximum}")
    return {"mask_unchanged": True, "grid_unchanged": True, "depth_is_only_recorded_factor_times_raw": True, "maximum_relative_depth_residual": maximum}


def verify_native_batch_scale(before: np.ndarray, after: np.ndarray, applied_scale: float) -> dict:
    if before.shape != after.shape or not np.isfinite(applied_scale) or applied_scale <= 0:
        raise ValueError("Invalid saved native batch scale or depth dimensions")
    valid = np.isfinite(before) & (before > 0) & np.isfinite(after) & (after > 0)
    if not valid.any():
        raise ValueError("No valid native depth samples to verify applied scale")
    residual = np.abs(after[valid] / (before[valid] * applied_scale) - 1)
    if residual.max() > 1e-4:
        raise ValueError("Saved raw batch does not match its already-applied scale")
    return {"scale_verified_from_saved_depths": True, "maximum_relative_residual": float(residual.max()), "valid_depth_samples": int(valid.sum())}


def duplicate_depth_comparison(core_depth, core_k, context_depth, context_k, source_k, pixels) -> dict:
    homogeneous = np.column_stack([pixels, np.ones(len(pixels))])
    def sample(depth, k):
        mapped = homogeneous @ (k @ np.linalg.inv(source_k)).T
        xy = mapped[:, :2] / mapped[:, 2:3]
        return sample_masked(depth, np.isfinite(depth) & (depth > 0), xy)
    core, valid_core = sample(core_depth, core_k)
    context, valid_context = sample(context_depth, context_k)
    valid = valid_core & valid_context
    ratio = context[valid] / core[valid]
    median = float(np.median(ratio)) if len(ratio) else None
    log_mad = float(np.median(np.abs(np.log(ratio) - np.median(np.log(ratio))))) if len(ratio) else None
    return {"fixed_source_samples": len(pixels), "core_and_context_valid_samples": int(valid.sum()), "context_over_core_depth_ratio": statistics(ratio), "log_ratio_mad": log_mad, "median_context_over_core_depth_ratio": median, "relative_depth_disagreement": statistics(np.abs(context[valid] - core[valid]) / np.maximum(context[valid], core[valid]))}


def da3_raw_batch_diagnostics(raw_root: Path, manifest: list[dict], names: list[str], poses: np.ndarray, intrinsics: np.ndarray, pixels: np.ndarray) -> dict:
    report_path = raw_root / "inference_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "completed":
        raise ValueError("DA3 inference report is not completed")
    name_to_index = {name: index for index, name in enumerate(names)}
    core_batch = {record["name"]: int(record["batch"]) for record in manifest}
    group_records, batches = [], {}
    files_seen = []
    for group in report["groups"]:
        batch = int(group["batch"])
        path = raw_root / "raw_model" / f"batch_{batch:04d}.npz"
        actual_hash = sha256(path)
        declared_hash = group.get("raw_prediction_file", {}).get("sha256")
        if declared_hash and declared_hash != actual_hash:
            raise ValueError(f"Raw batch hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        batch_names = [str(name) for name in arrays["names"]]
        expected = list(group["core"]) + list(group["context"])
        if batch_names != expected:
            raise ValueError(f"Raw batch order differs from inference report: {path}")
        indices = [name_to_index[name] for name in batch_names]
        scale_check = verify_native_batch_scale(arrays["depth_before_input_alignment"], arrays["depth_aligned"], float(group["scale_to_colmap"]))
        group_records.append({"batch": batch, "core": group["core"], "context": group["context"], "input_normalization_lower_median_camera_distance_clamped_min_point1": input_normalization_factor(poses[indices]), "actual_scale_to_colmap_already_applied": group["scale_to_colmap"], "scale_already_applied": group.get("scale_already_applied", True), "saved_batch_scale_validation": scale_check, "raw_predicted_pose_sim3_residual": sim3_pose_residual(arrays["raw_extrinsics"], poses[indices]), "raw_batch": {"path": str(path.resolve()), "sha256": actual_hash}})
        batches[batch] = (batch_names, arrays, group)
        files_seen.append(path.resolve())
    actual_files = sorted((raw_root / "raw_model").glob("batch_*.npz"))
    if {path.resolve() for path in actual_files} != set(files_seen):
        raise ValueError("DA3 raw batch set differs from the completed inference report")
    duplicates = []
    for batch, (batch_names, arrays, group) in batches.items():
        for name in group["context"]:
            original_batch = core_batch[name]
            if original_batch == batch:
                raise ValueError("Context view is also a core view of the same batch")
            core_names, core_arrays, original_group = batches[original_batch]
            original_index, context_index = core_names.index(name), batch_names.index(name)
            source_k = intrinsics[name_to_index[name]]
            aligned = duplicate_depth_comparison(core_arrays["depth_aligned"][original_index], core_arrays["processed_intrinsics"][original_index], arrays["depth_aligned"][context_index], arrays["processed_intrinsics"][context_index], source_k, pixels)
            native = duplicate_depth_comparison(core_arrays["depth_before_input_alignment"][original_index], core_arrays["processed_intrinsics"][original_index], arrays["depth_before_input_alignment"][context_index], arrays["processed_intrinsics"][context_index], source_k, pixels)
            duplicates.append({"name": name, "earlier_or_canonical_core_batch": original_batch, "context_batch": batch, "core_scale_to_colmap_already_applied": original_group["scale_to_colmap"], "context_scale_to_colmap_already_applied": group["scale_to_colmap"], "aligned_to_input_colmap": aligned, "native_unaligned_arbitrary_scale": native})
    return {"status": "available", "groups": group_records, "all_saved_raw_batches_read": len(files_seen), "context_duplicate_count": len(duplicates), "context_duplicates": duplicates, "scope_limitation": "Only tail-context repeated views are observed (expected five for 49/batch9); this local overlap does not test every cross-group boundary. Native scale differences depend on group normalization and are not themselves evidence of drift."}


def branch_diagnostics(label, raw_root, calibrated_root, filtered_root, names, intrinsics, poses, pixels, pairs, relative_threshold, pixel_threshold, joint_tags) -> dict:
    manifest_path = raw_root / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or [record["name"] for record in manifest] != names:
        raise ValueError(f"{label}: raw manifest does not match the frozen ordered 49 views")
    calibration_path = calibrated_root / "sparse_calibration_manifest.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    by_name = {record["name"]: record for record in calibration["records"]}
    if set(by_name) != set(names):
        raise ValueError(f"{label}: sparse calibration does not cover the frozen views")
    factors = [float(by_name[name]["applied_scale"]) for name in names]
    batches = [int(record["batch"]) for record in manifest]
    stages = {"raw_aligned_before_sparse_calibration": read_stage(raw_root / "depth", names), "sparse_calibrated_before_consistency_filter": read_stage(calibrated_root, names)}
    validation = verify_calibration_only(*stages.values(), factors)
    if filtered_root is not None:
        stages["consistency_filtered_supplementary"] = read_stage(filtered_root, names)
        for base, filtered in zip(stages["sparse_calibrated_before_consistency_filter"].depth, stages["consistency_filtered_supplementary"].depth):
            if base.shape != filtered.shape:
                raise ValueError("Filtered and calibrated diagnostic grids differ")
    result = {"label": label, "manifest": {"path": str(manifest_path.resolve()), "sha256": sha256(manifest_path)}, "sparse_calibration": {"path": str(calibration_path.resolve()), "sha256": sha256(calibration_path), "scale_mode": calibration.get("scale_mode"), "factor_statistics": statistics(factors)}, "raw_to_calibrated_validation": validation, "core_batch_membership": dict(zip(names, batches)), "per_image": [], "stages": {}}
    for index, name in enumerate(names):
        counts = {stage_name: int(stage.mask[index].sum()) for stage_name, stage in stages.items()}
        item = {"name": name, "batch": batches[index], "native_scale_to_colmap_already_applied": manifest[index].get("scale_to_colmap"), "sparse_calibration_factor_applied": factors[index], "valid_pixels_by_stage": counts}
        if filtered_root is not None:
            calibrated_mask = stages["sparse_calibrated_before_consistency_filter"].mask[index]
            filtered_mask = stages["consistency_filtered_supplementary"].mask[index]
            item["filtered_retention_of_calibrated_valid_pixels"] = float((calibrated_mask & filtered_mask).sum() / calibrated_mask.sum()) if calibrated_mask.any() else None
            item["filtered_pixels_outside_calibrated_valid_mask"] = int((filtered_mask & ~calibrated_mask).sum())
        result["per_image"].append(item)
    for stage_name, stage in stages.items():
        observations = {"same_core_batch": [], "cross_core_batch": []}
        joint_observations = {key: [] for key in ("within_A_within_DA3", "within_A_cross_DA3", "cross_A_within_DA3", "cross_A_cross_DA3")}
        stratified = {f"Q{quartile}_{category}": [] for quartile in range(1, 5) for category in observations}
        pair_records = []
        baselines = {"same_core_batch": [], "cross_core_batch": []}
        angles = {"same_core_batch": [], "cross_core_batch": []}
        for pair_index, pair in enumerate(pairs):
            target, neighbor = pair["target"], pair["neighbor"]
            category = "same_core_batch" if batches[target] == batches[neighbor] else "cross_core_batch"
            observed = pair_observations(stage.depth[target], stage.mask[target], stage.depth[neighbor], stage.mask[neighbor], intrinsics[target], intrinsics[neighbor], poses[target], poses[neighbor], pixels, relative_threshold=relative_threshold, pixel_threshold=pixel_threshold)
            observations[category].append(observed)
            joint_observations[joint_tags[pair_index]["joint_batch_category"]].append(observed)
            stratified[f"Q{pair['baseline_quartile']}_{category}"].append(observed)
            baselines[category].append(pair["baseline_colmap_units"])
            angles[category].append(pair["optical_axis_angle_degrees"])
            pair_records.append({"pair": pair_index, "target": names[target], "neighbor": names[neighbor], "category": category, "baseline_colmap_units": pair["baseline_colmap_units"], "optical_axis_angle_degrees": pair["optical_axis_angle_degrees"], "baseline_quartile": pair["baseline_quartile"], **joint_tags[pair_index], **summarize_observations([observed])})
        result["stages"][stage_name] = {"categories": {category: {**summarize_observations(items), "baseline_colmap_units": statistics(baselines[category]), "optical_axis_angle_degrees": statistics(angles[category])} for category, items in observations.items()}, "joint_A_DA3_batch_categories_same_pairs_for_both_branches": {category: summarize_observations(items) for category, items in joint_observations.items()}, "baseline_quartile_stratified": {category: summarize_observations(items) for category, items in stratified.items()}, "pairs": pair_records}
    if label == "DA3-Large-1.1":
        result["native_batches_and_context_duplicates"] = da3_raw_batch_diagnostics(raw_root, manifest, names, poses, intrinsics, pixels)
    else:
        result["native_batches_and_context_duplicates"] = {"status": "not_available", "reason": "Original A-v4 runner saves scaled core predictions only; context/raw camera predictions were not saved and the original runner was not modified. Missing diagnostics do not indicate poorer A quality."}
    return result


def make_protocol(args, names, poses, pairs, pixels) -> dict:
    photographs = []
    for name in names:
        path = args.images / name
        with Image.open(path) as image:
            if (image.height, image.width) != SOURCE_HW:
                raise ValueError("Expected 1600x1200 canonical scan9 source photographs")
        photographs.append({"name": name, "path": str(path.resolve()), "sha256": sha256(path)})
    return {
        "schema": "re3d-49-fixed-pair-scale-diagnostic-protocol-v1", "frozen_at": datetime.now(timezone.utc).isoformat(),
        "names": names, "cameras": {"path": str(args.cameras.resolve()), "sha256": sha256(args.cameras)}, "photographs": photographs,
        "fixed_directed_camera_pairs": pairs, "pair_selection": "nearest camera centers with stable index tie-break; selected from shared cameras only before reading branch predictions",
        "baseline_quartile_boundaries_colmap_units": np.percentile([pair["baseline_colmap_units"] for pair in pairs], [25, 50, 75]).tolist(),
        "joint_batch_categories": "Runtime manifests classify the same frozen pairs into within_A_within_DA3, within_A_cross_DA3, cross_A_within_DA3, cross_A_cross_DA3; both branches receive identical pairs in each joint category",
        "fixed_source_pixel_grid": {"source_hw": list(SOURCE_HW), "step": args.sample_step, "origin_xy": [args.sample_step / 2, args.sample_step / 2], "samples_per_target_per_pair": len(pixels)},
        "relative_depth_threshold": args.relative_depth_threshold, "pixel_cycle_threshold_original_pixels": args.pixel_cycle_threshold,
        "delivered_grid_mapping": "source pixel times delivered width/1600 and height/1200, matching existing backend; original A 522x392 to 518x392 loader crop approximation is deliberately retained, not corrected",
        "stage_policy": "raw aligned and sparse-calibrated before consistency filtering use the identical source pixels/pairs. Calibration must preserve grid/mask and equal raw times recorded per-image factor. Filtered stage is supplementary with explicit retention.",
        "planned_branch_inputs": {label: {key: str(value.resolve()) if value else None for key, value in inputs.items()} for label, inputs in {"A-v4": {"raw": args.a_raw, "calibrated": args.a_calibrated, "filtered": args.a_filtered}, "DA3-Large-1.1": {"raw": args.da3_raw, "calibrated": args.da3_calibrated, "filtered": args.da3_filtered}}.items()},
        "implementation": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
        "ground_truth_available": False,
    }


def prepare_protocol(args):
    with np.load(args.cameras, allow_pickle=False) as data:
        names = [str(name) for name in data["names"]]
        intrinsics, poses = data["intrinsics"].astype(np.float64), data["camera_poses"].astype(np.float64)
    if names != NAMES or intrinsics.shape != (49, 3, 3) or poses.shape != (49, 4, 4) or not np.isfinite(intrinsics).all() or not np.isfinite(poses).all():
        raise ValueError("Expected all 49 ordered finite canonical camera records")
    pairs = fixed_camera_pairs(poses, args.neighbors)
    pixels = fixed_source_pixels(step=args.sample_step)
    output = args.output.resolve()
    protected = [args.images, args.cameras.parent, args.a_raw, args.a_calibrated, args.da3_raw, args.da3_calibrated]
    protected.extend(path for path in (args.a_filtered, args.da3_filtered) if path is not None)
    if any(output == path.resolve() or output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Diagnostics output must not be inside source inputs")
    existing = {path.name for path in output.iterdir()} if output.exists() else set()
    if existing and existing != {"protocol.json"}:
        raise FileExistsError("Diagnostics need a new directory or only its pre-frozen protocol")
    if args.freeze_protocol_only and output.exists():
        raise FileExistsError("Preserve the existing frozen protocol")
    candidate = make_protocol(args, names, poses, pairs, pixels)
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        actual = json.loads(protocol_path.read_text(encoding="utf-8"))
        if {k: v for k, v in actual.items() if k != "frozen_at"} != {k: v for k, v in candidate.items() if k != "frozen_at"}:
            raise ValueError("Frozen 49-view diagnostics protocol differs from requested inputs or evaluation settings")
    else:
        write_json(protocol_path, candidate)
    return names, intrinsics, poses, pairs, pixels


def run(args):
    started = time.perf_counter()
    names, intrinsics, poses, pairs, pixels = prepare_protocol(args)
    if args.freeze_protocol_only:
        return {"status": "protocol_frozen", "protocol": str(args.output / "protocol.json")}
    report = {"schema": "re3d-49-batch-scale-diagnostics-v1", "status": "running", "protocol": str((args.output / "protocol.json").resolve()), "protocol_sha256": sha256(args.output / "protocol.json"), "branches": {}}
    memberships = []
    for raw_root in (args.a_raw, args.da3_raw):
        manifest = json.loads((raw_root / "prediction_manifest.json").read_text(encoding="utf-8"))
        if [record["name"] for record in manifest] != names:
            raise ValueError("Branch manifest order differs from the fixed 49 source views")
        memberships.append([int(record["batch"]) for record in manifest])
    joint_tags = []
    for pair in pairs:
        same_a = memberships[0][pair["target"]] == memberships[0][pair["neighbor"]]
        same_da3 = memberships[1][pair["target"]] == memberships[1][pair["neighbor"]]
        joint_tags.append({"same_batch_A": same_a, "same_batch_DA3": same_da3, "joint_batch_category": ("within_A" if same_a else "cross_A") + ("_within_DA3" if same_da3 else "_cross_DA3")})
    for label, raw, calibrated, filtered in (("A-v4", args.a_raw, args.a_calibrated, args.a_filtered), ("DA3-Large-1.1", args.da3_raw, args.da3_calibrated, args.da3_filtered)):
        report["branches"][label] = branch_diagnostics(label, raw, calibrated, filtered, names, intrinsics, poses, pixels, pairs, args.relative_depth_threshold, args.pixel_cycle_threshold, joint_tags)
        write_json(args.output / "diagnostics.partial.json", report)
    report["limitations"] = [
        "No independent geometry ground truth. These are internal reprojection and batch consistency diagnostics, not accuracy certification.",
        "Native scale_to_colmap values depend on per-group camera-distance normalization; differences across groups are not themselves scale drift.",
        "Same-group and cross-group pairs may differ in baseline, orientation and physical overlap; their distributions are reported and a gap is not causal proof of a batching defect.",
        "All observable pre-consistency residuals are retained, including occlusion candidates. True occlusion can increase residuals and is reported rather than silently screened away.",
        "The fixed pixel grid includes background; target/neighbor validity and denominators are reported separately for each branch and stage.",
        "Sparse calibration uses COLMAP information from the reconstruction, so calibration and sparse camera fit are not independent held-out tests.",
        "DA3 tail-context duplicate comparisons are local overlap only and do not cover every batch boundary; A duplicate diagnostics are unavailable because original context predictions were not saved.",
        "Filtered supplementary statistics describe a selected survivor set; they must be read alongside retention and cannot replace the raw/calibrated columns.",
    ]
    report.update(status="completed", elapsed_seconds=time.perf_counter() - started, runtime={"python": sys.version, "opencv": cv2.__version__})
    write_json(args.output / "diagnostics.json", report)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--a-raw", type=Path, required=True)
    parser.add_argument("--a-calibrated", type=Path, required=True)
    parser.add_argument("--a-filtered", type=Path)
    parser.add_argument("--da3-raw", type=Path, required=True)
    parser.add_argument("--da3-calibrated", type=Path, required=True)
    parser.add_argument("--da3-filtered", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--sample-step", type=int, default=32)
    parser.add_argument("--relative-depth-threshold", type=float, default=0.04)
    parser.add_argument("--pixel-cycle-threshold", type=float, default=2.0)
    parser.add_argument("--freeze-protocol-only", action="store_true")
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.neighbors < 1 or arguments.neighbors >= 49 or arguments.sample_step < 1 or arguments.relative_depth_threshold <= 0 or arguments.pixel_cycle_threshold <= 0:
        raise SystemExit("Invalid fixed diagnostic sampling parameters")
    result = run(arguments)
    print(json.dumps({key: value for key, value in result.items() if key in ("status", "protocol", "elapsed_seconds")}), flush=True)
