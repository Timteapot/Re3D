"""CPU-only geometry and storage helpers for an isolated DA3 depth branch.

This module deliberately imports neither DA3, torch, nor the existing learned
branches. Depth is camera-Z, and all output pixels retain the original field of
view. Pixels missing from DA3's processed crop remain invalid.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ADAPTER_VERSION = "1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_intrinsics(intrinsics: np.ndarray) -> np.ndarray:
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("Intrinsics must be a finite 3x3 matrix")
    if not np.allclose(k[2], [0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError("Intrinsics must use pixel homogeneous coordinates")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or np.linalg.cond(k) > 1e12:
        raise ValueError("Intrinsics have invalid focal length or conditioning")
    return k


def c2w_to_w2c(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError("Camera poses must be finite Nx4x4 c2w matrices")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError("Invalid camera homogeneous row")
    rotations = poses[:, :3, :3]
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5):
        raise ValueError("Camera rotations must be orthonormal")
    if not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-5):
        raise ValueError("Camera rotations must have positive unit determinant")
    result = np.repeat(np.eye(4)[None], len(poses), axis=0)
    result[:, :3, :3] = rotations.transpose(0, 2, 1)
    result[:, :3, 3] = -np.einsum("nij,nj->ni", result[:, :3, :3], poses[:, :3, 3])
    return result


def camera_group_geometry(poses: np.ndarray, minimum_rank_ratio: float = 1e-4) -> dict:
    """Reject cases where trajectory-only Sim(3) scale is not constrained."""
    c2w_to_w2c(poses)
    if len(poses) < 3:
        raise ValueError("A DA3 group requires at least 3 cameras with translation baseline")
    centers = np.asarray(poses, dtype=np.float64)[:, :3, 3]
    singular = np.linalg.svd(centers - centers.mean(axis=0), compute_uv=False)
    numerical_floor = np.finfo(np.float64).eps * max(1.0, float(np.abs(centers).max())) * 100
    if singular[0] <= numerical_floor:
        raise ValueError("Camera group has no usable translation baseline")
    rank_ratio = float(singular[1] / singular[0])
    if rank_ratio < minimum_rank_ratio:
        raise ValueError(f"Camera centers are collinear or nearly collinear: ratio={rank_ratio:.6g}")
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    positive = distances[distances > numerical_floor]
    return {
        "views": len(poses),
        "center_singular_values": singular.tolist(),
        "second_to_first_singular_ratio": rank_ratio,
        "baseline_min": float(positive.min()),
        "baseline_max": float(positive.max()),
        "baseline_median": float(np.median(positive)),
    }


def nearest_groups(poses: np.ndarray, batch_size: int) -> list[tuple[list[int], list[int]]]:
    """Nearest core groups, filling the last group with named context only.

    Degenerate groups fail explicitly. We do not silently change groups, restore
    a scale from another batch, or average conflicting predictions.
    """
    if batch_size < 3:
        raise ValueError("batch_size must be at least 3")
    camera_group_geometry(poses)
    centers = np.asarray(poses)[:, :3, 3]
    remaining = set(range(len(poses)))
    groups = []
    while remaining:
        seed = min(remaining)
        distances = np.linalg.norm(centers - centers[seed], axis=1)
        ordered = sorted(range(len(poses)), key=lambda i: (float(distances[i]), i))
        core = [i for i in ordered if i in remaining][:batch_size]
        remaining.difference_update(core)
        context = [i for i in ordered if i not in core][: max(0, batch_size - len(core))]
        camera_group_geometry(poses[core + context])
        groups.append((core, context))
    return groups


def canonical_grid(source_hw: tuple[int, int], maximum_size: int) -> tuple[int, int]:
    if maximum_size < 1 or min(source_hw) < 1:
        raise ValueError("Image and output dimensions must be positive")
    scale = min(1.0, maximum_size / max(source_hw))
    return tuple(max(1, int(round(value * scale))) for value in source_hw)


def scaled_intrinsics(k: np.ndarray, source_hw: tuple[int, int], target_hw: tuple[int, int]) -> np.ndarray:
    result = validate_intrinsics(k).copy()
    if min(*source_hw, *target_hw) < 1:
        raise ValueError("Image dimensions must be positive")
    result[0] *= target_hw[1] / source_hw[1]
    result[1] *= target_hw[0] / source_hw[0]
    return result


def confidence_rank_weights(raw_confidence: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Map raw confidence rank to [0.05,1]; this is not a probability."""
    result = np.zeros(mask.shape, dtype=np.float32)
    values = np.asarray(raw_confidence)[mask]
    if not len(values):
        return result
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) == 1:
        result[mask] = 1.0
    else:
        cumulative = np.cumsum(counts)
        midranks = cumulative - (counts + 1) / 2
        ranks = midranks[inverse] / max(1, len(values) - 1)
        result[mask] = 0.05 + 0.95 * ranks
    return result


def map_prediction_to_canonical(
    depth: np.ndarray,
    raw_confidence: np.ndarray,
    processed_intrinsics: np.ndarray,
    source_intrinsics: np.ndarray,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
    *,
    source_alpha: np.ndarray | None = None,
    sky: np.ndarray | None = None,
    confidence_percentile: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Inverse-map complete original-FOV pixels into DA3's processed grid.

    Only interpolation footprints fully supported by valid model pixels are
    accepted. Cropped borders and NaN/zero depth therefore cannot be filled by
    interpolation or by border replication.
    """
    depth = np.asarray(depth, dtype=np.float32)
    raw_confidence = np.asarray(raw_confidence, dtype=np.float32)
    if depth.ndim != 2 or raw_confidence.shape != depth.shape:
        raise ValueError("Depth and raw confidence must have matching HxW shapes")
    if not 0 <= confidence_percentile < 100:
        raise ValueError("confidence_percentile must be in [0,100)")
    processed_k = validate_intrinsics(processed_intrinsics)
    target_k = scaled_intrinsics(source_intrinsics, source_hw, target_hw)
    target_to_processed = processed_k @ np.linalg.inv(target_k)
    # DA3's documented preprocessing permits positive resize plus crop only.
    # Reject mismatched cameras rather than interpreting a projective warp as
    # equivalent Z-depth (it would change the camera ray geometry).
    expected = np.diag(np.diag(target_to_processed))
    expected[0, 2], expected[1, 2] = target_to_processed[0, 2], target_to_processed[1, 2]
    if (
        not np.allclose(target_to_processed, expected, atol=1e-5, rtol=1e-6)
        or not np.isclose(target_to_processed[2, 2], 1.0, atol=1e-7)
        or min(target_to_processed[0, 0], target_to_processed[1, 1]) <= 0
    ):
        raise ValueError("Processed and canonical intrinsics do not describe resize/crop of the same camera")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(raw_confidence) & (raw_confidence > 0)
    if sky is not None:
        if np.asarray(sky).shape != depth.shape:
            raise ValueError("Sky mask must match the processed depth grid")
        valid &= ~np.asarray(sky, dtype=bool)
    threshold = None
    if confidence_percentile and valid.any():
        threshold = float(np.percentile(raw_confidence[valid], confidence_percentile))
        valid &= raw_confidence >= threshold
    height, width = target_hw
    yy, xx = np.mgrid[:height, :width]
    map_x = (target_to_processed[0, 0] * xx + target_to_processed[0, 2]).astype(np.float32)
    map_y = (target_to_processed[1, 1] * yy + target_to_processed[1, 2]).astype(np.float32)
    in_bounds = (map_x >= 0) & (map_x <= depth.shape[1] - 1) & (map_y >= 0) & (map_y <= depth.shape[0] - 1)
    support = cv2.remap(valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = in_bounds & (support >= 1.0 - 1e-5)
    if source_alpha is not None:
        if np.asarray(source_alpha).shape != source_hw:
            raise ValueError("Source alpha must have the original image shape")
        alpha = cv2.resize(np.asarray(source_alpha), (width, height), interpolation=cv2.INTER_NEAREST)
        mask &= alpha > 127
    mapped_depth = cv2.remap(np.where(valid, depth, 0), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mapped_raw_conf = cv2.remap(np.where(valid, raw_confidence, 0), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mapped_depth /= np.maximum(support, 1e-6)
    mapped_raw_conf /= np.maximum(support, 1e-6)
    mask &= np.isfinite(mapped_depth) & (mapped_depth > 0) & np.isfinite(mapped_raw_conf)
    mapped_depth[~mask] = 0
    mapped_raw_conf[~mask] = 0
    weights = confidence_rank_weights(mapped_raw_conf, mask)
    return mapped_depth, mask, mapped_raw_conf, weights, {
        "source_hw": list(source_hw),
        "processed_hw": list(depth.shape),
        "canonical_hw": list(target_hw),
        "canonical_intrinsics": target_k.tolist(),
        "processed_intrinsics": processed_k.tolist(),
        "canonical_to_processed": target_to_processed.tolist(),
        "full_source_field_of_view": True,
        "mapping": "K_processed @ inverse(K_canonical), pixel integer coordinates",
        "interpolation": "bilinear, all contributing model pixels valid, constant invalid border",
        "covered_field_ratio": float(in_bounds.mean()),
        "valid_depth_ratio": float(mask.mean()),
        "confidence_percentile": confidence_percentile,
        "raw_confidence_threshold": threshold,
        "sky_mask_applied": sky is not None,
        "source_alpha_applied": source_alpha is not None,
    }


def measure_applied_depth_scale(raw_depth: np.ndarray, aligned_depth: np.ndarray) -> dict:
    raw = np.asarray(raw_depth, dtype=np.float64)
    aligned = np.asarray(aligned_depth, dtype=np.float64)
    if raw.shape != aligned.shape:
        raise ValueError("Raw and aligned depth grids differ")
    valid = np.isfinite(raw) & (raw > 0) & np.isfinite(aligned) & (aligned > 0)
    if not valid.any():
        raise ValueError("No finite positive depths to verify native scale alignment")
    ratio = aligned[valid] / raw[valid]
    scale = float(np.median(ratio))
    maximum_relative_residual = float(np.max(np.abs(ratio / scale - 1)))
    if not np.isfinite(scale) or scale <= 0 or maximum_relative_residual > 1e-4:
        raise ValueError("Native DA3 depth alignment is not one finite positive group scale")
    return {
        "scale_to_colmap": scale,
        "official_umeyama_scale": 1.0 / scale,
        "scale_already_applied": True,
        "scale_maximum_relative_residual": maximum_relative_residual,
        "scale_verification_pixels": int(valid.sum()),
    }
