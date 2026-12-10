"""Freeze a camera-only Sim(3) from an existing SfM gauge to DTU STL mm.

All matched camera centres have equal weight. No reconstructed surface or GT
point is read by this module; models in one gauge must reuse its single matrix.
Both NPZ inputs use vision camera-to-world poses (right, down, forward).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def file_record(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    return {"name": path.name, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _cameras(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as source:
        result = {key: source[key].copy() for key in source.files}
    names = result["names"].astype(str).tolist()
    n = len(names)
    poses = np.asarray(result["camera_poses"], dtype=np.float64)
    intrinsics = np.asarray(result["intrinsics"], dtype=np.float64)
    if n < 3 or len(set(names)) != n:
        raise ValueError("Require at least three uniquely named cameras")
    if poses.shape != (n, 4, 4) or intrinsics.shape != (n, 3, 3):
        raise ValueError("Invalid pose/intrinsics shape")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Nonfinite cameras")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("Invalid homogeneous camera poses")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations,
                        np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6, rtol=0)):
        raise ValueError("Camera rotations must be proper orthonormal matrices")
    if ((intrinsics[:, 0, 0] <= 0).any() or (intrinsics[:, 1, 1] <= 0).any()
            or not np.allclose(intrinsics[:, 2], [0, 0, 1], atol=1e-8, rtol=0)):
        raise ValueError("Invalid pinhole intrinsics")
    result.update(names=names, camera_poses=poses, intrinsics=intrinsics)
    return result


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple:
    """Equal-weight Umeyama fit: target ~= scale * R * source + t."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (source.shape != target.shape or source.ndim != 2
            or source.shape[1] != 3 or len(source) < 3
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("Require matching finite Nx3 camera centres")
    sx, ty = source.mean(axis=0), target.mean(axis=0)
    x, y = source - sx, target - ty
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("Camera centres are collinear or degenerate")
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    correction = np.ones(3)
    correction[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag(correction) @ vt
    scale = float(np.dot(singular, correction) / np.mean(np.sum(x*x, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid similarity scale")
    translation = ty - scale * rotation @ sx
    return scale, rotation, translation


def _stats(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "maximum": float(values.max()),
            "rms": float(np.sqrt(np.mean(values * values)))}


def prepare_alignment(estimated_cameras: Path, official_cameras: Path,
                      matched_names: list[str] | None = None) -> dict:
    estimated = _cameras(estimated_cameras)
    official = _cameras(official_cameras)
    for key, required in (("units", "mm"),
                          ("coordinate_frame", "DTU_STL_left_camera")):
        if key not in official or str(np.asarray(official[key]).item()) != required:
            raise ValueError(f"Official cameras require {key}={required!r}")
    names = list(estimated["names"] if matched_names is None else matched_names)
    if len(names) < 3 or len(set(names)) != len(names):
        raise ValueError("Require at least three unique matched camera names")
    ei = {name: i for i, name in enumerate(estimated["names"])}
    oi = {name: i for i, name in enumerate(official["names"])}
    missing = [name for name in names if name not in ei or name not in oi]
    if missing:
        raise ValueError(f"Unmatched camera names: {missing}")
    eidx, oidx = [ei[n] for n in names], [oi[n] for n in names]
    ep, op = estimated["camera_poses"][eidx], official["camera_poses"][oidx]
    scale, rotation, translation = fit_similarity(ep[:, :3, 3], op[:, :3, 3])
    aligned = scale * ep[:, :3, 3] @ rotation.T + translation
    errors = np.linalg.norm(aligned - op[:, :3, 3], axis=1)
    relative_rotation = op[:, :3, :3].transpose(0, 2, 1) @ (rotation @ ep[:, :3, :3])
    angles = np.degrees(np.arccos(np.clip(
        (np.trace(relative_rotation, axis1=1, axis2=2)-1)/2, -1, 1)))
    ek, ok = estimated["intrinsics"][eidx], official["intrinsics"][oidx]
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    per_camera = []
    for i, name in enumerate(names):
        per_camera.append({"name": name, "center_residual_mm": float(errors[i]),
                           "orientation_residual_degrees": float(angles[i]),
                           "estimated_center_aligned_mm": aligned[i].tolist(),
                           "official_center_mm": op[i, :3, 3].tolist(),
                           "focal_ratio_estimated_over_official":
                               [float(ek[i,j,j]/ok[i,j,j]) for j in (0,1)],
                           "principal_point_delta_estimated_minus_official_px":
                               (ek[i,:2,2]-ok[i,:2,2]).tolist()})
    return {
        "schema": "re3d-dtu-camera-only-sim3-v1",
        "method": "equal-weight Umeyama fit of all matched camera centres; proper rotation; no surface ICP",
        "source_units": "SfM arbitrary", "target_units": "mm",
        "target_coordinate_frame": "DTU_STL_left_camera",
        "matched_names": names, "matched_camera_count": len(names),
        "outlier_rejection": False,
        "transform_4x4_estimated_to_official_mm": matrix.tolist(),
        "scale_mm_per_estimated_unit": scale,
        "rotation_estimated_to_official": rotation.tolist(),
        "translation_mm": translation.tolist(),
        "center_residual_mm": _stats(errors),
        "orientation_residual_degrees": _stats(angles),
        "per_camera": per_camera,
        "estimated_cameras": file_record(estimated_cameras),
        "official_cameras": file_record(official_cameras),
        "alignment_implementation": file_record(Path(__file__)),
        "boundary": "Coordinate alignment only; photo identity must be independently verified. Camera residuals are diagnostics, not geometry accuracy. All models in this gauge must use this same frozen transform."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimated-cameras", required=True, type=Path)
    parser.add_argument("--official-cameras", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prepare_alignment(args.estimated_cameras, args.official_cameras)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
