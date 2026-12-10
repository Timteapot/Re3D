"""Recreate the 64 official projective cameras and the image-verified scan9 subset."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from official_assets import MANIFEST, digest_stream, publish


def build(reference_root, mapping_path):
    catalogue = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = {r["member"]: r for r in catalogue["members"] if r["group"] == "calibration"}
    projections, intrinsics, poses, scales, errors = [], [], [], [], []
    for view_id in range(1, 65):
        record = records[f"SampleSet/MVS Data/Calibration/cal18/pos_{view_id:03d}.txt"]
        with (reference_root / record["relative_path"]).open("rb") as stream:
            digest_stream(stream, record)
            stream.seek(0)
            p = np.loadtxt(stream, dtype=np.float64)
        if p.shape != (3, 4) or not np.isfinite(p).all():
            raise ValueError(f"Invalid official projection matrix {view_id}")
        k, rotation, center_h, *_ = cv2.decomposeProjectionMatrix(p)
        k = k / k[2, 2]
        center = center_h[:3, 0] / center_h[3, 0]
        if min(k[0, 0], k[1, 1]) <= 0 or not np.isclose(np.linalg.det(rotation), 1, atol=1e-10):
            raise ValueError(f"Invalid camera handedness or focal lengths at {view_id}")
        pose = np.eye(4)
        pose[:3, :3] = rotation.T
        pose[:3, 3] = center
        reconstructed = k @ np.column_stack([rotation, -rotation @ center])
        scale = float(np.sum(p * reconstructed) / np.sum(reconstructed * reconstructed))
        error = float(np.linalg.norm(p - scale * reconstructed) / np.linalg.norm(p))
        if not np.isfinite(error) or error > 1e-10 or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10):
            raise ValueError(f"Calibrated camera failed projection consistency at {view_id}")
        projections.append(p)
        intrinsics.append(k)
        poses.append(pose)
        scales.append(scale)
        errors.append(error)
    shared = {"units": np.array("mm"), "coordinate_frame": np.array("DTU_STL_left_camera"),
              "image_hw": np.array([1200, 1600], dtype=np.int64)}
    all_cameras = {
        "official_view_ids": np.arange(1, 65, dtype=np.int64), "projection_matrices": np.array(projections),
        "intrinsics": np.array(intrinsics), "camera_poses": np.array(poses),
        "projection_matrix_scales": np.array(scales), **shared,
    }
    mapping = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    rows = sorted(mapping["images"], key=lambda row: row["local_name"])
    names = [r["local_name"] for r in rows]
    ids = [r["official_view_id"] for r in rows]
    lights = [r["light_id"] for r in rows]
    if (mapping.get("verified") is not True or mapping.get("all49") is not True or
            names != [f"{i:08d}.jpg" for i in range(49)] or sorted(ids) != list(range(1, 50)) or
            not all(r.get("pixel_match_verified") is True and r["official_camera_index"] == r["official_view_id"]
                    for r in rows) or lights != [3] * 49):
        raise ValueError("The 49 verified scan9/light3 image identities are required")
    selected = np.asarray(ids, dtype=np.int64) - 1
    subset = {"names": np.asarray(names),
              **{name: all_cameras[name][selected] for name in
                 ("intrinsics", "camera_poses", "projection_matrices", "projection_matrix_scales")},
              "official_view_ids": np.array(ids, dtype=np.int64),
              "light_ids": np.array(lights, dtype=np.int64), **shared}
    return {"official_projection_cameras_64.npz": all_cameras, "cameras_official_matched.npz": subset}, max(errors)


def compare(path, arrays):
    max_error = 0.0
    with np.load(path, allow_pickle=False) as existing:
        if set(existing.files) != arrays.keys():
            raise ValueError(f"Camera array fields differ: {path.name}")
        for name, array in arrays.items():
            actual = existing[name]
            if actual.shape != array.shape or actual.dtype.kind != array.dtype.kind:
                raise ValueError(f"Camera array shape or type differs: {path.name}/{name}")
            if array.dtype.kind == "f":
                error = float(np.max(np.abs(actual - array)))
                if not np.isfinite(error) or error > 1e-9:
                    raise ValueError(f"Camera array differs: {path.name}/{name} ({error})")
                max_error = max(max_error, error)
            elif not np.array_equal(actual, array):
                raise ValueError(f"Camera identities or frame differ: {path.name}/{name}")
    return max_error


def verify_file(path, expected):
    if expected:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
            raise ValueError(f"Historical NPZ byte identity differs: {path.name} ({digest})")


def save_new(path, arrays, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        compare(path, arrays)
        verify_file(path, expected)
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            np.savez(stream, **arrays)
        verify_file(temp, expected)
        try:
            publish(temp, path)
        except FileExistsError:
            compare(path, arrays)
            verify_file(path, expected)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--mapping", type=Path, default=Path(__file__).resolve().parents[1] / "mapping/identity.json")
    parser.add_argument("--output-dir", type=Path, help="Create compatible NPZs; preserve any matching output")
    parser.add_argument("--compare-dir", type=Path, help="Verify the numeric arrays from both archived NPZs")
    parser.add_argument("--exact-files", action="store_true", help="Also require original byte hashes for NPZ files")
    args = parser.parse_args()
    if not (args.output_dir or args.compare_dir):
        parser.error("Specify --output-dir, --compare-dir or both")
    cameras, projection_error = build(args.reference_root, args.mapping)
    result = {"official": 64, "matched": 49, "max_relative_projection_error": projection_error}
    exact = json.loads(MANIFEST.read_text(encoding="utf-8"))["derived_cameras"] if args.exact_files else {}
    if args.compare_dir:
        result["max_absolute_array_difference"] = {
            name: compare(args.compare_dir / name, arrays) for name, arrays in cameras.items()}
        for name, entry in exact.items():
            verify_file(args.compare_dir / name, entry)
    if args.output_dir:
        for name, arrays in cameras.items():
            save_new(args.output_dir / name, arrays, exact.get(name))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
