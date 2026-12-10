"""Recompute frozen DTU scan9 distances from native geometry and the released STL."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from align import prepare_alignment
from metrics import evaluate_points, read_geometry, sample_mesh, thin_radius, transform_points


PACKAGE = Path(__file__).resolve().parents[1]
ABS_TOL = 1e-9
SETTINGS = {
    "profile": "dtu2014_jzhangbs_python", "spacing_mm": 0.2, "outlier_exclusive_mm": 20,
    "patch_mm": 60, "seed": 20261106, "query_workers": 16, "max_sampled_points": 20_000_000,
}
CAMERA_SCHEMA = {
    "names": ("<U12", (49,)), "intrinsics": ("<f8", (49, 3, 3)),
    "camera_poses": ("<f8", (49, 4, 4)), "projection_matrices": ("<f8", (49, 3, 4)),
    "projection_matrix_scales": ("<f8", (49,)), "official_view_ids": ("<i8", (49,)),
    "light_ids": ("<i8", (49,)), "units": ("<U2", ()),
    "coordinate_frame": ("<U19", ()), "image_hw": ("<i8", (2,)),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_path(asset, roots):
    path = roots[asset["root"]] / asset["path"]
    if path.stat().st_size != asset["bytes"] or file_hash(path) != asset["sha256"]:
        raise ValueError(f"Input differs from the frozen asset: {asset['path']}")
    return path


def check_official_cameras(asset, roots, alternate, mapping):
    path = alternate or roots[asset["root"]] / asset["path"]
    digest = file_hash(path)
    identical_archive = digest == asset["sha256"] and path.stat().st_size == asset["bytes"]
    with np.load(path, allow_pickle=False) as data:
        if not identical_archive:
            expected = asset["array_sha256"]
            if set(data.files) != set(expected) or set(data.files) != set(CAMERA_SCHEMA):
                raise ValueError("The rebuilt matched-camera archive has different fields")
            for name, checksum in expected.items():
                array = data[name]
                if (array.dtype.str, array.shape) != CAMERA_SCHEMA[name]:
                    raise ValueError(f"The rebuilt camera field has a different dtype or shape: {name}")
                if hashlib.sha256(array.tobytes(order="C")).hexdigest() != checksum:
                    raise ValueError(f"The rebuilt camera field differs from the frozen value: {name}")
        names = data["names"].astype(str).tolist()
        if (mapping["status"] != "verified" or mapping["completion_status"] != "completed"
                or len(names) != 49 or sorted(names) != [f"{i:08d}.jpg" for i in range(49)]):
            raise ValueError("The official cameras must cover the verified 49-image sequence")
        ids = data["official_view_ids"].tolist()
        lights = data["light_ids"].tolist()
        rows = {row["local_name"]: row for row in mapping["images"]}
        if len(mapping["images"]) != 49 or set(rows) != set(names):
            raise ValueError("The frozen image mapping does not uniquely cover the matched cameras")
        for name, view, light in zip(names, ids, lights, strict=True):
            row = rows[name]
            if (row["original_name"] != name or row["pixel_match_verified"] is not True or
                    row["official_view_id"] != view or row["light_id"] != light):
                raise ValueError(f"The frozen photo identity differs for {name}")
    return path, {"file_sha256": digest, "historical_archive_bytes_equal": identical_archive,
                  "verified_camera_image_count": len(names)}


class NpyHash:
    """Compute the historic .npy file fingerprint without creating an intermediate file."""

    def __init__(self):
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return len(data)


def npy_hash(array):
    sink = NpyHash()
    np.save(sink, array, allow_pickle=False)
    return sink.digest.hexdigest()


def compare(actual, expected, location, result):
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            raise ValueError(f"Field set changed: {location}")
        for key in expected:
            compare(actual[key], expected[key], f"{location}.{key}", result)
        return
    if isinstance(expected, float):
        difference = abs(expected - actual)
        if not math.isfinite(actual) or difference > ABS_TOL:
            result["mismatches"].append(location)
        if difference > result["maximum_absolute_difference"]:
            result["maximum_absolute_difference"] = difference
            result["field_at_maximum"] = location
        result["float_fields"] += 1
    else:
        if type(actual) is not type(expected) or actual != expected:
            result["mismatches"].append(location)
        result["exact_fields"] += 1


def fit_gauge(gauge, official_path, roots):
    estimated = checked_path(gauge["estimated_cameras"], roots)
    historical = gauge["fit"]
    matched = gauge["matched_names"] or historical["matched_names"]
    fit = prepare_alignment(estimated, official_path, matched)
    if fit["matched_names"] != historical["matched_names"]:
        raise ValueError("Camera pairing order differs from the frozen fit")
    matrix_key = "transform_4x4_estimated_to_official_mm"
    matrix = np.array(fit[matrix_key], dtype=np.float64)
    difference = float(np.max(np.abs(matrix - np.asarray(historical[matrix_key]))))
    if not math.isfinite(difference) or difference > ABS_TOL:
        raise ValueError(f"Recomputed camera-only Sim(3) differs from history by {difference}")
    summary = {key: fit[key] for key in ("matched_camera_count", "matched_names",
               "scale_mm_per_estimated_unit", matrix_key, "center_residual_mm",
               "orientation_residual_degrees")}
    summary["maximum_matrix_absolute_difference"] = difference
    summary["estimated_camera_sha256"] = gauge["estimated_cameras"]["sha256"]
    return matrix, summary


def score_model(model, model_path, matrix, settings, gt, obs, plane, tree, gt_indices, reference):
    vertices, faces = read_geometry(model_path, model["representation"])
    aligned = transform_points(vertices, matrix)
    del vertices
    if len(aligned) > settings["max_sampled_points"]:
        raise MemoryError("Frozen point budget exceeded")
    if faces is None:
        sampled = aligned
        sampling = {"input_points": len(aligned), "raw_point_samples": len(aligned)}
    else:
        sampled, sampling = sample_mesh(aligned, faces, settings["spacing_mm"], settings["max_sampled_points"])
    del faces, aligned
    reduced = thin_radius(sampled, settings["spacing_mm"], settings["seed"], settings["query_workers"])
    del sampled
    metrics, arrays = evaluate_points(reduced, gt, obs["ObsMask"], obs["BB"], obs["Res"], plane,
                                     workers=settings["query_workers"], gt_tree=tree,
                                     gt_above_indices=gt_indices)
    checks = {"float_fields": 0, "exact_fields": 0, "maximum_absolute_difference": 0.0,
              "field_at_maximum": None, "mismatches": []}
    compare(sampling, reference["sampling"], "sampling", checks)
    compare(metrics, reference["metrics"], "metrics", checks)
    arrays["reconstruction_thinned_mm"] = reduced
    fingerprints = {}
    for label, array in arrays.items():
        name = label + ".npy"
        historical = reference["arrays"][name]
        if isinstance(historical, dict):
            historical = historical["sha256"]
        actual = npy_hash(array)
        fingerprints[name] = {"sha256": actual, "matches_archived_npy": actual == historical}
        if label == "accuracy_reconstruction_indices" and actual != historical:
            checks["mismatches"].append(name)
    return {"input_sha256": model["input"]["sha256"], "gauge": model["gauge_id"],
            "sampling": sampling, "metrics": metrics, "verification": checks, "arrays": fingerprints,
            "passed": not checks["mismatches"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path, help="Archive containing work/ and outputs/")
    parser.add_argument("--reference-root", required=True, type=Path, help="Root containing the DTU gt/ and calibration/ directories")
    parser.add_argument("--official-cameras", type=Path, help="Alternate path for rebuilt matched-camera NPZ")
    parser.add_argument("--model", required=True, nargs="+", help="One or more model IDs from frozen-plan.json, or all")
    parser.add_argument("--output", required=True, type=Path, help="New JSON receipt file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new receipt path")
    plan = read_json(PACKAGE / "frozen-plan.json")
    if plan["settings"] != SETTINGS:
        raise ValueError("A frozen evaluator setting differs from the historical protocol")
    reference = read_json(PACKAGE / "historical-results.json")["models"]
    mapping = read_json(PACKAGE / "mapping/identity.json")
    models = {m["id"]: m for m in plan["models"]}
    selected = list(models) if args.model == ["all"] else args.model
    if len(set(selected)) != len(selected) or not set(selected).issubset(models):
        parser.error("Choose distinct registered model IDs, or all")
    roots = {"reference": args.reference_root, "archive": args.archive_root}
    official, camera_check = check_official_cameras(plan["official_cameras"], roots, args.official_cameras, mapping)
    matrices, fits = {}, {}
    for identifier in dict.fromkeys(models[n]["gauge_id"] for n in selected):
        matrices[identifier], fits[identifier] = fit_gauge(plan["alignments"][identifier], official, roots)
    paths = {k: checked_path(plan["gt"][k], roots) for k in ("points", "obs_mask", "plane")}
    gt, _ = read_geometry(paths["points"], "pointcloud")
    obs = loadmat(paths["obs_mask"])
    if obs["ObsMask"].ndim != 3:
        raise ValueError("Official ObsMask must be three-dimensional")
    plane = np.asarray(loadmat(paths["plane"])["P"], np.float64).reshape(4)
    gt_indices = np.flatnonzero(gt @ plane[:3] + plane[3] > 0)
    tree = cKDTree(gt)
    reports = {}
    for name in selected:
        model = models[name]
        print(f"Scoring {name} from native geometry", flush=True)
        reports[name] = score_model(model, checked_path(model["input"], roots), matrices[model["gauge_id"]],
                                    plan["settings"], gt, obs, plane, tree, gt_indices, reference[name])
    passed = all(v["passed"] for v in reports.values())
    output = {"scan": 9, "passed": passed, "float_absolute_tolerance": ABS_TOL, "relative_tolerance": 0,
              "runtime": {"python": platform.python_version(),
                          "packages": {p: version(p) for p in ("numpy", "scipy", "plyfile")}},
              "plan_sha256": file_hash(PACKAGE / "frozen-plan.json"),
              "gt_input_hashes": {k: plan["gt"][k]["sha256"] for k in paths},
              "official_cameras": camera_check, "alignments": fits, "models": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{'Passed' if passed else 'Failed'}: {', '.join(selected)}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
