"""Recompute one frozen cross-batch pair from archived depths and shared COLMAP cameras."""
import argparse
import json
import math
import platform
from pathlib import Path

import cv2
import numpy as np

import diagnose_batch_scale_49 as metrics


HERE = Path(__file__).resolve().parent
RAW = "raw_aligned_before_sparse_calibration"
CAL = "sparse_calibrated_before_consistency_filter"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_identity(path, expected):
    if metrics.sha256(path) != expected:
        raise ValueError(f"Archived input does not match the frozen SHA-256: {path}")


def compare(expected, actual, tally, path=""):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"Metric keys differ at {path}")
        for key, value in expected.items():
            compare(value, actual[key], tally, f"{path}/{key}")
    elif isinstance(expected, float):
        difference = abs(actual - expected)
        if not math.isfinite(difference) or difference > tally["absolute_tolerance"]:
            raise ValueError(f"{path}: computed {actual}, historical {expected}")
        tally["float_values"] += 1
        tally["max_abs_error"] = max(difference, tally["max_abs_error"])
    elif actual != expected or type(actual) is not type(expected):
        raise ValueError(f"{path}: computed {actual}, historical {expected}")
    elif isinstance(expected, int):
        tally["exact_counts"] += 1


def check(args):
    ref_file = HERE / "pair17_reference.json"
    ref = read_json(ref_file)
    cameras = args.cameras or args.archive_root / ref["cameras"]["path"]
    require_identity(cameras, ref["cameras"]["sha256"])
    with np.load(cameras, allow_pickle=False) as data:
        names = data["names"].astype(str).tolist()
        k = data["intrinsics"].astype(np.float64)
        poses = data["camera_poses"].astype(np.float64)
    if names != metrics.NAMES or k.shape != (49, 3, 3) or poses.shape != (49, 4, 4):
        raise ValueError("Unexpected shared camera records")

    roots, batches = {}, {}
    for label, branch in ref["branches"].items():
        override = args.a_root if label == "A-v4" else args.da3_root
        root = override or args.archive_root / branch["branch_path"]
        roots[label] = root
        for relative_path, digest in branch["identity"].items():
            require_identity(root / relative_path, digest)
        manifest = read_json(root / "raw/prediction_manifest.json")
        if [record["name"] for record in manifest] != names:
            raise ValueError(f"{label}: image order differs from shared cameras")
        batches[label] = [int(record["batch"]) for record in manifest]

    # Select using camera geometry and core membership before loading either prediction.
    candidates = metrics.fixed_camera_pairs(poses, ref["neighbors"])
    index, pair = next((index, pair) for index, pair in enumerate(candidates)
                       if all(ids[pair["target"]] != ids[pair["neighbor"]] for ids in batches.values()))
    target, neighbor = pair["target"], pair["neighbor"]
    selected = [names[target], names[neighbor]]
    spec = ref["pair"]
    if index != spec["index"] or selected != [spec["target"], spec["neighbor"]]:
        raise ValueError("Selected cross-batch pair differs from the frozen reference")
    grid = ref["grid"]
    pixels = metrics.fixed_source_pixels(grid["source_hw"], step=grid["step"])
    if len(pixels) != grid["samples_per_target_per_pair"] or list(pixels[0]) != grid["origin_xy"]:
        raise ValueError("Source grid differs from the frozen reference")

    tally = {"absolute_tolerance": ref["acceptance"]["absolute_tolerance"], "exact_counts": 0,
             "float_values": 0, "max_abs_error": 0.0}
    rows = []
    for label, root in roots.items():
        branch = ref["branches"][label]
        selected_batches = [batches[label][i] for i in (target, neighbor)]
        if selected_batches != branch["selected_core_batches"]:
            raise ValueError(f"{label}: selected core batch IDs differ")
        stages = {RAW: metrics.read_stage(root / "raw/depth", selected),
                  CAL: metrics.read_stage(root / "depth-sparse-calibrated", selected)}
        calibration = read_json(root / "depth-sparse-calibrated/sparse_calibration_manifest.json")
        factors = {row["name"]: float(row["applied_scale"]) for row in calibration["records"]}
        metrics.verify_calibration_only(stages[RAW], stages[CAL], [factors[n] for n in selected])
        for stage, arrays in stages.items():
            observations = metrics.pair_observations(
                arrays.depth[0], arrays.mask[0], arrays.depth[1], arrays.mask[1],
                k[target], k[neighbor], poses[target], poses[neighbor], pixels,
                source_hw=grid["source_hw"], relative_threshold=ref["relative_depth_threshold"],
                pixel_threshold=ref["pixel_cycle_threshold"])
            stats = metrics.summarize_observations([observations])
            compare(branch["expected"][stage], stats, tally, f"{label}/{stage}")
            rows.append({"branch": label, "stage": stage, "core_batch_ids": selected_batches,
                         "observable_samples": stats["observable_samples_before_consistency_filter"],
                         "supported_samples": stats["supported_samples"],
                         "median_relative_depth_error": stats["relative_depth_error_all_observable_unfiltered"]["median"],
                         "median_cycle_px": stats["pixel_cycle_error_all_observable_unfiltered"]["median"]})
    return {"status": "matched", "reference_sha256": metrics.sha256(ref_file),
            "historical_report_sha256": ref["source_completed_report_sha256"],
            "scope": "one directed pair, two branches, two pre-filter stages",
            "pair_index_zero_based": index, "target": selected[0], "neighbor": selected[1],
            "source_samples_per_row": len(pixels), "comparison": tally, "rows": rows,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True, help="Root containing the archived work/ scenes")
    parser.add_argument("--cameras", type=Path, help="Override the archived shared cameras_refined.npz path")
    parser.add_argument("--a-root", type=Path, help="Override the archived branches/a_mapanything directory")
    parser.add_argument("--da3-root", type=Path, help="Override the archived branches/da3_large11 directory")
    parser.add_argument("--output", type=Path, required=True, help="New UTF-8 JSON receipt (must not exist)")
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("output already exists; choose a new receipt")
    result = check(arguments)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False))
