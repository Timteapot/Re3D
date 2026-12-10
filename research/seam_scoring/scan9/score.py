"""Score preserved scan9 B-v2 / C native textures at the historical cameras."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.mesh import CpuRenderer, load_obj, roi_mask, sha256
from metrics import adjacency, aggregate, metrics, render, seam_jumps, seam_mask, trace, uv_supported


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, record):
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Historical asset mismatch: {path}")
    return path


def geometry_scores(mesh, edges, fixed):
    face_area = edges["face_area"]
    own = seam_mask(mesh, edges) & edges["planar"]
    return {
        "nondegenerate_uv_area_fraction": float(face_area[uv_supported(mesh)].sum() / face_area.sum()),
        "own_seam": seam_jumps(mesh, edges, own),
        "fixed_49_none_seam": seam_jumps(mesh, edges, fixed),
    }


def compare_values(actual, expected, path, checks):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Metric keys differ at {path}")
        for key, reference in expected.items():
            compare_values(actual[key], reference, f"{path}/{key}", checks)
        return
    if expected is None:
        if actual is not None:
            raise ValueError(f"Expected empty region at {path}")
        return
    if not math.isfinite(actual):
        raise ValueError(f"Nonfinite metric at {path}")
    difference = abs(actual - expected)
    exact = isinstance(expected, int) or path.endswith(("/nondegenerate_uv_area_fraction", "/nondegenerate_uv_fraction"))
    limit = 0 if exact else 0.0001
    checks["compared"] += 1
    checks["exact_required"] += int(exact)
    checks["max_absolute_difference"] = max(checks["max_absolute_difference"], difference)
    if difference > limit:
        checks["mismatches"].append({"metric": path, "actual": actual, "historical": expected, "absolute_difference": difference})


def score(args):
    protocol = read_json(HERE / "protocol.json")
    archive = read_json(HERE / f"historical_{args.branch}.json")["published_contrast"]
    assets = protocol["assets"]
    labels = protocol["settings"]["published_contrast"]
    names = protocol["all_views"]
    views = names if args.views == ["all"] else args.views
    if not views or len(views) != len(set(views)) or not set(views).issubset(names):
        raise ValueError("Specify distinct historical photo names, or --views all")

    mesh_root = args.mesh_root or args.asset_root / assets["mesh_root"]
    camera = args.camera_file or args.asset_root / assets["camera_file"]
    photos = args.photo_root or args.asset_root / assets["photo_root"]
    with np.load(checked(camera, assets["camera_record"]), allow_pickle=False) as camera_data:
        if camera_data["names"].astype(str).tolist() != names:
            raise ValueError("Camera IDs or ordering differ")
        ks, poses = camera_data["intrinsics"], camera_data["camera_poses"]

    meshes = {}
    for label in labels:
        directory = mesh_root / f"{args.branch}-{label}"
        expected_assets = assets["models"][args.branch][label]
        for file, identity in expected_assets.items():
            checked(directory / file, identity)
        meshes[label] = load_obj(directory / "retextured.obj")
    baseline = meshes["49-none"]
    local = meshes["49-local"]
    if not np.array_equal(baseline.faces, local.faces) or not np.array_equal(baseline.vertices, local.vertices):
        raise ValueError("Fixed mesh positions or face IDs differ")

    edges = adjacency(baseline)
    fixed = seam_mask(baseline, edges) & edges["planar"]
    settings = protocol["settings"]
    evaluation = settings["evaluation"]
    src_hw = tuple(settings["source_hw"])
    score_hw = tuple(settings["metric_hw"])
    camera_scale = score_hw[1] / src_hw[1]
    renderer = CpuRenderer(baseline, 4)
    values = {}
    for label, mesh in meshes.items():
        values[label] = geometry_scores(mesh, edges, fixed)
        values[label]["views"] = {}

    for name in views:
        i = names.index(name)
        with Image.open(checked(photos / name, assets["reference_photos"][name])) as source:
            if source.size != (src_hw[1], src_hw[0]):
                raise ValueError(f"Source size differs for {name}")
            photo = np.asarray(source.convert("RGB").resize((score_hw[1], score_hw[0]), Image.Resampling.LANCZOS))
        k = ks[i].copy()
        k[:2] *= camera_scale
        hits = trace(renderer, k, poses[i], score_hw)
        regions = {"full_frame": np.ones(score_hw, bool), "body_core": roi_mask(evaluation["body_roi"], src_hw, score_hw)}
        if name == "00000015.jpg":
            regions.update({r: roi_mask(box, src_hw, score_hw) for r, box in evaluation["detail15"].items()})
        for label, mesh in meshes.items():
            rgb, mapped = render(mesh, hits)
            values[label]["views"][name] = {
                region: metrics(photo, rgb, roi & hits["hit"], mapped) for region, roi in regions.items()
            }

    complete = set(views) == set(names)
    nine = set(protocol["nine_texturing_views"])
    checks = {"compared": 0, "exact_required": 0, "max_absolute_difference": 0, "mismatches": []}
    for label in labels:
        reference = dict(archive[label])
        reference["views"] = {n: archive[label]["views"][n] for n in views}
        if complete:
            rows = [{"regions": values[label]["views"][n], "name": n} for n in names]
            values[label]["aggregate"] = {
                "all_49": aggregate(rows),
                "nine_texturing_views": aggregate([row for row in rows if row["name"] in nine]),
                "other_40_texture_withheld_views": aggregate([row for row in rows if row["name"] not in nine]),
            }
        else:
            del reference["aggregate"]
        compare_values(values[label], reference, label, checks)
    return {"scene": "DTU scan9", "branch": args.branch, "views": views, "checks": checks,
            "passed": not checks["mismatches"], "measured": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path, help="Root containing the archived work/ layout")
    parser.add_argument("--mesh-root", type=Path, help="Override directory containing {B,C}-49-{none,local}/")
    parser.add_argument("--camera-file", type=Path, help="Override archived cameras_refined.npz")
    parser.add_argument("--photo-root", type=Path, help="Override original evaluation JPEG directory")
    parser.add_argument("--branch", required=True, choices=["B", "C"], help="B denotes B-v2")
    parser.add_argument("--views", nargs="+", default=["00000015.jpg"], help="Exact names from protocol.json, or all")
    parser.add_argument("--output", type=Path, help="Write a new detailed JSON file; existing files are protected")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    report = score(args)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "measured"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
