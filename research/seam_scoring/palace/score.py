"""Re-score archived Palace187 atlases at the historical held-out cameras."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import atlas, mesh

ABS_TOL = 1e-4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_asset(path, asset):
    if path.stat().st_size != asset["bytes"] or mesh.sha256(path) != asset["sha256"]:
        raise ValueError(f"Asset identity changed: {asset['path']}")


def load_variant(assets, roots):
    expected = {(roots[a["root"]] / a["path"]).resolve(): a for a in assets}
    obj = next(p for p in expected if p.suffix.lower() == ".obj")
    result = mesh.load_obj(obj)
    actual = {Path(d["path"]): d for d in result.dependencies}
    if actual.keys() != expected.keys() or any(
        actual[path][k] != entry[k]
        for path, entry in expected.items() for k in ("sha256", "bytes")
    ):
        raise ValueError(f"OBJ, MTL or texture differs from frozen set: {obj.name}")
    return result


def detail_regions(row, source, reference_gradient, predictions, safe):
    scores = {}
    for label in ("window lattice", "roof tile ribs"):
        box = row["source_rois"][label]
        x0, y0, x1, y1 = box
        roi = np.zeros(safe.shape, dtype=bool)
        roi[y0:y1, x0:x1] = safe[y0:y1, x0:x1]
        if not roi.any():
            scores[label] = {"source_box": box, "paired_roi_pixels": 0, "unavailable": "no shared texture support"}
            continue
        reference = reference_gradient
        gradients = {k: gradient for k, (rgb, gradient) in predictions.items()}
        if label == "roof tile ribs":
            normal = np.asarray(row["source_rois"]["tile_normal"], dtype=np.float32)
            direction = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
            reference = (reference @ direction)[..., None]
            gradients = {k: (grad @ direction)[..., None] for k, grad in gradients.items()}
        magnitude = np.linalg.norm(reference, axis=-1)
        high = roi & (magnitude >= np.percentile(magnitude[roi], 75))
        scores[label] = {"source_box": box, "paired_roi_pixels": int(roi.sum()),
                         "high_source_gradient_pixels": int(high.sum())}
        for name, mask in (("full_roi", roi), ("top_reference_quartile", high)):
            scores[label][name] = {
                key: atlas.field_metrics(source, rgb, reference, gradients[key], mask)
                for key, (rgb, _) in predictions.items()
            }
    return scores


def jump_metrics(jumps, include_p95):
    stats = atlas.jump_summary(jumps)
    if stats is not None and include_p95:
        stats["p95"] = float(np.percentile(jumps, 95))
    return stats


def score_view(row, roots, renderer, models, cover, samples, edge_keys, branch):
    source_record = row["source"]
    path = roots[source_record["root"]] / source_record["path"]
    check_asset(path, source_record)
    with Image.open(path) as image:
        if image.size != (800, 800) or image.mode != "RGBA":
            raise ValueError("Palace reference requires the original 800x800 RGBA photograph")
        foreground = np.asarray(image.getchannel("A")) >= 128
        source = np.asarray(Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB"))
    rays = mesh.camera_rays(row["k_pixel_center"], row["pose_model_c2w"], foreground.shape)
    hits = renderer.scene.cast_rays(o3d.core.Tensor(rays))
    ids = hits["primitive_ids"].numpy().astype(np.int64)
    hit = np.isfinite(hits["t_hit"].numpy()) & (ids < len(renderer.mesh.faces))
    bary = hits["primitive_uvs"].numpy()
    panels = {key: atlas.screen_render(model, ids, bary, hit, cover[key]) for key, model in models.items()}
    safe = foreground.copy()
    for _, valid in panels.values():
        safe &= valid
    safe = cv2.erode(safe.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not safe.any():
        raise ValueError(f"No common texture support: {row['name']}")
    shown = np.isin(edge_keys, atlas.visible_edge_keys(ids, safe, len(renderer.mesh.faces)))
    splits = [values[0] for values in samples.values()]
    both = shown & np.logical_and(*splits)
    union = shown & np.logical_or(*splits)
    reference = atlas.gradient(source)
    predictions = {k: (rgb, atlas.gradient(rgb)) for k, (rgb, _) in panels.items()}
    result = {"name": row["name"], "common_safe_pixels": int(safe.sum()),
              "foreground_geometry_iou": float((foreground & hit).sum() / (foreground | hit).sum()),
              "common_visible_uv_seam_edges": int(both.sum()), "union_visible_uv_seam_edges": int(union.sum()),
              "details": detail_regions(row, source, reference, predictions, safe)}
    for key, (rgb, gradient) in predictions.items():
        result[key] = {
            "foreground_texture_coverage": float((foreground & panels[key][1]).sum() / foreground.sum()),
            "whole_foreground": atlas.field_metrics(source, rgb, reference, gradient, safe),
            "common_visible_uv_seam_jump": jump_metrics(samples[key][1][both], branch == "B-v2"),
            "union_visible_uv_seam_jump": jump_metrics(samples[key][1][union], branch == "B-v2"),
        }
    return result


def score_branch(name, protocol, roots, views):
    branch = protocol["branches"][name]
    models = {key: load_variant(records, roots) for key, records in branch["variants"].items()}
    first, second = models.values()
    if (len(first.faces) != branch["mesh_counts"]["faces"] or len(first.vertices) != branch["mesh_counts"]["vertices"]
            or not np.array_equal(first.faces, second.faces) or not np.array_equal(first.vertices, second.vertices)):
        raise ValueError("Archived models have different geometry")
    cover = {key: atlas.covered_faces(model) for key, model in models.items()}
    triangles = first.vertices[first.faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(area2[:, None], 1e-15)
    eligible = np.logical_and(*cover.values())
    adjacent, corners, edge_keys = atlas.edge_table(first, normals, eligible)
    samples = {}
    for key, model in models.items():
        # Atlas samples on each edge are independent. Bound the temporary arrays.
        groups = [atlas.atlas_edge_values(model, adjacent[i:i+32768], corners[i:i+32768])
                  for i in range(0, len(adjacent), 32768)]
        if not groups:
            raise ValueError("No eligible mesh edges")
        samples[key] = tuple(np.concatenate(slices) for slices in zip(*groups))
    renderer = mesh.CpuRenderer(first)
    return {
        "area_weighted_coverage": {k: float(area2[mask].sum() / area2.sum()) for k, mask in cover.items()},
        "views": [score_view(row, roots, renderer, models, cover, samples, edge_keys, name) for row in views],
    }


def compare(actual, historical, path, errors):
    if isinstance(historical, dict):
        if set(historical) != set(actual):
            raise ValueError(f"Different metric keys at {path}")
        for key, value in historical.items():
            compare(actual[key], value, f"{path}/{key}", errors)
    elif isinstance(historical, list):
        if len(historical) != len(actual):
            raise ValueError(f"Different list length at {path}")
        for i, value in enumerate(historical):
            compare(actual[i], value, f"{path}/{i}", errors)
    elif isinstance(historical, float):
        diff = abs(actual - historical)
        if not np.isfinite(diff) or diff > ABS_TOL:
            raise ValueError(f"{path}: historical {historical}, actual {actual}, abs diff {diff}")
        errors.append((diff, path))
    elif type(actual) != type(historical) or actual != historical:
        raise ValueError(f"{path}: historical {historical}, actual {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Parent of the archived Re3D and Re3D-data directories")
    parser.add_argument("--outputs-root", type=Path, help="Override Re3D/outputs")
    parser.add_argument("--data-root", type=Path, help="Override Re3D-data")
    parser.add_argument("--branch", choices=("B-v2", "C", "all"), required=True)
    parser.add_argument("--view", choices=("0018", "0054", "0072", "all"), required=True)
    parser.add_argument("--output", type=Path, help="Exclusive-create a new result JSON; otherwise print to stdout")
    args = parser.parse_args()
    if not args.workspace and not (args.outputs_root and args.data_root):
        parser.error("Pass --workspace or both --outputs-root and --data-root")
    if args.output is not None and args.output.exists():
        parser.error("--output already exists")
    roots = {"outputs": args.outputs_root or args.workspace / "Re3D/outputs",
             "data": args.data_root or args.workspace / "Re3D-data"}
    protocol, history = (read_json(HERE / filename) for filename in ("protocol.json", "historical.json"))
    views = [r for r in protocol["views"] if args.view == "all" or r["name"] == f"2_test_{args.view}.png"]
    selected = list(protocol["branches"]) if args.branch == "all" else [args.branch]
    result = {"absolute_tolerance": ABS_TOL, "relative_tolerance": 0, "branches": {}}
    for name in selected:
        actual = score_branch(name, protocol, roots, views)
        expected_rows = []
        for row in history[name]["views"]:
            if row["name"] in {v["name"] for v in views}:
                # Published B relative-change summaries derive from these same base scores.
                expected_rows.append({k: v for k, v in row.items() if k != "local_minus_all_off"})
        expected = {"views": expected_rows, "area_weighted_coverage": history[name]["area_weighted_coverage"]}
        errors = []
        compare(actual, expected, name, errors)
        largest, field = max(errors)
        result["branches"][name] = {"scores": actual, "matched_float_fields": len(errors),
                                    "maximum_absolute_error": largest, "field_at_maximum": field}
    result["passed"] = True
    if args.output is None:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        for name, row in result["branches"].items():
            print(name, args.view, "matched float fields:", row["matched_float_fields"],
                  "maximum absolute error:", row["maximum_absolute_error"])


if __name__ == "__main__":
    main()
