"""Score the two retained Lighthouse meshes at approved, frozen camera poses."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import atlas
from common.mesh import MeshData, camera_rays

KEYS = ("all_off", "local_only")
CHUNK = 65_536


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_input(root, item):
    path = root / item["file"]
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"Size mismatch for {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def read_ply(path, protocol):
    ply = PlyData.read(str(path), mmap="r", known_list_len={"face": {"vertex_indices": 3}})
    vertex = ply["vertex"].data
    vertices = np.column_stack([vertex[n] for n in "xyz"])
    faces = np.array(ply["face"].data["vertex_indices"], dtype=np.uint32)
    if vertices.shape != (protocol["vertices"], 3) or faces.shape != (protocol["faces"], 3):
        raise ValueError("Native PLY dimensions differ from the frozen protocol")
    return vertices, faces


def read_fixed_rows(stream, count, prefix, columns, dtype):
    for start in range(0, count, CHUNK):
        amount = min(CHUNK, count - start)
        lines = list(itertools.islice(stream, amount))
        if len(lines) != amount or not all(line.startswith(prefix) for line in lines):
            raise ValueError(f"Expected {amount} consecutive {prefix!r} rows")
        flat = np.fromstring(b"".join(lines).replace(prefix, b" "), sep=" ", dtype=dtype)
        yield start, flat.reshape(amount, columns)


def read_native_obj(paths, vertices, faces):
    """Read the producer's block-ordered OBJ without welding across UV splits."""
    obj, mtl, *atlases = paths
    sources = {}
    for line in mtl.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split(maxsplit=1)
        if fields[:1] == ["newmtl"]:
            material = fields[1]
        if fields[:1] == ["map_Kd"]:
            sources[material] = mtl.parent / fields[1]
    if list(sources.values()) != atlases:
        raise ValueError("MTL does not refer to the verified atlases in order")
    ids = {name: index for index, name in enumerate(sources)}
    atlas_uv = np.empty((3 * len(faces), 2), np.float32)
    triangle_uv = np.empty((len(faces), 3, 2), np.float32)
    material_ids = np.empty(len(faces), np.uint32)
    with obj.open("rb") as stream:
        if stream.readline().decode("ascii").strip().split(maxsplit=1) != ["mtllib", mtl.name]:
            raise ValueError("OBJ refers to a different material library")
        for start, rows in read_fixed_rows(stream, len(vertices), b"v ", 3, np.float64):
            if np.max(np.abs(rows - vertices[start:start + len(rows)])) > 5.01e-7:
                raise ValueError("OBJ vertices differ from the frozen native PLY")
        for start, rows in read_fixed_rows(stream, len(atlas_uv), b"vt ", 2, np.float32):
            atlas_uv[start:start + len(rows)] = rows
        start = 0
        owner = None
        for is_material, group in itertools.groupby(stream, key=lambda line: line.startswith(b"usemtl ")):
            if is_material:
                for line in group:
                    owner = ids[line.decode("ascii").strip().split(maxsplit=1)[1]]
                continue
            if owner is None:
                raise ValueError("Face block has no material")
            while batch := list(itertools.islice(group, CHUNK)):
                if not all(line.startswith(b"f ") for line in batch):
                    raise ValueError("Unexpected native OBJ face record")
                packed = b"".join(batch).replace(b"f ", b" ").replace(b"/", b" ")
                nodes = np.fromstring(packed, sep=" ", dtype=np.int64).reshape(len(batch), 3, 2) - 1
                end = start + len(batch)
                if not np.array_equal(faces[start:end], nodes[..., 0]):
                    raise ValueError("OBJ face order differs from the native mesh")
                uv_ids = nodes[..., 1]
                if uv_ids.min() < 0 or uv_ids.max() >= len(atlas_uv):
                    raise ValueError("OBJ contains out-of-range UV indices")
                triangle_uv[start:end] = atlas_uv[uv_ids]
                material_ids[start:end] = owner
                start = end
    if start != len(faces) or not np.isfinite(triangle_uv).all():
        raise ValueError("Incomplete OBJ or invalid UVs")
    textures = []
    for path in atlases:
        with Image.open(path) as image:
            textures.append(np.asarray(image.convert("RGB")).copy())
    return MeshData(vertices, faces, triangle_uv, material_ids, textures, np.ones((len(textures), 3)))


def normals_and_areas(vertices, faces):
    normals = np.empty((len(faces), 3), dtype=np.float32)
    areas = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), 6 * CHUNK):
        rows = faces[start:start + 6 * CHUNK]
        a, b, c = np.moveaxis(vertices[rows], 1, 0)
        crosses = np.cross(b - a, c - a)
        lengths = np.linalg.norm(crosses, axis=1)
        normals[start:start + len(rows)] = crosses / np.maximum(lengths[:, None], 1e-12)
        areas[start:start + len(rows)] = lengths / 2
    return normals, areas


def render_mesh(model, face_ids, bary, hit, coverage):
    present = hit & coverage[np.where(hit, face_ids, 0)]
    flat = np.flatnonzero(present)
    rgb = np.full((hit.size, 3), 255, np.uint8)
    for offset in range(0, len(flat), 4 * CHUNK):
        pixels = flat[offset:offset + 4 * CHUNK]
        ids = face_ids.ravel()[pixels]
        b = bary.reshape(-1, 2)[pixels]
        weights = np.column_stack([1 - b.sum(axis=1), b])
        uv = np.einsum("ni,nij->nj", weights, model.triangle_uvs[ids])
        rgb[pixels] = np.clip(np.rint(atlas.texture_sample(model, ids, uv)), 0, 255)
    return rgb.reshape(*hit.shape, 3), present


def seam_metrics(faces, normals, models, face_ids, safe):
    size = len(faces)
    keys = atlas.visible_edge_keys(face_ids, safe, size).astype(np.int64)
    pairs = np.column_stack([keys // size, keys % size])
    pairs = pairs[(normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1) >= np.cos(np.deg2rad(30))]
    edges = faces[pairs]
    equal = edges[:, 0, :, None] == edges[:, 1, None, :]
    endpoints = np.stack([equal.any(axis=2), equal.any(axis=1)], axis=1)
    valid = (endpoints.sum(axis=2) == 2).all(axis=1)
    slots = np.argsort(np.where(endpoints[valid], edges[valid], np.iinfo(np.uint32).max), axis=2)[:, :, :2]
    pairs = pairs[valid]
    measurements = [atlas.atlas_edge_values(model, pairs, slots) for model in models]
    common = measurements[0][0] & measurements[1][0]
    union = measurements[0][0] | measurements[1][0]
    result = {"visible_adjacent_shared_edge_pairs": len(pairs), "common_visible_uv_edges": int(common.sum()),
              "union_visible_uv_edges": int(union.sum())}
    for key, (_, jumps) in zip(KEYS, measurements):
        result[key] = {}
        for name, mask in (("common", common), ("union", union)):
            values = jumps[mask]
            result[key][name] = None if not len(values) else {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)),
            }
    return result


def score_view(name, photo, k, pose, rois, hw, renderer, faces, normals, models, cover):
    with Image.open(photo) as image:
        src = np.asarray(image.convert("RGB"))
    if src.shape[:2] != tuple(hw):
        raise ValueError("The full-resolution holdout image size differs")
    raw = renderer.cast_rays(o3d.core.Tensor(camera_rays(k, pose, tuple(hw))))
    depth = raw["t_hit"].numpy()
    face_ids = raw["primitive_ids"].numpy().astype(np.int64)
    hit = np.isfinite(depth) & (depth > 0) & (face_ids < len(faces))
    barycentric = raw["primitive_uvs"].numpy()
    predictions = [render_mesh(m, face_ids, barycentric, hit, c) for m, c in zip(models, cover)]
    shared = predictions[0][1] & predictions[1][1]
    safe = cv2.erode(shared.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not safe.any():
        raise ValueError(f"No common safe pixels in {name}")
    reference = atlas.gradient(src)
    strength = np.linalg.norm(reference, axis=-1)
    result = {"name": name, "raster_hw": hw, "shared_safe_pixels": int(safe.sum()), "geometry_hits": int(hit.sum()),
              "seams": seam_metrics(faces, normals, models, face_ids, safe), "region_detail": {}}
    domains = {"all_common": safe}
    for region, (x0, y0, x1, y1) in rois.items():
        domain = np.zeros(safe.shape, bool)
        domain[y0:y1, x0:x1] = safe[y0:y1, x0:x1]
        if domain.any():
            domains[region] = domain & (strength >= np.percentile(strength[domain], 75))
        else:
            result["region_detail"][region] = {"unavailable": "no common projected pixels"}
    for key, (rgb, texture_hit) in zip(KEYS, predictions):
        gradient = atlas.gradient(rgb)
        result[key] = {"texture_coverage_given_geometry": float(texture_hit.sum() / hit.sum()),
                       "color_and_detail": {r: atlas.field_metrics(src, rgb, reference, gradient, mask)
                                            for r, mask in domains.items()}}
    return result


def compare_to_reference(actual, expected, tolerance):
    """Require identical dimensions, keys, strings, booleans and population counts."""
    report = {"checked_leaves": 0, "float_abs_tolerance": tolerance, "max_abs_error": 0.0,
              "max_abs_error_path": None, "mismatches": []}

    def visit(a, e, location):
        if isinstance(e, dict) and isinstance(a, dict) and a.keys() == e.keys():
            for k in e:
                visit(a[k], e[k], f"{location}.{k}")
        elif isinstance(e, list) and isinstance(a, list) and len(a) == len(e):
            for i, (ax, ex) in enumerate(zip(a, e)):
                visit(ax, ex, f"{location}[{i}]")
        elif isinstance(e, float) and isinstance(a, (int, float)) and not isinstance(a, bool):
            error = abs(a - e)
            if error > report["max_abs_error"]:
                report["max_abs_error"], report["max_abs_error_path"] = error, location
            if not math.isfinite(a) or error > tolerance:
                report["mismatches"].append(location)
            report["checked_leaves"] += 1
        else:
            if type(a) is not type(e) or a != e:
                report["mismatches"].append(location)
            report["checked_leaves"] += 1

    visit(actual, expected, "score")
    report["passed"] = not report["mismatches"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline-dir", "candidate-dir", "photos-dir", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    protocol = read_json(HERE / "protocol.json")
    parser.add_argument("--views", choices=protocol["views"], nargs="+", default=protocol["views"])
    args = parser.parse_args()
    if len(set(args.views)) != len(args.views):
        parser.error("Each view can be requested once")
    if args.output.exists():
        parser.error("Choose a new output file")
    cameras = read_json(HERE / "cameras.json")
    expected = read_json(HERE / "historical.json")
    approved = {row["name"]: row for row in cameras["views"] if row["passed"]}
    if list(approved) != protocol["views"]:
        raise ValueError("Approved cameras and scoring views disagree")
    photos = {name: check_input(args.photos_dir, approved[name]["source"]) for name in args.views}
    inputs = protocol["inputs"]
    vertices, faces = read_ply(check_input(args.candidate_dir, inputs["geometry"]), protocol)
    models = []
    for key, root in zip(KEYS, (args.baseline_dir, args.candidate_dir)):
        paths = [check_input(root, item) for item in inputs["models"][key]]
        models.append(read_native_obj(paths, vertices, faces))
    masks = [np.any(np.abs(m.triangle_uvs[:, 1:] - m.triangle_uvs[:, :1]) > 1e-8, axis=(1, 2)) for m in models]
    normals, areas = normals_and_areas(vertices, faces)
    renderer = o3d.t.geometry.RaycastingScene(nthreads=6)
    renderer.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces))
    k = np.array(cameras["camera_K_colmap_edge"])
    k[:2, 2] -= .5
    result = {"identical_native_mesh": {"vertices": len(vertices), "faces": len(faces)},
              "covered_face_mask_identical": bool(np.array_equal(*masks)),
              "atlas_coverage_by_face_area": {key: float(areas[mask].sum() / areas.sum()) for key, mask in zip(KEYS, masks)},
              "views": []}
    for name in args.views:
        row = score_view(name, photos[name], k, np.array(approved[name]["pose_model_c2w"]),
                         protocol["rois_xyxy_exclusive"][name], protocol["raster_hw"], renderer, faces, normals, models, masks)
        result["views"].append(row)
    by_name = {v["name"]: v for v in expected["views"]}
    expected["views"] = [by_name[name] for name in args.views]
    check = compare_to_reference(result, expected, protocol["comparison"]["float_abs_tolerance"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"scores": result, "verification": check}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(check, allow_nan=False))
    return 0 if check["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
