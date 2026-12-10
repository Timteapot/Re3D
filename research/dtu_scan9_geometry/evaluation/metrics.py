"""Frozen DTU-2014 author-Python reproduction, with one camera Sim3 per gauge.

This is not a bitwise-certified run of the official MATLAB program. Mesh grid
sampling and radius thinning follow Jingyang Zhang's DTUeval-python, pinned at
45b4fecbe02e8333f6653c6b655c3160eb8404a4. Official MATLAB/ReadMe files and their
acquisition receipt remain the logical authority and are bound in the protocol.
No network, model inference, reconstruction, ICP, renderer or parameter sweep.

Adapted sampling/downsampling portions: Copyright (c) 2021 Jingyang Zhang.
MIT License: Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including without
limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom
the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def frozen_transform(matrix):
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError("Expected a finite homogeneous frozen Sim3")
    linear = a[:3, :3]
    scale = float(np.cbrt(np.linalg.det(linear)))
    if not np.isfinite(scale) or scale <= 0 or not np.allclose(linear.T @ linear, np.eye(3) * scale ** 2, atol=max(1e-12, scale ** 2 * 1e-8), rtol=0):
        raise ValueError("Frozen transform must have positive uniform scale and proper rotation")
    return a


def transform_points(points, matrix):
    a = frozen_transform(matrix)
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite Nx3 geometry in the declared gauge")
    return p @ a[:3, :3].T + a[:3, 3]


def read_geometry(path, representation):
    path = Path(path)
    if path.suffix.lower() == ".ply":
        ply = PlyData.read(path, mmap="r", known_list_len={"face": {"vertex_indices": 3}})
        vertices = np.column_stack([ply["vertex"].data[k] for k in ("x", "y", "z")]).astype(np.float64)
        if representation == "mesh":
            if "face" not in ply:
                raise ValueError("Mesh mode requires triangles; a vertex-only PLY is not a surface")
            raw_faces = ply["face"].data["vertex_indices"]
            faces = np.stack(raw_faces).astype(np.int64) if raw_faces.dtype == object else np.asarray(raw_faces, dtype=np.int64)
        else:
            faces = None
    elif path.suffix.lower() == ".obj" and representation == "mesh":
        v, f = [], []
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "v":
                    v.append([float(x) for x in fields[1:4]])
                elif fields[0] == "f":
                    if len(fields) != 4:
                        raise ValueError("Only triangular OBJ is supported; no hidden triangulation")
                    ids = [int(x.split("/")[0]) for x in fields[1:]]
                    if 0 in ids:
                        raise ValueError("OBJ index zero is invalid")
                    f.append([x - 1 if x > 0 else len(v) + x for x in ids])
        vertices, faces = np.asarray(v, np.float64).reshape(-1, 3), np.asarray(f, np.int64).reshape(-1, 3)
    else:
        raise ValueError("Use native PLY or indexed OBJ geometry; GLB node transforms/UV expansion are not guessed")
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Empty or nonfinite input geometry")
    if faces is not None and (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid triangular geometry")
    return vertices, faces


def triangle_barycentric(n1, n2, maximum):
    if n1 == 0 or n2 == 0:
        return np.empty((0, 2), np.float64)
    # For nonzero n1,n2, a half-triangle grid retains at least ~1/4 of
    # the rectangle. Refuse pathological allocation before materializing it.
    if (n1 + 1) * (n2 + 1) > 4 * maximum + 16:
        raise MemoryError("A single triangle exceeds the fixed20M sample budget")
    u, v = np.meshgrid((np.arange(n1 + 1, dtype=np.float64) + 0.5) / n1,
                       (np.arange(n2 + 1, dtype=np.float64) + 0.5) / n2, indexing="ij")
    keep = u + v < 1
    return np.column_stack([u[keep], v[keep]])


def sample_mesh(vertices, faces, spacing, maximum, progress=None):
    triangles = vertices[faces]
    v1, v2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    l1, l2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
    area2 = np.linalg.norm(np.cross(v1, v2), axis=1)
    nonzero = area2 > 0
    thresholds = spacing * np.sqrt(l1[nonzero] * l2[nonzero] / area2[nonzero])
    counts = np.column_stack([np.floor(l1[nonzero] / thresholds), np.floor(l2[nonzero] / thresholds)]).astype(np.int64)
    pairs, frequencies = np.unique(counts, axis=0, return_counts=True)
    cache, sizes = {}, {}
    total = len(vertices)
    for pair, frequency in zip(pairs, frequencies):
        key = tuple(map(int, pair))
        bary = triangle_barycentric(*key, maximum)
        sizes[key] = len(bary)
        if len(bary) < 100000:
            cache[key] = bary
        total += len(bary) * int(frequency)
        if total > maximum:
            raise MemoryError(f"Fixed sample budget exceeded: {total}>{maximum}; spacing is never adjusted automatically")
    result = np.empty((total, 3), np.float64)
    result[:len(vertices)] = vertices
    cursor = len(vertices)
    usable_ids = np.flatnonzero(nonzero)
    for j, face_id in enumerate(usable_ids):
        key = tuple(map(int, counts[j]))
        if not sizes[key]:
            continue
        bary = cache.get(key)
        if bary is None:
            bary = triangle_barycentric(*key, maximum)
        n = len(bary)
        result[cursor:cursor + n] = triangles[face_id, 0] + bary[:, :1] * v1[face_id] + bary[:, 1:] * v2[face_id]
        cursor += n
        if progress is not None and j % 32768 == 0:
            progress.update("sample_mesh", faces_done=j, faces_total=len(usable_ids), points_written=cursor)
    if cursor != total:
        raise ValueError("Mesh sampling count differs from deterministic grid estimate")
    return result, {"input_vertices": len(vertices), "input_faces": len(faces), "zero_area_faces_skipped_for_interior_sampling": int((~nonzero).sum()), "raw_surface_plus_vertex_samples": total, "mesh_sampler": "author triangle grid at0.2mm plus all supplied vertices, ignoring UV/material/normal"}


def thin_radius(points, radius, seed, workers=1, progress=None):
    points = np.array(points, dtype=np.float64, copy=True)
    if not len(points):
        return points
    np.random.default_rng(seed).shuffle(points, axis=0)
    tree = cKDTree(points)
    keep = np.ones(len(points), bool)
    start = 0
    while start < len(points):
        count = min(8192, len(points) - start)
        while True:
            sizes = tree.query_ball_point(points[start:start + count], radius, workers=workers, return_length=True)
            if int(sizes.sum()) <= 2_000_000:
                break
            if count == 1:
                raise MemoryError("One radius neighborhood exceeds the bounded2M-neighbor working budget")
            count = max(1, count // 2)
        neighbors = tree.query_ball_point(points[start:start + count], radius, workers=workers, return_sorted=False)
        for offset, indices in enumerate(neighbors):
            i = start + offset
            if keep[i]:
                keep[indices] = False
                keep[i] = True
        start += count
        if progress is not None:
            progress.current = {"phase": "radius_thinning", "points_done": start, "points_total": len(points)}
    return points[keep]


def mask_reconstruction(points, obs_mask, bb, resolution, patch=60.0):
    # Deliberately retains the pinned author implementation's asymmetric upper
    # extension and np.around semantics, rather than claiming MATLAB parity.
    bb = np.asarray(bb, dtype=np.float32)
    resolution = np.asarray(resolution, dtype=np.float64).reshape(-1)
    if bb.shape != (2, 3) or resolution.size not in (1, 3) or np.any(resolution <= 0) or not np.isfinite(resolution).all() or np.any(bb[1] <= bb[0]):
        raise ValueError("Invalid official ObsMask BB/Res")
    inbound = np.all((points >= bb[:1] - patch) & (points < bb[1:] + patch * 2), axis=1)
    data_in = points[inbound]
    grid = np.around((data_in - bb[:1]) / resolution).astype(np.int64)
    grid_inbound = np.all((grid >= 0) & (grid < np.array(obs_mask.shape)[None]), axis=1)
    observed_in = np.zeros(len(data_in), bool)
    g = grid[grid_inbound]
    observed_in[grid_inbound] = np.asarray(obs_mask, bool)[g[:, 0], g[:, 1], g[:, 2]]
    selected = np.flatnonzero(inbound)[observed_in]
    return data_in, selected


def nearest_distances(tree, queries, workers, progress=None, phase="nearest"):
    output = np.empty(len(queries), np.float64)
    for start in range(0, len(queries), 100000):
        end = min(start + 100000, len(queries))
        output[start:end] = tree.query(queries[start:end], k=1, workers=workers)[0]
        if progress is not None:
            progress.current = {"phase": phase, "queries_done": end, "queries_total": len(queries)}
    return output


def distance_statistics(distances, threshold=20.0, unavailable_queries=0):
    d = np.asarray(distances, np.float64).reshape(-1)
    if np.any(~np.isfinite(d)) or np.any(d < 0):
        raise ValueError("Distance results must be finite and nonnegative")
    kept = d[d < threshold]

    def summarize(a):
        if not len(a):
            return None
        return {"mean_mm": float(a.mean()), "median_mm": float(np.median(a)), "p90_mm": float(np.percentile(a, 90)), "p95_mm": float(np.percentile(a, 95)), "maximum_mm": float(a.max())}

    return {"queried_points": len(d), "unavailable_queries": int(unavailable_queries), "kept_strictly_below20mm": len(kept), "excluded_ge20mm": int((d >= threshold).sum()), "excluded_fraction_of_queried": float((d >= threshold).mean()) if len(d) else None, "reported_under20mm": summarize(kept), "full_untruncated": summarize(d), "supplementary_fraction_le1mm": float((d <= 1).mean()) if len(d) else None, "supplementary_fraction_le2mm": float((d <= 2).mean()) if len(d) else None}


def evaluate_points(points_mm, gt, obs_mask, bb, resolution, plane, *, workers=1, gt_tree=None, gt_above_indices=None, progress=None):
    points_mm = np.asarray(points_mm, np.float64).reshape(-1, 3)
    gt = np.asarray(gt, np.float64).reshape(-1, 3)
    if not len(gt) or not np.isfinite(gt).all() or not np.isfinite(points_mm).all():
        raise ValueError("GT and available reconstruction coordinates must be finite")
    plane = np.asarray(plane, np.float64).reshape(-1)
    if plane.shape != (4,) or not np.isfinite(plane).all() or np.linalg.norm(plane[:3]) == 0:
        raise ValueError("Official Plane P must contain a nondegenerate plane")
    if gt_above_indices is None:
        gt_above_indices = np.flatnonzero(gt @ plane[:3] + plane[3] > 0)
    if gt_tree is None:
        gt_tree = cKDTree(gt)
    data_in, selected = mask_reconstruction(points_mm, obs_mask, bb, resolution)
    d2s = nearest_distances(gt_tree, points_mm[selected], workers, progress, "accuracy_reconstruction_to_STL")
    if len(data_in):
        data_tree = cKDTree(data_in)
        s2d = nearest_distances(data_tree, gt[gt_above_indices], workers, progress, "completeness_STL_to_reconstruction")
    else:
        s2d = np.empty(0, np.float64)
    accuracy = distance_statistics(d2s)
    completeness = distance_statistics(s2d, unavailable_queries=0 if len(data_in) else len(gt_above_indices))
    a, c = accuracy["reported_under20mm"], completeness["reported_under20mm"]
    supplements = {}
    for threshold in (1, 2):
        precision = accuracy[f"supplementary_fraction_le{threshold}mm"]
        recall = completeness[f"supplementary_fraction_le{threshold}mm"]
        fscore = None if precision is None or recall is None else (2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        supplements[f"fscore_at{threshold}mm_not_official_headline"] = {"precision": precision, "recall": recall, "fscore": fscore}
    result = {"accuracy_reconstruction_to_STL": accuracy, "completeness_STL_to_reconstruction": completeness, "overall_mean_mm": (a["mean_mm"] + c["mean_mm"]) / 2 if a is not None and c is not None else None, "supplementary": supplements, "domains": {"reconstruction_after_thinning": len(points_mm), "reconstruction_expanded_BB_for_completeness_target": len(data_in), "reconstruction_ObsMask_for_accuracy_query": len(selected), "STL_total_as_released": len(gt), "STL_above_Plane_completeness_query": len(gt_above_indices)}}
    return result, {"accuracy_reconstruction_indices": selected, "accuracy_distance_mm": d2s, "completeness_distance_mm": s2d}
