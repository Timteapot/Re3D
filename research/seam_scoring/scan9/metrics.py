"""Historical scan9 scoring primitives, extracted from the version pinned in protocol.json."""

import cv2
import numpy as np
import open3d as o3d
from common.mesh import bilinear_texture, camera_rays


def stats(values, weights=None):
    v = np.asarray(values, dtype=np.float64)
    if not len(v):
        return None
    return {
        "count": len(v),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "weighted_mean": (
            float(np.average(v, weights=weights)) if weights is not None else None
        ),
    }


def face_colors(mesh, face_ids, weights):
    uv = np.einsum("ni,nij->nj", weights, mesh.triangle_uvs[face_ids])
    materials = mesh.material_ids[face_ids]
    color = np.clip(mesh.diffuse[materials] * 255, 0, 255).astype(np.float32)
    good = np.isfinite(uv).all(axis=1)
    for material in np.unique(materials):
        selected = (materials == material) & good
        texture = mesh.textures[material]
        if texture is not None and selected.any():
            color[selected] = (
                bilinear_texture(texture, uv[selected]) * mesh.diffuse[material]
            )
    return np.clip(color, 0, 255)


def uv_supported(mesh):
    a = mesh.triangle_uvs[:, 1] - mesh.triangle_uvs[:, 0]
    b = mesh.triangle_uvs[:, 2] - mesh.triangle_uvs[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    return np.isfinite(area) & (area > 1e-14)


def adjacency(mesh):
    f = mesh.faces
    n = len(f)
    fi = np.repeat(np.arange(n), 3)
    corners = np.tile(np.array([[0, 1], [1, 2], [2, 0]]), (n, 1))
    endpoints = f[fi[:, None], corners]
    flip = endpoints[:, 0] > endpoints[:, 1]
    corners[flip] = corners[flip, ::-1]
    endpoints = np.sort(endpoints, axis=1)
    keys = endpoints[:, 0] * len(mesh.vertices) + endpoints[:, 1]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    counts = np.diff(np.r_[starts, len(order)])
    positions = starts[counts == 2]
    ia, ib = order[positions], order[positions + 1]
    xyz = mesh.vertices[f]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    norm = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norm[:, None], 1e-20)
    dot = np.einsum("ni,ni->n", normals[fi[ia]], normals[fi[ib]])
    length = np.linalg.norm(
        mesh.vertices[endpoints[ia, 1]] - mesh.vertices[endpoints[ia, 0]], axis=1
    )
    return {
        "fa": fi[ia],
        "fb": fi[ib],
        "ca": corners[ia],
        "cb": corners[ib],
        "length": length,
        "planar": (dot >= np.cos(np.deg2rad(25))) & (length > 0),
        "face_area": norm / 2,
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
    }


def seam_mask(mesh, adj):
    ua = mesh.triangle_uvs[adj["fa"][:, None], adj["ca"]]
    ub = mesh.triangle_uvs[adj["fb"][:, None], adj["cb"]]
    finite = np.isfinite(ua).all(axis=(1, 2)) & np.isfinite(ub).all(axis=(1, 2))
    return finite & (
        (np.max(np.abs(ua - ub), axis=(1, 2)) > 1e-7)
        | (mesh.material_ids[adj["fa"]] != mesh.material_ids[adj["fb"]])
    )


def seam_jumps(mesh, adj, mask):
    index = np.flatnonzero(mask)
    count = len(index)
    if not count:
        return None
    sides = []
    for face_key, corner_key in [("fa", "ca"), ("fb", "cb")]:
        corners = adj[corner_key][index]
        face = adj[face_key][index]
        w = np.zeros((count, 3, 3), dtype=np.float64)
        for j, t in enumerate((0.25, 0.5, 0.75)):
            w[np.arange(count), j, corners[:, 0]] = 0.98 * (1 - t)
            w[np.arange(count), j, corners[:, 1]] = 0.98 * t
            w[np.arange(count), j, 3 - corners.sum(axis=1)] = 0.02
        sides.append(
            face_colors(mesh, np.repeat(face, 3), w.reshape(-1, 3)).reshape(count, 3, 3)
        )
    jump = np.abs(sides[0] - sides[1]).mean(axis=(1, 2))
    return {
        **stats(jump, adj["length"][index]),
        "edge_length_sum_colmap_units": float(adj["length"][index].sum()),
        "fraction_above_10_rgb": float((jump > 10).mean()),
        "fraction_above_25_rgb": float((jump > 25).mean()),
    }


def trace(renderer, k, pose, hw):
    raw = renderer.scene.cast_rays(o3d.core.Tensor(camera_rays(k, pose, hw)))
    primitive = raw["primitive_ids"].numpy().astype(np.int64)
    z = raw["t_hit"].numpy()
    hit = np.isfinite(z) & (z > 1e-6) & (primitive < len(renderer.mesh.faces))
    uv = raw["primitive_uvs"].numpy()[hit]
    return {
        "hit": hit,
        "faces": primitive[hit],
        "weights": np.column_stack([1 - uv.sum(axis=1), uv]),
        "hw": hw,
    }


def render(mesh, hits):
    rgb = np.full((*hits["hw"], 3), 255, np.uint8)
    rgb[hits["hit"]] = np.clip(
        np.rint(face_colors(mesh, hits["faces"], hits["weights"])), 0, 255
    ).astype(np.uint8)
    mapped = np.zeros(hits["hw"], bool)
    mapped[hits["hit"]] = uv_supported(mesh)[hits["faces"]]
    return rgb, mapped


def metrics(photo, rgb, mask, mapped):
    error = np.abs(photo.astype(np.float32) - rgb.astype(np.float32)).mean(axis=2)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    gradients = []
    for image in (photo, rgb):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gradients.append(
            cv2.magnitude(
                cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            )
        )
    return {
        "fixed_geometry_hit_pixels": int(mask.sum()),
        "rgb_mae": float(error[mask].mean()) if mask.any() else None,
        "rgb_error_p90": float(np.percentile(error[mask], 90)) if mask.any() else None,
        "fraction_error_above_40": (
            float((error[mask] > 40).mean()) if mask.any() else None
        ),
        "nondegenerate_uv_hit_pixels": int((mapped & mask).sum()),
        "gradient_pixels": int(interior.sum()),
        "gradient_magnitude_mae": (
            float(np.abs(gradients[0] - gradients[1])[interior].mean())
            if interior.any()
            else None
        ),
        "source_gradient_mean": (
            float(gradients[0][interior].mean()) if interior.any() else None
        ),
        "render_gradient_mean": (
            float(gradients[1][interior].mean()) if interior.any() else None
        ),
    }


def aggregate(rows):
    out = {}
    for region in sorted({r for row in rows for r in row["regions"]}):
        selected = [row["regions"][region] for row in rows if region in row["regions"]]
        n = sum(v["fixed_geometry_hit_pixels"] for v in selected)
        g = sum(v["gradient_pixels"] for v in selected)
        out[region] = {
            "views": len(selected),
            "fixed_geometry_hit_pixels": n,
            "nondegenerate_uv_fraction": (
                sum(v["nondegenerate_uv_hit_pixels"] for v in selected) / n
                if n
                else None
            ),
            "rgb_mae": (
                sum(
                    v["rgb_mae"] * v["fixed_geometry_hit_pixels"]
                    for v in selected
                    if v["rgb_mae"] is not None
                )
                / n
                if n
                else None
            ),
            "gradient_magnitude_mae": (
                sum(
                    v["gradient_magnitude_mae"] * v["gradient_pixels"]
                    for v in selected
                    if v["gradient_magnitude_mae"] is not None
                )
                / g
                if g
                else None
            ),
        }
    return out
