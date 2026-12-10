"""Palace187 / Lighthouse pixel-center atlas sampling and paired image metrics."""
import cv2
import numpy as np


def texture_sample(mesh, face_ids, uv):
    result = np.empty((len(face_ids), 3), dtype=np.float32)
    materials = mesh.material_ids[face_ids]
    for material in np.unique(materials):
        selected = materials == material
        image = mesh.textures[material]
        if image is None:
            raise ValueError("Missing atlas on covered face")
        h, w = image.shape[:2]
        xy = uv[selected] * [w, -h] + [-0.5, h - 0.5]
        lower = np.floor(xy).astype(int)
        fraction = xy - lower
        x0, y0 = np.clip(lower, [0, 0], [w - 1, h - 1]).T
        x1, y1 = np.clip(lower + 1, [0, 0], [w - 1, h - 1]).T
        fx, fy = fraction.T[:, :, None]
        rgb = (image[y0, x0] * (1 - fx) + image[y0, x1] * fx) * (1 - fy)
        rgb += (image[y1, x0] * (1 - fx) + image[y1, x1] * fx) * fy
        result[selected] = rgb
    return result


def covered_faces(mesh):
    # OpenMVS gives all corners of a no-source face the same UV in the white patch.
    uv = mesh.triangle_uvs
    texture_present = np.array([tex is not None for tex in mesh.textures])[mesh.material_ids]
    same_corners = (np.abs(uv - uv[:, :1]).max(axis=(1, 2)) < 1e-8)
    return np.isfinite(uv).all(axis=(1, 2)) & texture_present & ~same_corners


def edge_table(mesh, normals, covered):
    faces = mesh.faces
    n_faces, n_vertices = len(faces), len(mesh.vertices)
    # Sort both position IDs and corner slots into the same endpoint order.
    slots = np.broadcast_to(np.array([[0, 1], [1, 2], [2, 0]]), (n_faces, 3, 2))
    endpoints = np.take_along_axis(faces[:, None, :], slots, axis=2).reshape(-1, 2)
    aligned_slots = np.take_along_axis(slots.reshape(-1, 2), np.argsort(endpoints, axis=1), axis=1)
    endpoints.sort(axis=1)
    key = endpoints[:, 0] * n_vertices + endpoints[:, 1]
    order = np.argsort(key, kind="stable")
    _, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    starts = starts[counts == 2]
    incidents = order[starts[:, None] + [0, 1]]
    adjacent = incidents // 3
    a, b = adjacent.T
    keep = (a != b) & covered[a] & covered[b]
    keep &= (normals[a] * normals[b]).sum(axis=1) >= np.cos(np.deg2rad(30))
    adjacent, corners = adjacent[keep], aligned_slots[incidents[keep]]
    triangle_pair_key = adjacent[:, 0] * n_faces + adjacent[:, 1]
    return adjacent, corners, triangle_pair_key


def atlas_edge_values(mesh, adjacent, corners):
    uv = mesh.triangle_uvs[adjacent[:, :, None], corners]
    material = mesh.material_ids[adjacent]
    split = (material[:, 0] != material[:, 1]) | (np.abs(uv[:, 0] - uv[:, 1]).max(axis=(1, 2)) > 1e-7)
    t = np.array([0.25, 0.50, 0.75])[None, None, :, None]
    samples = uv[:, :, 0, None] * (1 - t) + uv[:, :, 1, None] * t
    colors = texture_sample(mesh, np.repeat(adjacent.reshape(-1), 3), samples.reshape(-1, 2))
    jumps = np.abs(np.diff(colors.reshape(-1, 2, 3, 3), axis=1)).mean(axis=(1, 2, 3))
    return split, jumps


def jump_summary(values):
    if len(values) == 0:
        return None
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90))}


def gradient(rgb):
    luma = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return np.stack([cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) / 8,
                     cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) / 8], axis=-1)


def visible_edge_keys(face_ids, selected, face_count):
    keys = []
    for a, b, m in ((face_ids[:, :-1], face_ids[:, 1:], selected[:, :-1] & selected[:, 1:]),
                    (face_ids[:-1, :], face_ids[1:, :], selected[:-1, :] & selected[1:, :])):
        m &= a != b
        keys.append(np.minimum(a[m], b[m]) * face_count + np.maximum(a[m], b[m]))
    return np.unique(np.concatenate(keys))


def screen_render(mesh, face_ids, barycentric, hit, coverage):
    present = hit & coverage[np.where(hit, face_ids, 0)]
    panel = np.full((*hit.shape, 3), 255, dtype=np.uint8)
    ids = face_ids[present]
    bary = barycentric[present]
    weights = np.column_stack([1 - bary.sum(axis=1), bary])
    uv = np.einsum("ni,nij->nj", weights, mesh.triangle_uvs[ids])
    panel[present] = np.clip(np.rint(texture_sample(mesh, ids, uv)), 0, 255)
    return panel, present


def field_metrics(source_rgb, rgb, reference_gradient, gradients, support):
    delta_rgb = rgb[support].astype(np.float32) - source_rgb[support]
    luma_delta = delta_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    ref, actual = reference_gradient[support], gradients[support]
    ref_strength = np.linalg.norm(ref, axis=1).mean()
    a_strength = np.linalg.norm(actual, axis=1).mean()
    ref_energy = np.sum(ref * ref)
    a_energy = np.sum(actual * actual)
    alignment = np.sum(actual * ref)
    return {
        "pixel_count": int(support.sum()), "rgb_mae": float(np.abs(delta_rgb).mean()),
        "luma_signed_bias": float(luma_delta.mean()), "luma_mae": float(np.abs(luma_delta).mean()),
        "chroma_mae_rgb_minus_luma": float(np.abs(delta_rgb - luma_delta[:, None]).mean()),
        "gradient_magnitude": float(a_strength), "source_gradient_magnitude": float(ref_strength),
        "gradient_magnitude_ratio": float(a_strength / ref_strength) if ref_strength else None,
        "gradient_vector_error": float(np.linalg.norm(actual - ref, axis=1).mean()),
        "gradient_alignment_cosine": float(alignment / np.sqrt(ref_energy * a_energy)) if ref_energy and a_energy else None,
    }
