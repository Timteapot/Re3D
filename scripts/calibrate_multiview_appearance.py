"""Calibrate same-surface multiview RGB appearance in an isolated image tree.

No camera, geometry, source image or reconstruction is changed. Visibility and
image masks are frozen before fitting. Gains correct linear RGB, with one fixed
anchor per supported overlap component. These are appearance proxies, not GT.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.optimize import lsq_linear
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import appearance_pixel_frames as pixel_frames


@dataclass(frozen=True)
class Parameters:
    samples: int = 32768
    seed: int = 20261106
    spatial_block_fraction: float = .08
    holdout_fraction: float = .2
    min_pair_samples: int = 32
    min_gain: float = .8
    max_gain: float = 1.25
    iterations: int = 6
    identity_regularization: float = .01
    max_view_angle_degrees: float = 60.
    image_edge_radius: int = 3
    geometry_margin_pixels: float = 2.
    geometry_normal_degrees: float = 25.
    geometry_plane_relative_tolerance: float = .002
    visibility_relative_tolerance: float = .0005
    saturation_low_byte: int = 2
    saturation_high_byte: int = 253
    minimum_srgb_luma: float = .06
    ray_threads: int = 4


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def srgb_to_linear(value):
    value = np.asarray(value, dtype=np.float32)
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def linear_to_srgb(value):
    value = np.clip(np.asarray(value), 0, 1)
    return np.where(value <= .0031308, 12.92 * value, 1.055 * np.power(value, 1 / 2.4) - .055)


def spatial_partition(points, block_fraction=.08, holdout_fraction=.2, seed=20261106):
    points = np.asarray(points, dtype=np.float64)
    diagonal = np.linalg.norm(np.ptp(points, axis=0))
    if len(points) < 2 or not diagonal > 0 or not 0 < block_fraction <= 1 or not 0 < holdout_fraction < 1:
        raise ValueError("Invalid spatial fit/holdout partition")
    block_size = float(diagonal * block_fraction)
    cells = np.floor((points - points.min(axis=0)) / block_size).astype(np.int64)
    keys = (cells[:, 0].astype(np.uint64) * np.uint64(73856093)) ^ (cells[:, 1].astype(np.uint64) * np.uint64(19349663)) ^ (cells[:, 2].astype(np.uint64) * np.uint64(83492791)) ^ np.uint64(seed)
    holdout = (keys % np.uint64(1000003)).astype(np.float64) / 1000003 < holdout_fraction
    if not holdout.any() or holdout.all():
        raise ValueError("Spatial partition lacks separate fit and holdout blocks")
    return cells, holdout, block_size


def fit_gains(colors, valid, holdout, names, anchor_name, params):
    """Robust pairwise log-ratio constraints; solve bounded diagonal RGB gains."""
    colors, valid, holdout = np.asarray(colors), np.asarray(valid, dtype=bool), np.asarray(holdout, dtype=bool)
    if colors.shape != (*valid.shape, 3) or valid.shape[1] != len(names) or holdout.shape != (len(colors),):
        raise ValueError("Observation array shape mismatch")
    if not 0 < params.min_gain <= 1 <= params.max_gain or params.min_pair_samples < 2:
        raise ValueError("Invalid gain bounds or support threshold")
    if np.any(~np.isfinite(colors[valid])) or np.any(colors[valid] <= 0):
        raise ValueError("Valid linear colors must be finite and positive")
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            selected = valid[:, i] & valid[:, j] & ~holdout
            count = int(selected.sum())
            if count < params.min_pair_samples:
                continue
            ratios = np.log(colors[selected, j].astype(np.float64)) - np.log(colors[selected, i].astype(np.float64))
            center = np.median(ratios, axis=0)
            mad = np.median(np.abs(ratios - center), axis=0) * 1.4826
            edges.append({"i": i, "j": j, "fit_samples": count, "holdout_samples": int((valid[:, i] & valid[:, j] & holdout).sum()), "log_ratio_j_over_i": center.tolist(), "log_ratio_mad": mad.tolist()})
    rows = [e[k] for e in edges for k in ("i", "j")]
    cols = [e[k] for e in edges for k in ("j", "i")]
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names), len(names)))
    component_count, labels = connected_components(graph, directed=False)
    gains = np.ones((len(names), 3), dtype=np.float64)
    components, statuses = [], ["unsupported_identity"] * len(names)
    for component_id in range(component_count):
        members = np.flatnonzero(labels == component_id).tolist()
        component_edges = [e for e in edges if labels[e["i"]] == component_id]
        if len(members) < 2 or not component_edges:
            components.append({"id": component_id, "members": [names[i] for i in members], "anchor": names[members[0]], "status": "unsupported_identity", "reason": "No reliable fit-overlap edge; no exposure/WB correction inferred"})
            continue
        support = {i: sum(e["fit_samples"] for e in component_edges if i in (e["i"], e["j"])) for i in members}
        preferred = names.index(anchor_name) if anchor_name in names else -1
        anchor = preferred if preferred in members else sorted(members, key=lambda i: (-support[i], names[i]))[0]
        unknown = [i for i in members if i != anchor]
        columns = {view: index for index, view in enumerate(unknown)}
        matrix = np.zeros((len(component_edges), len(unknown)))
        target = np.asarray([e["log_ratio_j_over_i"] for e in component_edges])
        base_weights = np.sqrt(np.asarray([min(e["fit_samples"], 1024) for e in component_edges])[:, None]) / np.maximum(np.asarray([e["log_ratio_mad"] for e in component_edges]), .02)
        base_weights /= np.maximum(np.median(base_weights, axis=0), 1e-12)
        for row, edge in enumerate(component_edges):
            if edge["i"] != anchor:
                matrix[row, columns[edge["i"]]] = 1
            if edge["j"] != anchor:
                matrix[row, columns[edge["j"]]] = -1
        solutions = np.zeros((len(unknown), 3))
        for channel in range(3):
            robust = np.ones(len(component_edges))
            for _iteration in range(params.iterations):
                weight = base_weights[:, channel] * np.sqrt(robust)
                a = np.vstack([matrix * weight[:, None], np.eye(len(unknown)) * np.sqrt(params.identity_regularization)])
                b = np.r_[target[:, channel] * weight, np.zeros(len(unknown))]
                solution = lsq_linear(a, b, bounds=(np.log(params.min_gain), np.log(params.max_gain)), method="trf", tol=1e-10)
                if not solution.success or not np.isfinite(solution.x).all():
                    raise RuntimeError("Bounded color-gain solve failed")
                solutions[:, channel] = solution.x
                residual = matrix @ solution.x - target[:, channel]
                scale = max(float(np.median(np.abs(residual)) * 1.4826), .01)
                robust = np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual), 1e-12))
        gains[unknown] = np.exp(solutions)
        for index in members:
            statuses[index] = "component_anchor_identity" if index == anchor else "supported_gain_fit"
        components.append({"id": component_id, "members": [names[i] for i in members], "anchor": names[anchor], "status": "supported_overlap_component", "fit_edges": len(component_edges), "fit_pair_samples": sum(e["fit_samples"] for e in component_edges), "holdout_pair_samples": sum(e["holdout_samples"] for e in component_edges)})
    return gains, {"components": components, "edges": edges, "image_status": statuses, "image_component": labels.tolist(), "supported_images": sum(s != "unsupported_identity" for s in statuses)}


def consistency_metrics(colors, valid, point_selection, gains, edges):
    sums = np.zeros(5, dtype=np.float64)
    count = 0
    for edge in edges:
        i, j = edge["i"], edge["j"]
        selected = valid[:, i] & valid[:, j] & point_selection
        if not selected.any():
            continue
        a, b = colors[selected, i].astype(np.float64), colors[selected, j].astype(np.float64)
        ca, cb = a * gains[i], b * gains[j]
        sums += [np.abs(a - b).sum(), np.abs(ca - cb).sum(), np.abs(np.clip(ca, 0, 1) - np.clip(cb, 0, 1)).sum(), np.abs(linear_to_srgb(a) - linear_to_srgb(b)).sum() * 255, np.abs(linear_to_srgb(ca) - linear_to_srgb(cb)).sum() * 255]
        count += len(a)
    if not count:
        return {"correspondence_pairs": 0, "status": "NA_no_supported_correspondences", "linear_rgb_mae_before": None, "linear_rgb_mae_after_unclipped": None, "linear_rgb_mae_after_clipped": None, "srgb_mae_0_255_before": None, "srgb_mae_0_255_after": None, "relative_linear_mae_improvement": None}
    values = sums / (3 * count)
    return {"correspondence_pairs": count, "status": "measured_same_frozen_observations", "linear_rgb_mae_before": float(values[0]), "linear_rgb_mae_after_unclipped": float(values[1]), "linear_rgb_mae_after_clipped": float(values[2]), "srgb_mae_0_255_before": float(values[3]), "srgb_mae_0_255_after": float(values[4]), "relative_linear_mae_improvement": float(1 - values[1] / values[0]) if values[0] > 1e-12 else None}


def clipping_counts(source_rgb, output_rgb, selected):
    source, output = source_rgb[selected], output_rgb[selected]
    before = ((source == 0) | (source == 255)).any(axis=1)
    after = ((output == 0) | (output == 255)).any(axis=1)
    count = len(source)
    new = int((after & ~before).sum())
    return {"fixed_foreground_pixels": count, "source_any_channel_0_or_255": int(before.sum()), "output_any_channel_0_or_255": int(after.sum()), "newly_clipped_pixels": new, "newly_clipped_fraction": new / count if count else None}


def load_rgb_mask(path):
    with Image.open(path) as image:
        if image.getexif().get(274, 1) not in (1, None):
            raise ValueError("Noncanonical EXIF orientation would invalidate camera pixels")
        rgba = np.asarray(image.convert("RGBA"))
    rgb, mask = rgba[..., :3].copy(), rgba[..., 3] >= 128
    mask_path = path.with_name(path.stem + ".mask.png")
    if mask_path.exists():
        with Image.open(mask_path) as source_mask:
            external = np.asarray(source_mask.convert("L"))
        if external.shape != mask.shape:
            raise ValueError("Source mask/image dimensions differ")
        mask &= external != 0
    return rgb, mask, mask_path if mask_path.exists() else None


def bilinear(image, uv):
    x, y = np.floor(uv).astype(np.int64).T
    dx, dy = (uv[:, 0] - x)[:, None], (uv[:, 1] - y)[:, None]
    return image[y, x] * (1 - dx) * (1 - dy) + image[y, x + 1] * dx * (1 - dy) + image[y + 1, x] * (1 - dx) * dy + image[y + 1, x + 1] * dx * dy


def collect_observations(mesh_path, camera_path, images, params, *,
                         camera_pixel_frame=pixel_frames.DEFAULT_CAMERA_PIXEL_FRAME,
                         sampling_profile=pixel_frames.SAMPLING_PROFILE):
    pixel_contract = pixel_frames.sampling_contract(camera_pixel_frame, sampling_profile)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=False)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Mesh is empty or invalid")
    xyz = vertices[faces]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    if not area2.sum() > 0:
        raise ValueError("Mesh has no finite-area surface")
    rng = np.random.default_rng(params.seed)
    face_ids = np.searchsorted(np.cumsum(area2), rng.random(params.samples) * area2.sum(), side="right")
    bary = rng.random((params.samples, 2))
    root = np.sqrt(bary[:, 0])
    weights = np.column_stack([1 - root, root * (1 - bary[:, 1]), root * bary[:, 1]])
    points = np.einsum("ni,nij->nj", weights, xyz[face_ids])
    normals = cross[face_ids] / area2[face_ids, None]
    del xyz, cross, area2
    cells, holdout, block_size = spatial_partition(points, params.spatial_block_fraction, params.holdout_fraction, params.seed)
    scene = o3d.t.geometry.RaycastingScene(nthreads=params.ray_threads)
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    with np.load(camera_path, allow_pickle=False) as camera:
        names = camera["names"].astype(str).tolist()
        intrinsics = camera["intrinsics"].astype(np.float64)
        poses = camera["camera_poses"].astype(np.float64)
        if "camera_pixel_frame_schema" in camera:
            declared_schema = np.asarray(camera["camera_pixel_frame_schema"])
            if (declared_schema.shape != () or declared_schema.dtype.kind != "U"
                    or str(declared_schema.item()) != "re3d-camera-pixel-frame-v1"):
                raise ValueError("Unknown or malformed camera pixel-frame schema; no convention is inferred")
            if "camera_pixel_frame" not in camera:
                raise ValueError("Declared camera pixel-frame schema requires camera_pixel_frame metadata")
        if "camera_pixel_frame" in camera:
            declared_frame = np.asarray(camera["camera_pixel_frame"])
            if declared_frame.shape != () or declared_frame.dtype.kind != "U":
                raise ValueError("Camera pixel-frame metadata must be a scalar Unicode string")
            if str(declared_frame.item()) != camera_pixel_frame:
                raise ValueError("Camera pixel frame disagrees with archive metadata; pass an explicit matching --camera-pixel-frame (native integer-center must not be shifted again)")
    if len(set(names)) != len(names) or intrinsics.shape != (len(names), 3, 3) or poses.shape != (len(names), 4, 4) or not np.isfinite(intrinsics).all() or not np.isfinite(poses).all():
        raise ValueError("Camera archive dimensions/values are invalid")
    colors = np.zeros((len(points), len(names), 3), dtype=np.float32)
    valid = np.zeros((len(points), len(names)), dtype=bool)
    # Save the exact float64 coordinates used for sampling, not a rounded cache
    # representation that later consumers would sample at a different location.
    pixels = np.full((len(points), len(names), 2), np.nan, dtype=np.float64)
    source_pixels = np.full_like(pixels, np.nan)
    records = []
    for view, name in enumerate(names):
        if Path(name).name != name or Path(name).stem.endswith(".mask"):
            raise ValueError("Unsafe image identity in camera archive")
        path = images / name
        rgb, mask, mask_path = load_rgb_mask(path)
        height, width = mask.shape
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edge = cv2.Canny(gray, 80, 160)
        kernel = np.ones((2 * params.image_edge_radius + 1,) * 2, np.uint8)
        safe = (cv2.dilate(edge, kernel) == 0) & (cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0)
        safe &= (rgb > params.saturation_low_byte).all(axis=2) & (rgb < params.saturation_high_byte).all(axis=2) & (gray >= params.minimum_srgb_luma * 255)
        safe = cv2.erode(safe.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
        pose, k = poses[view], intrinsics[view]
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        projected = local @ k.T
        camera_uv = projected[:, :2] / np.where(projected[:, 2:] != 0, projected[:, 2:], np.nan)
        uv = pixel_frames.camera_to_array_pixels(camera_uv, camera_pixel_frame, sampling_profile)
        source_pixels[:, view] = camera_uv
        pixels[:, view] = uv
        distance = np.linalg.norm(points - pose[:3, 3], axis=1)
        facing = np.abs(np.sum(normals * (pose[:3, 3] - points), axis=1)) / np.maximum(distance, 1e-30)
        margin = max(params.geometry_margin_pixels + 2, params.image_edge_radius + 2)
        selected = np.isfinite(uv).all(axis=1) & (local[:, 2] > 1e-8) & (uv[:, 0] >= margin) & (uv[:, 0] < width - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < height - margin) & (facing >= np.cos(np.deg2rad(params.max_view_angle_degrees)))
        candidates = np.flatnonzero(selected)
        if len(candidates):
            uvi = np.floor(uv[candidates]).astype(np.int64)
            candidates = candidates[safe[uvi[:, 1], uvi[:, 0]]]
        after_image = len(candidates)
        if len(candidates):
            offsets = np.array([[0, 0], [-params.geometry_margin_pixels, 0], [params.geometry_margin_pixels, 0], [0, -params.geometry_margin_pixels], [0, params.geometry_margin_pixels]])
            # Offsets are in the common pixel unit. Rays must pair the original
            # source K with source-frame coordinates; gates/colors use array UV.
            sample_uv = camera_uv[candidates, None, :] + offsets[None]
            homogeneous = np.concatenate([sample_uv, np.ones((*sample_uv.shape[:2], 1))], axis=2)
            directions = homogeneous @ np.linalg.inv(k).T @ pose[:3, :3].T
            origins = np.broadcast_to(pose[:3, 3], directions.shape)
            rays = np.concatenate([origins, directions], axis=2).astype(np.float32)
            hit = scene.cast_rays(o3d.core.Tensor(rays))
            depth = hit["t_hit"].numpy()
            hit_normal = hit["primitive_normals"].numpy()
            hit_normal /= np.maximum(np.linalg.norm(hit_normal, axis=2, keepdims=True), 1e-30)
            center_z = local[candidates, 2]
            visible = np.isfinite(depth).all(axis=1) & (np.abs(depth[:, 0] - center_z) <= params.visibility_relative_tolerance * center_z)
            denominator = np.einsum("ni,nki->nk", normals[candidates], directions)
            expected = np.sum(normals[candidates] * (points[candidates] - pose[:3, 3]), axis=1)[:, None] / np.where(np.abs(denominator) > 1e-12, denominator, np.nan)
            visible &= (np.abs(depth - expected) <= params.geometry_plane_relative_tolerance * center_z[:, None]).all(axis=1)
            visible &= (np.abs(np.einsum("ni,nki->nk", normals[candidates], hit_normal)) >= np.cos(np.deg2rad(params.geometry_normal_degrees))).all(axis=1)
            candidates = candidates[visible]
        if len(candidates):
            colors[candidates, view] = bilinear(srgb_to_linear(rgb.astype(np.float32) / 255), uv[candidates])
            valid[candidates, view] = True
        records.append({"original_name": name, "source": file_record(path), "mask_source": file_record(mask_path) if mask_path else None, "hw": [height, width], "image_valid_foreground_pixels": int(mask.sum()), "sampled_surface_points": len(points), "after_projection_angle_image_mask_filters": after_image, "reliable_observations": len(candidates)})
        print(json.dumps({"sampled_view": name, "reliable_observations": len(candidates)}), flush=True)
    return {"points": points, "face_ids": face_ids, "normals": normals, "spatial_blocks": cells, "holdout": holdout, "block_size": block_size, "colors": colors, "valid": valid, "pixels": pixels, "source_pixels": source_pixels, "pixel_contract": pixel_contract, "names": names, "images": records}


def run(args):
    started = time.perf_counter()
    camera_pixel_frame = getattr(args, "camera_pixel_frame", pixel_frames.DEFAULT_CAMERA_PIXEL_FRAME)
    sampling_profile = getattr(args, "sampling_profile", pixel_frames.SAMPLING_PROFILE)
    pixel_contract = pixel_frames.sampling_contract(camera_pixel_frame, sampling_profile)
    params = Parameters(samples=args.samples, seed=args.seed, min_pair_samples=args.min_pair_samples, min_gain=args.min_gain, max_gain=args.max_gain)
    output, images = args.output.resolve(), args.images.resolve(strict=True)
    if output == images or images in output.parents:
        raise ValueError("Output cannot be inside the protected source image tree")
    if output.exists():
        raise FileExistsError("Calibration output must be a new directory; no resume or overwrite")
    mesh_record, camera_record = file_record(args.mesh), file_record(args.cameras)
    with np.load(args.cameras, allow_pickle=False) as cameras:
        if len(cameras["names"]) != args.expected_views:
            raise ValueError("Camera count differs from --expected-views")
        original_names = cameras["names"].astype(str).tolist()
        output_names = [Path(name).stem + ".png" if args.output_format == "png" else name for name in original_names]
        if len(set(output_names)) != len(output_names):
            raise ValueError("Image identities would collide in the requested output encoding")
    output.mkdir(parents=True)
    phase = "sampling"
    try:
        data = collect_observations(args.mesh, args.cameras, images, params,
                                    camera_pixel_frame=camera_pixel_frame, sampling_profile=sampling_profile)
        if data["pixel_contract"] != pixel_contract:
            raise ValueError("Observation pixel contract changed during sampling")
        phase = "fitting"
        gains, fit = fit_gains(data["colors"], data["valid"], data["holdout"], data["names"], args.anchor_name, params)
        metrics = {"fit": consistency_metrics(data["colors"], data["valid"], ~data["holdout"], gains, fit["edges"]), "spatial_holdout": consistency_metrics(data["colors"], data["valid"], data["holdout"], gains, fit["edges"])}
        for component in fit["components"]:
            edges = [e for e in fit["edges"] if fit["image_component"][e["i"]] == component["id"]]
            component["fit_consistency"] = consistency_metrics(data["colors"], data["valid"], ~data["holdout"], gains, edges)
            component["spatial_holdout_consistency"] = consistency_metrics(data["colors"], data["valid"], data["holdout"], gains, edges)
        identity = {"schema": "re3d-appearance-sampling-identity-v2", "mesh": mesh_record,
                    "cameras": camera_record, "implementation": file_record(Path(__file__)),
                    "pixel_frame_helper": file_record(Path(pixel_frames.__file__)),
                    "source_images": [{"original_name": r["original_name"], "source": r["source"], "mask_source": r["mask_source"]} for r in data["images"]],
                    "parameters": asdict(params), "pixel_contract": pixel_contract,
                    "samples_schema": pixel_frames.SAMPLES_SCHEMA}
        sampling_identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        point_id, view_id = np.nonzero(data["valid"])
        sample_path = output / "samples.npz"
        np.savez(sample_path, points=data["points"], face_ids=data["face_ids"], normals=data["normals"], spatial_blocks=data["spatial_blocks"], holdout_points=data["holdout"], frozen_valid_mask=data["valid"], observation_point=point_id.astype(np.int32), observation_view=view_id.astype(np.int32), linear_rgb=data["colors"][point_id, view_id], photo_xy=data["pixels"][point_id, view_id], photo_xy_source_camera=data["source_pixels"][point_id, view_id], image_names=np.array(data["names"]),
                 samples_schema=np.asarray(pixel_frames.SAMPLES_SCHEMA), sampling_profile=np.asarray(sampling_profile),
                 camera_pixel_frame=np.asarray(camera_pixel_frame), photo_xy_pixel_frame=np.asarray(pixel_frames.PHOTO_XY_PIXEL_FRAME),
                 pixel_contract_json=np.asarray(json.dumps(pixel_contract, sort_keys=True)), sampling_identity=np.asarray(sampling_identity))
        with np.load(sample_path, allow_pickle=False) as saved:
            pixel_frames.require_array_sample_contract(saved, expected_camera_frame=camera_pixel_frame,
                                                       expected_profile=sampling_profile)
        folder = output / "images"
        folder.mkdir()
        phase = "image_export"
        for view, record in enumerate(data["images"]):
            source = Path(record["source"]["path"])
            if sha(source) != record["source"]["sha256"]:
                raise ValueError("Protected source image changed after observation sampling")
            source_mask = source.with_name(source.stem + ".mask.png")
            if (source_mask.exists() != (record["mask_source"] is not None)) or (record["mask_source"] and sha(source_mask) != record["mask_source"]["sha256"]):
                raise ValueError("Protected source mask changed after observation sampling")
            rgb, mask, _mask_path = load_rgb_mask(source)
            name = source.stem + ".png" if args.output_format == "png" else source.name
            path = folder / name
            corrected = np.clip(np.rint(linear_to_srgb(srgb_to_linear(rgb.astype(np.float32) / 255) * gains[view]) * 255), 0, 255).astype(np.uint8)
            if args.output_format == "preserve" and np.array_equal(gains[view], np.ones(3)):
                shutil.copy2(source, path)
                encoding = "original bytes copied; identity gain"
            elif path.suffix.lower() in (".jpg", ".jpeg"):
                Image.fromarray(corrected).save(path, format="JPEG", quality=100, subsampling=0, optimize=False)
                encoding = "JPEG quality100 subsampling0 optimizeFalse; extra lossy encoding, prefer PNG for controlled calibration"
            elif path.suffix.lower() == ".png":
                Image.fromarray(corrected).save(path, format="PNG", compress_level=6)
                encoding = "lossless RGB PNG, compress_level6"
            else:
                raise ValueError("Output encoding supports PNG or JPEG only")
            mask_output = folder / (source.stem + ".mask.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_output, format="PNG")
            with Image.open(path) as delivered:
                decoded = np.asarray(delivered.convert("RGB"))
            record.update({"output_name": name, "output_path": str(path), "output": file_record(path), "mask_output": str(mask_output), "mask_output_record": file_record(mask_output), "gain_linear_rgb": gains[view].tolist(), "component": fit["image_component"][view], "calibration_status": fit["image_status"][view], "calibration_supported": fit["image_status"][view] != "unsupported_identity", "encoding": encoding, "source_decoded_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "output_decoded_rgb_sha256": hashlib.sha256(decoded.tobytes()).hexdigest(), "codec_mae_vs_intended_0_255": float(np.abs(decoded.astype(np.float32) - corrected.astype(np.float32)).mean()), "clipping": clipping_counts(rgb, decoded, mask)})
        if sha(args.mesh) != mesh_record["sha256"] or sha(args.cameras) != camera_record["sha256"]:
            raise ValueError("Protected geometry/camera input changed during calibration")
        holdout = metrics["spatial_holdout"]
        report = {"schema": "re3d-same-surface-appearance-calibration-v1", "status": "completed", "created_at": datetime.now(timezone.utc).isoformat(), "inputs": {"mesh": identity["mesh"], "cameras": identity["cameras"], "images_root": str(images)}, "source": {"geometry": identity["mesh"], "camera_archive": identity["cameras"], "images_root": str(images)}, "sampling_identity": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(), "identity": identity, "parameters": asdict(params), "run_parameters": {"requested_anchor_name": args.anchor_name, "output_format": args.output_format, "expected_views": args.expected_views}, "image_count": len(data["names"]), "images_directory": str(folder), "images": data["images"], "samples": file_record(sample_path), "sampling": {"points": len(data["points"]), "spatial_block_world_size_in_own_gauge": data["block_size"], "fit_points": int((~data["holdout"]).sum()), "holdout_points": int(data["holdout"].sum()), "frozen_valid_observations": int(data["valid"].sum()), "gain_caused_out_of_range_frozen_observations": int(((data["colors"][point_id, view_id] * gains[view_id]) > 1).any(axis=1).sum()), "normal_facing_policy": "absolute incidence cosine and normal agreement; winding agnostic, first-hit visibility is required", "geometry_boundary_policy": "four offset camera rays must hit near the sampled tangent plane with compatible normals; an edge exclusion proxy, not true segmentation"}, "calibration": fit, "consistency": metrics, "candidate_usable": bool(fit["supported_images"] >= 2 and holdout["correspondence_pairs"] > 0 and holdout["relative_linear_mae_improvement"] is not None and holdout["relative_linear_mae_improvement"] > 0), "candidate_usable_basis": "Positive internal spatial-holdout improvement only; not quality acceptance. Inspect per-component holdout, clipping and appearance before selecting a textured candidate.", "quality_accepted": False, "elapsed_seconds": time.perf_counter() - started, "limitations": ["C49 is a geometric sampling reference, not GT; calibration is valid only in this camera gauge and with these exact original image bytes.", "Spatial blocks prevent direct point reuse, but nearby blocks and view pairs remain correlated; this is an internal appearance holdout, not independent GT.", "Valid masks are fixed before fitting and never recomputed to discard worse calibrated samples; clipping is reported on fixed foreground denominators.", "Unsupported/isolated views retain identity and are not counted as successfully calibrated. Each supported connected component has an independent anchor, so disconnected components have no established common color scale.", "Diagonal positive linear-RGB gains do not model shadows, specular appearance, vignetting, nonlinear camera response or missing/clipped detail.", "PNG changes file extensions: rewrite only image-name references in a new COLMAP/OpenMVS container using original_name/output_name; do not change camera poses or pretend PNG bytes are JPEG.", "Rerunning TextureMesh may change view labels, patches and UV; later textured models are end-to-end candidates unless those factors are explicitly frozen."]}
        # Version the persisted cache/manifest together. Parameters intentionally
        # keeps its original fields so historical parameter JSON remains usable.
        report.update(schema=pixel_frames.CALIBRATION_SCHEMA, samples_schema=pixel_frames.SAMPLES_SCHEMA,
                      sampling_profile=sampling_profile, camera_pixel_frame=camera_pixel_frame,
                      photo_xy_pixel_frame=pixel_frames.PHOTO_XY_PIXEL_FRAME, pixel_contract=pixel_contract,
                      sampling_identity=sampling_identity)
        report["run_parameters"].update(camera_pixel_frame=camera_pixel_frame, sampling_profile=sampling_profile)
        report["sampling"].update(saved_photo_xy_pixel_frame=pixel_frames.PHOTO_XY_PIXEL_FRAME,
                                  ray_camera_pixel_frame=camera_pixel_frame,
                                  camera_to_array_offset=pixel_contract["camera_to_array_offset"])
        write_json(output / "calibration.json", report)
        return report
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "phase": phase, "exception": type(error).__name__, "message": str(error), "elapsed_seconds": time.perf_counter() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-name", default="00000015.jpg")
    parser.add_argument("--output-format", choices=("png", "preserve"), default="png")
    parser.add_argument("--expected-views", type=int, default=49)
    parser.add_argument("--camera-pixel-frame", choices=pixel_frames.CAMERA_PIXEL_FRAMES,
                        default=pixel_frames.DEFAULT_CAMERA_PIXEL_FRAME,
                        help="Source K/projection convention; extract_colmap_cameras NPZ is colmap-edge, native OpenMVS K is integer-center")
    parser.add_argument("--sampling-profile", "--profile", choices=(pixel_frames.SAMPLING_PROFILE,),
                        default=pixel_frames.SAMPLING_PROFILE,
                        help="Versioned appearance array-sampling contract; old unversioned caches are never relabeled")
    parser.add_argument("--samples", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--min-pair-samples", type=int, default=32)
    parser.add_argument("--min-gain", type=float, default=.8)
    parser.add_argument("--max-gain", type=float, default=1.25)
    report = run(parser.parse_args())
    print(json.dumps({"status": report["status"], "candidate_usable": report["candidate_usable"], "seconds": report["elapsed_seconds"], "supported_images": report["calibration"]["supported_images"]}), flush=True)


if __name__ == "__main__":
    main()
