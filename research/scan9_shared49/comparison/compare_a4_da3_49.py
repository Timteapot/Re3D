"""CPU comparison of two meshes in one frozen COLMAP camera coordinate system.

The numbers describe mesh structure, fixed-photo-region coverage, and training
view reprojection. They are not measurements of geometric accuracy without GT.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.sparse.csgraph import connected_components


FROZEN_NAMES = [f"{number:08d}.jpg" for number in range(49)]
REPRESENTATIVES = ["00000000.jpg", "00000007.jpg", "00000015.jpg", "00000024.jpg", "00000048.jpg"]
# Frozen from original RGB photographs, before inspecting comparison results.
# xyxy uses original 1600x1200 coordinates, with right/bottom exclusive.
DETAIL_ROIS = {
    "00000007.jpg": {"antenna": [640, 15, 860, 270], "roof": [500, 250, 835, 520], "white_roof": [920, 315, 1515, 615], "facade": [475, 535, 825, 820], "bottom": [500, 900, 1300, 1165]},
    "00000015.jpg": {"antenna": [550, 70, 790, 280], "roof": [475, 280, 800, 570], "white_roof": [815, 265, 1535, 450], "facade": [450, 615, 805, 870], "bottom": [490, 915, 1300, 1165]},
    "00000024.jpg": {"antenna": [490, 130, 720, 320], "roof": [455, 325, 785, 610], "white_roof": [785, 280, 1535, 430], "facade": [460, 650, 800, 940], "bottom": [480, 965, 1300, 1195]},
}
BODY_CORE = [400, 550, 1400, 1080]
BACKGROUND = (255, 255, 255)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray
    triangle_uvs: np.ndarray
    material_ids: np.ndarray
    textures: list[np.ndarray | None]
    diffuse: np.ndarray
    source: str = "synthetic"
    dependencies: list[dict] | None = None


def load_obj(path: Path) -> MeshData:
    """Keep OBJ per-corner UVs; never weld render vertices across texture seams."""
    vertices, texcoords, faces, triangle_uvs, material_ids = [], [], [], [], []
    materials: dict[str, dict] = {"__default__": {"kd": [0.7, 0.7, 0.7], "texture": None}}
    current = "__default__"
    dependency_paths = {path.resolve()}
    with path.open("r", encoding="utf-8-sig") as stream:
        for raw in stream:
            fields = raw.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "mtllib":
                mtl_path = (path.parent / " ".join(fields[1:])).resolve(strict=True)
                dependency_paths.add(mtl_path)
                active = "__default__"
                for line in mtl_path.read_text(encoding="utf-8-sig").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if parts[0] == "newmtl":
                        active = " ".join(parts[1:])
                        materials[active] = {"kd": [1, 1, 1], "texture": None}
                    elif parts[0] == "Kd":
                        materials[active]["kd"] = [float(value) for value in parts[1:4]]
                    elif parts[0] == "map_Kd":
                        if parts[1].startswith("-"):
                            raise ValueError("Texture map options require an explicit supported loader")
                        texture_path = (mtl_path.parent / " ".join(parts[1:])).resolve(strict=True)
                        dependency_paths.add(texture_path)
                        with Image.open(texture_path) as image:
                            materials[active]["texture"] = np.asarray(image.convert("RGB")).copy()
            elif fields[0] == "v":
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "vt":
                texcoords.append([float(value) for value in fields[1:3]])
            elif fields[0] == "usemtl":
                current = " ".join(fields[1:])
                if current not in materials:
                    raise ValueError(f"Unknown material {current}")
            elif fields[0] == "f":
                corners = [part.split("/") for part in fields[1:]]
                if len(corners) < 3:
                    raise ValueError("OBJ face has fewer than three corners")
                for indices in ((0, i, i + 1) for i in range(1, len(corners) - 1)):
                    face, uvs = [], []
                    for i in indices:
                        corner = corners[i]
                        raw_vertex = int(corner[0])
                        vertex = raw_vertex - 1 if raw_vertex > 0 else len(vertices) + raw_vertex
                        if raw_vertex == 0 or not 0 <= vertex < len(vertices):
                            raise ValueError("OBJ face vertex index is invalid")
                        face.append(vertex)
                        if len(corner) > 1 and corner[1]:
                            raw_uv = int(corner[1])
                            uv = raw_uv - 1 if raw_uv > 0 else len(texcoords) + raw_uv
                            if raw_uv == 0 or not 0 <= uv < len(texcoords):
                                raise ValueError("OBJ texture index is invalid")
                            uvs.append(texcoords[uv])
                        else:
                            uvs.append([np.nan, np.nan])
                    faces.append(face)
                    triangle_uvs.append(uvs)
                    material_ids.append(list(materials).index(current))
    if not vertices or not faces:
        raise ValueError(f"Empty OBJ mesh: {path}")
    vertex_array = np.asarray(vertices, dtype=np.float64)
    if not np.isfinite(vertex_array).all():
        raise ValueError("Mesh contains nonfinite positions")
    entries = list(materials.values())
    return MeshData(vertex_array, np.asarray(faces, dtype=np.int64), np.asarray(triangle_uvs, dtype=np.float64), np.asarray(material_ids, dtype=np.int32), [entry["texture"] for entry in entries], np.asarray([entry["kd"] for entry in entries], dtype=np.float64), str(path.resolve()), [{"path": str(item), "bytes": item.stat().st_size, "sha256": sha256(item)} for item in sorted(dependency_paths)])


def camera_rays(k: np.ndarray, c2w: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    k, c2w = np.asarray(k, dtype=np.float64), np.asarray(c2w, dtype=np.float64)
    if k.shape != (3, 3) or c2w.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(c2w).all():
        raise ValueError("Invalid camera matrix")
    if not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Camera intrinsics must be pixel PINHOLE coordinates")
    if not np.allclose(c2w[3], [0, 0, 0, 1]) or not np.allclose(c2w[:3, :3] @ c2w[:3, :3].T, np.eye(3), atol=1e-5):
        raise ValueError("Camera must be a rigid c2w transformation")
    yy, xx = np.mgrid[:hw[0], :hw[1]]
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    directions_camera = pixels @ np.linalg.inv(k).T
    directions_world = directions_camera @ c2w[:3, :3].T
    origins = np.broadcast_to(c2w[:3, 3], directions_world.shape)
    # Do not normalize: t_hit is camera-Z because K^-1 [u,v,1] has Z=1.
    return np.concatenate([origins, directions_world], axis=-1).astype(np.float32)


def bilinear_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    height, width = texture.shape[:2]
    xy = np.column_stack([uv[:, 0] * (width - 1), (1 - uv[:, 1]) * (height - 1)])
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    lower = np.floor(xy).astype(np.int64)
    upper = np.minimum(lower + 1, [width - 1, height - 1])
    fraction = xy - lower
    x, y, x1, y1 = lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1]
    fx, fy = fraction[:, 0:1], fraction[:, 1:2]
    return (texture[y, x] * (1 - fx) * (1 - fy) + texture[y, x1] * fx * (1 - fy) + texture[y1, x] * (1 - fx) * fy + texture[y1, x1] * fx * fy).astype(np.float32)


class CpuRenderer:
    def __init__(self, mesh: MeshData, threads: int = 4):
        self.mesh = mesh
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
        self.scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))

    def render(self, k: np.ndarray, c2w: np.ndarray, hw: tuple[int, int], near: float = 1e-6, far: float = float("inf")) -> dict:
        rays = camera_rays(k, c2w, hw)
        intersections = self.scene.cast_rays(o3d.core.Tensor(rays))
        depth = intersections["t_hit"].numpy()
        primitive = intersections["primitive_ids"].numpy().astype(np.int64)
        barycentric = intersections["primitive_uvs"].numpy()
        valid = np.isfinite(depth) & (depth > near) & (depth < far) & (primitive < len(self.mesh.faces))
        texture_rgb = np.full((*hw, 3), BACKGROUND, dtype=np.uint8)
        clay_rgb = texture_rgb.copy()
        texture_valid = np.zeros(hw, dtype=bool)
        world_normals = np.zeros((*hw, 3), dtype=np.float32)
        if valid.any():
            face_ids = primitive[valid]
            weights = np.column_stack([1 - barycentric[valid].sum(axis=1), barycentric[valid]])
            uv = np.einsum("ni,nij->nj", weights, self.mesh.triangle_uvs[face_ids])
            materials = self.mesh.material_ids[face_ids]
            rgb = np.clip(self.mesh.diffuse[materials] * 255, 0, 255).astype(np.float32)
            uv_available = np.isfinite(uv).all(axis=1)
            supported = np.zeros(len(face_ids), dtype=bool)
            for material in np.unique(materials):
                texture = self.mesh.textures[material]
                selected = (materials == material) & uv_available
                if texture is not None and selected.any():
                    rgb[selected] = bilinear_texture(texture, uv[selected]) * self.mesh.diffuse[material]
                    supported[selected] = True
            texture_rgb[valid] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
            texture_valid[valid] = supported
            normals = intersections["primitive_normals"].numpy()[valid].astype(np.float64)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            # Face-forward for two-sided geometric inspection; same global light.
            towards_camera = -rays[..., 3:][valid]
            normals[np.sum(normals * towards_camera, axis=1) < 0] *= -1
            world_normals[valid] = normals
            light = np.array([0.25, -0.4, -1.0])
            light /= np.linalg.norm(light)
            intensity = 0.25 + 0.75 * np.maximum(0, normals @ light)
            clay_rgb[valid] = np.clip(np.rint(intensity[:, None] * [205, 210, 220]), 0, 255).astype(np.uint8)
        return {"texture": texture_rgb, "clay": clay_rgb, "depth": np.where(valid, depth, 0).astype(np.float32), "hit": valid, "texture_valid": texture_valid, "world_normals": world_normals}


def welded_mesh_statistics(mesh: MeshData) -> dict:
    # Exact position welding joins UV seams but does not merge nearby surfaces.
    vertices, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    faces = inverse[mesh.faces]
    triangles = mesh.vertices[mesh.faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) * 0.5
    face_ids = np.tile(np.arange(len(faces)), 3)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    unique_edges, edge_inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(edge_inverse, kind="stable")
    same = edge_inverse[order[1:]] == edge_inverse[order[:-1]]
    left, right = face_ids[order[:-1]][same], face_ids[order[1:]][same]
    graph = sparse.coo_matrix((np.ones(len(left), dtype=np.uint8), (left, right)), shape=(len(faces), len(faces))).tocsr()
    component_count, labels = connected_components(graph, directed=False)
    component_faces = np.bincount(labels, minlength=component_count)
    component_areas = np.bincount(labels, weights=areas, minlength=component_count)
    boundary = counts == 1
    boundary_length = np.linalg.norm(vertices[unique_edges[boundary, 0]] - vertices[unique_edges[boundary, 1]], axis=1).sum()
    return {
        "source": mesh.source, "vertices_in_obj": len(mesh.vertices), "vertices_after_exact_position_weld": len(vertices),
        "faces": len(faces), "surface_area_colmap_units_squared": float(areas.sum()),
        "components_by_welded_shared_edges": int(component_count),
        "largest_component_face_ratio": float(component_faces.max() / len(faces)),
        "largest_component_area_ratio": float(component_areas.max() / areas.sum()) if areas.sum() > 0 else 0.0,
        "single_face_components": int(np.count_nonzero(component_faces == 1)),
        "boundary_edges_after_weld": int(boundary.sum()), "boundary_length_colmap_units": float(boundary_length),
        "nonmanifold_edges_after_weld": int(np.count_nonzero(counts > 2)),
        "degenerate_faces": int(np.count_nonzero(areas <= 1e-14)),
        "bounds_in_shared_colmap_coordinates": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "weld_policy": "exact identical positions only, before shared-edge face connectivity; no mesh modification",
    }


def roi_mask(box: list[int], original_hw: tuple[int, int], rendered_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= original_hw[1] or not 0 <= y0 < y1 <= original_hw[0]:
        raise ValueError("Frozen ROI is outside original photograph")
    yy, xx = np.mgrid[:rendered_hw[0], :rendered_hw[1]]
    x = xx * original_hw[1] / rendered_hw[1]
    y = yy * original_hw[0] / rendered_hw[0]
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def region_metrics(source: np.ndarray, rendered: dict, region: np.ndarray) -> dict:
    denominator = int(region.sum())
    if not denominator:
        raise ValueError("ROI has zero rendered pixels")
    hit = region & rendered["hit"]
    textured = hit & rendered["texture_valid"]
    absolute_error = np.abs(source.astype(np.float64) - rendered["texture"].astype(np.float64)).mean(axis=-1)
    interior = cv2.erode(textured.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    source_gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float64)
    rendered_gray = cv2.cvtColor(rendered["texture"], cv2.COLOR_RGB2GRAY).astype(np.float64)
    source_gradient = np.hypot(cv2.Sobel(source_gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(source_gray, cv2.CV_64F, 0, 1, ksize=3))
    rendered_gradient = np.hypot(cv2.Sobel(rendered_gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(rendered_gray, cv2.CV_64F, 0, 1, ksize=3))
    return {
        "fixed_photo_region_pixels": denominator, "mesh_hit_pixels": int(hit.sum()),
        "mesh_hit_fraction": float(hit.sum() / denominator), "textured_hit_pixels": int(textured.sum()),
        "textured_hit_fraction": float(textured.sum() / denominator),
        "rgb_mae_full_fixed_roi_white_for_missing": float(absolute_error[region].mean()),
        "rgb_mae_on_own_textured_hits": float(absolute_error[textured].mean()) if textured.any() else None,
        "gradient_interior_pixels": int(interior.sum()),
        "source_mean_sobel_magnitude_on_interior": float(source_gradient[interior].mean()) if interior.any() else None,
        "rendered_mean_sobel_magnitude_on_interior": float(rendered_gradient[interior].mean()) if interior.any() else None,
        "mean_absolute_sobel_magnitude_difference_on_interior": float(np.abs(source_gradient[interior] - rendered_gradient[interior]).mean()) if interior.any() else None,
    }


def sample_surface(mesh: MeshData, count: int, seed: int) -> np.ndarray:
    triangles = mesh.vertices[mesh.faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("Cannot sample mesh without positive finite surface area")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(triangles), size=count, p=areas / areas.sum())
    randoms = rng.random((count, 2))
    root = np.sqrt(randoms[:, 0])
    barycentric = np.column_stack([1 - root, root * (1 - randoms[:, 1]), root * randoms[:, 1]])
    return np.einsum("ni,nij->nj", barycentric, triangles[indices]).astype(np.float32)


def distribution(values: np.ndarray) -> dict | None:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {"count": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)), "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)), "maximum": float(values.max())}


def pairwise_surface_disagreement(meshes: dict[str, MeshData], renderers: dict[str, CpuRenderer], samples: int) -> dict:
    labels = list(meshes)
    result = {"interpretation": "inter-model disagreement; neither mesh is ground truth", "sample_count_per_mesh": samples, "seed": 20261105, "directions": {}}
    for source, target in ((labels[0], labels[1]), (labels[1], labels[0])):
        points = sample_surface(meshes[source], samples, 20261105)
        closest = renderers[target].scene.compute_closest_points(o3d.core.Tensor(points))["points"].numpy()
        distances = np.linalg.norm(points - closest, axis=1)
        result["directions"][f"{source}_to_{target}"] = distribution(distances)
    return result


def labeled_panel(array: np.ndarray, title: str, width: int | None = None) -> Image.Image:
    image = Image.fromarray(array)
    if width is not None and image.width != width:
        image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    result = Image.new("RGB", (image.width, image.height + 34), BACKGROUND)
    result.paste(image, (0, 34))
    ImageDraw.Draw(result).text((10, 10), title, fill=(0, 0, 0))
    return result


def horizontal_sheet(panels: list[Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (sum(panel.width for panel in panels), max(panel.height for panel in panels)), BACKGROUND)
    left = 0
    for panel in panels:
        sheet.paste(panel, (left, 0))
        left += panel.width
    return sheet


def depth_visualization(depth: np.ndarray, hit: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    low, high = limits
    normalized = np.clip((depth - low) / max(high - low, 1e-9), 0, 1)
    colors = cv2.cvtColor(cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    colors[~hit] = BACKGROUND
    return colors


def make_protocol(args, names: list[str], image_paths: list[Path]) -> dict:
    return {
        "schema": "re3d-a4-da3-49-comparison-protocol-v1", "frozen_at": datetime.now(timezone.utc).isoformat(),
        "selection_basis": "Complete ordered scan9 set 0 through 48. Views 7/15/24 retain the earlier source-only choice; 0/48 are predetermined sequence endpoints, not selected from model outputs. Frozen before model comparison.",
        "names": names, "representative_names": REPRESENTATIVES, "original_image_hw": [1200, 1600],
        "detail_rois_original_xyxy_exclusive": DETAIL_ROIS, "body_core_original_xyxy_exclusive_all_49": BODY_CORE,
        "roi_semantics": "Original source-photo rectangles from views 7/15/24 remain frozen. The same body_core rectangle is used across all 49 photographs only as image-region coverage; for distant or rotated views it need not isolate the same physical surfaces, and it is not object segmentation or complete-object recall.",
        "coverage_denominator": "the same fixed source-photo ROI pixels for each branch; never either model union",
        "photometric_semantics": "training-view reprojection, affected by lighting, visibility, UV baking and geometry; not independent texture generalization or geometric accuracy",
        "cameras": {"path": str(args.cameras.resolve()), "sha256": sha256(args.cameras)},
        "photographs": [{"name": name, "path": str(path.resolve()), "sha256": sha256(path)} for name, path in zip(names, image_paths)],
        "renderer": {"engine": "Open3D CPU RaycastingScene closest triangle hit", "open3d": o3d.__version__, "pixel_coordinates": "integer original camera coordinates, K rows scaled to output", "interpolation": "ray-triangle barycentric UV, bilinear texture, OBJ V flipped", "background_rgb": list(BACKGROUND), "near_camera_z": 1e-6, "far_camera_z": "infinity", "clay": "face-forward world normals; global directional light [0.25,-0.4,-1], ambient .25; no baked texture", "depth_display_range": "same pooled 1st and 99th percentile positive depth for both meshes per view; not used to clip geometry"},
        "comparison_scale": "unaltered shared COLMAP world coordinates; no per-model centering, fitting, scaling or ICP",
        "render_max_size": args.max_size, "surface_samples_per_mesh": args.surface_samples,
        "ground_truth_available": False, "geometry_accuracy_claim": False,
        "planned_mesh_paths": {"A-v4": str(args.a_mesh.resolve()), "DA3-Large-1.1": str(args.da3_mesh.resolve())},
        "backend_configurations": [{"path": str(path.resolve(strict=True)), "sha256": sha256(path)} for path in args.backend_config],
        "implementation": {"script": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
        "native_algorithm_differences": {
            "A-v4": {"camera_conditioned": False, "requested_core_batch_size": 4, "expected_groups": 13, "expected_total_view_slots": 52, "original_apply_mask": True, "original_mask_edges": True, "original_loader_expected_hw": [392, 518], "original_loader_mapping": "1600x1200 source -> 522x392 resize -> crop 2 pixels from each horizontal side; original A delivery behavior retained", "scale_and_backend": "shared COLMAP camera trajectory and common downstream settings"},
            "DA3-Large-1.1": {"camera_conditioned": True, "requested_core_batch_size": 9, "expected_groups": 6, "expected_total_view_slots": 54, "process_res": 504, "processed_expected_hw": [378, 504], "confidence_percentile": 0.0, "canonical_mapping": "full original FOV, K-derived mapping with invalid borders", "scale_and_backend": "shared COLMAP camera trajectory and common downstream settings"},
            "final_fusion_confidence": "both pipelines export confidence produced by downstream cross-view support, rather than treating DA3 raw rank as a calibrated probability; frozen backend configs and run receipts remain the execution authority",
            "interpretation": "Same photos, shared external cameras and renderer do not imply identical native network conditioning or pixel preprocessing; this compares the two implemented pipelines.",
        },
    }


def read_frozen_inputs(args) -> tuple[list[str], np.ndarray, np.ndarray, list[Path]]:
    with np.load(args.cameras, allow_pickle=False) as data:
        names = [str(name) for name in data["names"]]
        intrinsics, poses = data["intrinsics"].astype(np.float64), data["camera_poses"].astype(np.float64)
    if names != FROZEN_NAMES:
        raise ValueError(f"Expected the frozen 49-view ordered camera set: {FROZEN_NAMES}; got {names}")
    if intrinsics.shape != (49, 3, 3) or poses.shape != (49, 4, 4):
        raise ValueError("Unexpected frozen camera array dimensions")
    image_paths = [args.images / name for name in names]
    for path in image_paths:
        with Image.open(path) as image:
            if image.size != (1600, 1200):
                raise ValueError(f"Frozen ROI protocol requires 1600x1200 original photos: {path}")
    return names, intrinsics, poses, image_paths


def prepare_protocol(args, *, freeze_only: bool = False) -> tuple[dict, list[str], np.ndarray, np.ndarray]:
    """Freeze or verify source-only identities before either mesh is loaded."""
    output = args.output.resolve()
    source_paths = [args.images.resolve(), args.cameras.resolve().parent, args.a_mesh.resolve().parent, args.da3_mesh.resolve().parent]
    if any(path == output or output.is_relative_to(path) for path in source_paths):
        raise ValueError("Comparison output must be separate from source inputs")
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Comparison output is not a directory: {output}")
    existing = list(output.iterdir()) if output.exists() else []
    protocol_path = output / "protocol.json"
    if existing and (freeze_only or {path.name for path in existing} != {"protocol.json"}):
        raise FileExistsError(f"Comparison directory already contains results or a frozen protocol: {output}")
    names, intrinsics, poses, image_paths = read_frozen_inputs(args)
    candidate = make_protocol(args, names, image_paths)
    output.mkdir(parents=True, exist_ok=True)
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        expected = {key: value for key, value in candidate.items() if key != "frozen_at"}
        actual = {key: value for key, value in protocol.items() if key != "frozen_at"}
        if actual != expected:
            changed = sorted(key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key))
            raise ValueError(f"Frozen comparison protocol changed; preserve it and use a new comparison directory. Changed fields: {changed}")
    else:
        protocol = candidate
        write_json(protocol_path, protocol)
    return protocol, names, intrinsics, poses


def compare(args) -> dict:
    started = time.perf_counter()
    output = args.output.resolve()
    protocol, names, intrinsics, poses = prepare_protocol(args)
    meshes = {"A-v4": load_obj(args.a_mesh), "DA3-Large-1.1": load_obj(args.da3_mesh)}
    renderers = {label: CpuRenderer(mesh, args.threads) for label, mesh in meshes.items()}
    report = {"schema": "re3d-a4-da3-49-comparison-v1", "status": "running", "protocol_sha256": sha256(output / "protocol.json"), "protocol": str(output / "protocol.json"), "geometry_accuracy_claim": False, "branches": {}, "views": [], "artifacts": []}
    for label, mesh in meshes.items():
        report["branches"][label] = {"mesh_statistics": welded_mesh_statistics(mesh), "source_dependencies": mesh.dependencies}
    write_json(output / "comparison.partial.json", report)
    for index, name in enumerate(names):
        with Image.open(args.images / name) as image:
            original_hw = (image.height, image.width)
            scale = min(1.0, args.max_size / max(original_hw))
            hw = (round(original_hw[0] * scale), round(original_hw[1] * scale))
            photo = np.asarray(image.convert("RGB").resize((hw[1], hw[0]), Image.Resampling.LANCZOS))
        k = intrinsics[index].copy()
        k[0] *= hw[1] / original_hw[1]
        k[1] *= hw[0] / original_hw[0]
        rendered = {label: renderer.render(k, poses[index], hw) for label, renderer in renderers.items()}
        boxes = {"body_core": BODY_CORE, **DETAIL_ROIS.get(name, {})}
        view = {"name": name, "render_hw": list(hw), "intrinsics": k.tolist(), "camera_pose_c2w": poses[index].tolist(), "regions": {}, "shared_hit_disagreement": {}, "common_textured_hit_reprojection": {}}
        for region_name, box in boxes.items():
            region = roi_mask(box, original_hw, hw)
            view["regions"][region_name] = {"original_xyxy": box, "branches": {label: region_metrics(photo, result, region) for label, result in rendered.items()}}
            labels = list(rendered)
            common_texture = region & rendered[labels[0]]["texture_valid"] & rendered[labels[1]]["texture_valid"]
            view["common_textured_hit_reprojection"][region_name] = {
                "fixed_roi_pixels": int(region.sum()), "both_textured_hit_pixels": int(common_texture.sum()),
                "branches": {label: {"rgb_mae_on_common_textured_hits": float(np.abs(photo.astype(np.float64) - result["texture"].astype(np.float64)).mean(axis=-1)[common_texture].mean()) if common_texture.any() else None} for label, result in rendered.items()},
                "interpretation": "supplementary equal-pixel photometric comparison; excluded missing areas remain represented by each branch fixed-ROI coverage and full-ROI error",
            }
            common = region & rendered[labels[0]]["hit"] & rendered[labels[1]]["hit"]
            if common.any():
                first, second = rendered[labels[0]]["depth"][common], rendered[labels[1]]["depth"][common]
                view["shared_hit_disagreement"][region_name] = {"fixed_roi_pixels": int(region.sum()), "both_hit_pixels": int(common.sum()), "camera_z_absolute_difference_colmap_units": distribution(np.abs(first - second)), "camera_z_relative_difference": distribution(np.abs(first - second) / np.maximum(first, second)), "interpretation": "inter-model disagreement on shared visible pixels, not accuracy"}
            else:
                view["shared_hit_disagreement"][region_name] = {"fixed_roi_pixels": int(region.sum()), "both_hit_pixels": 0}
        all_depth = np.concatenate([result["depth"][result["hit"]] for result in rendered.values()])
        limits = tuple(float(value) for value in np.percentile(all_depth, [1, 99])) if len(all_depth) else (0.0, 1.0)
        view["shared_depth_display_limits"] = list(limits)
        view_dir = output / "views" / Path(name).stem
        view_dir.mkdir(parents=True)
        np.savez_compressed(view_dir / "raycast_depths.npz", **{label.replace("-", "_").replace(".", "_") + "_" + key: result[key] for label, result in rendered.items() for key in ("depth", "hit", "texture_valid")})
        Image.fromarray(photo).save(view_dir / "source.png")
        for label, result in rendered.items():
            for kind in ("texture", "clay"):
                Image.fromarray(result[kind]).save(view_dir / f"{label}_{kind}.png")
            Image.fromarray(depth_visualization(result["depth"], result["hit"], limits)).save(view_dir / f"{label}_depth.png")
        if name in REPRESENTATIVES:
            panels = [labeled_panel(photo, name + " source", 400)]
            panels.extend(labeled_panel(rendered[label][kind], f"{label} {kind}", 400) for kind in ("texture", "clay") for label in rendered)
            sheet_path = output / f"{Path(name).stem}_overview.png"
            horizontal_sheet(panels).save(sheet_path)
            report["artifacts"].append(str(sheet_path))
            for region_name, box in DETAIL_ROIS.get(name, {}).items():
                x0, y0, x1, y1 = [int(round(value * scale)) for value in box]
                slices = (slice(y0, y1), slice(x0, x1))
                panels = [labeled_panel(photo[slices], f"source {region_name}", 300)]
                panels.extend(labeled_panel(rendered[label][kind][slices], f"{label} {kind}", 300) for kind in ("texture", "clay") for label in rendered)
                detail_path = output / f"{Path(name).stem}_{region_name}.png"
                horizontal_sheet(panels).save(detail_path)
                report["artifacts"].append(str(detail_path))
        report["views"].append(view)
        write_json(output / "comparison.partial.json", report)
        print(json.dumps({"rendered": name, "seconds": time.perf_counter() - started}), flush=True)
    report["surface_disagreement"] = pairwise_surface_disagreement(meshes, renderers, args.surface_samples)
    for label in meshes:
        body = [view["regions"]["body_core"]["branches"][label] for view in report["views"]]
        denominator = sum(item["fixed_photo_region_pixels"] for item in body)
        report["branches"][label]["all_49_fixed_body_roi_aggregate"] = {
            "fixed_photo_region_pixels": denominator,
            "mesh_hit_fraction": sum(item["mesh_hit_pixels"] for item in body) / denominator,
            "textured_hit_fraction": sum(item["textured_hit_pixels"] for item in body) / denominator,
            "rgb_mae_full_fixed_roi_white_for_missing": sum(item["rgb_mae_full_fixed_roi_white_for_missing"] * item["fixed_photo_region_pixels"] for item in body) / denominator,
        }
    report.update(status="completed", elapsed_seconds=time.perf_counter() - started, runtime={"python": sys.version, "open3d": o3d.__version__, "threads": args.threads})
    report["interpretation_limits"] = [
        "No independent ground truth. More faces, coverage, smoothness, or similarity to another mesh does not certify geometric accuracy.",
        "ROI coverage measures hits within fixed source-photo rectangles, not full-object recall; a wrong surface can also cover a pixel.",
        "RGB and gradient errors reproject the same 49 source photographs used for reconstruction/texturing; lighting, occlusion, baking and registration affect them.",
        "Connectivity uses exact position-welded shared edges to avoid counting UV seams as disconnected components.",
        "All displays retain the shared camera and original COLMAP scene scale; no model-specific alignment was fitted.",
    ]
    write_json(output / "comparison.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--a-mesh", type=Path, required=True)
    parser.add_argument("--da3-mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-size", type=int, default=1200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--surface-samples", type=int, default=30000)
    parser.add_argument("--backend-config", type=Path, action="append", default=[], help="Repeat for every frozen backend configuration file to bind by SHA-256")
    parser.add_argument("--freeze-protocol-only", action="store_true", help="Freeze source photos, cameras, fixed ROIs and backend configs without opening either mesh")
    args = parser.parse_args()
    if args.max_size < 16 or args.threads < 1 or args.surface_samples < 100:
        parser.error("Invalid render size, threads, or surface sample count")
    if args.freeze_protocol_only:
        prepare_protocol(args, freeze_only=True)
        print(json.dumps({"status": "protocol_frozen", "protocol": str((args.output / "protocol.json").resolve()), "sha256": sha256(args.output / "protocol.json")}), flush=True)
        return
    report = compare(args)
    print(json.dumps({"status": report["status"], "views": len(report["views"]), "seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
