"""Native OBJ per-corner UVs, historical scan9 sampler and calibrated CPU rays."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def roi_mask(box: list[int], original_hw: tuple[int, int], rendered_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= original_hw[1] or not 0 <= y0 < y1 <= original_hw[0]:
        raise ValueError("Frozen ROI is outside original photograph")
    yy, xx = np.mgrid[:rendered_hw[0], :rendered_hw[1]]
    x = xx * original_hw[1] / rendered_hw[1]
    y = yy * original_hw[0] / rendered_hw[0]
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
