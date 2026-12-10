"""Create/validate an independent GLB normal-only copy without changing old BIN.

Normals smooth only within a position-welded, edge-connected fan whose shared
edges pass the crease threshold. Coincident but point-touching shells do not
share a fan. This changes display shading, not geometry or depth pits.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError("Truncated GLB")
    magic, version, total = struct.unpack_from("<III", raw)
    if magic != 0x46546C67 or version != 2 or total != len(raw):
        raise ValueError("Expected complete GLB version 2")
    chunks, offset = [], 12
    while offset < len(raw):
        length, kind = struct.unpack_from("<II", raw, offset)
        offset += 8
        if length % 4 or offset + length > len(raw):
            raise ValueError("Invalid GLB chunk length")
        chunks.append((kind, raw[offset:offset + length]))
        offset += length
    if [kind for kind, _ in chunks] != [0x4E4F534A, 0x004E4942]:
        raise ValueError("Expected exactly one JSON and one inline BIN chunk")
    doc = json.loads(chunks[0][1])
    if len(doc.get("buffers", [])) != 1 or doc["buffers"][0].get("uri"):
        raise ValueError("Expected one embedded buffer")
    return doc, chunks[1][1]


def accessor(doc: dict, binary: bytes, index: int) -> np.ndarray:
    item = doc["accessors"][index]
    if item.get("sparse"):
        raise ValueError("Sparse accessors are unsupported")
    view = doc["bufferViews"][item["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("External buffers are unsupported")
    dtypes = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = np.dtype(dtypes[item["componentType"]])
    width = widths[item["type"]]
    offset = view.get("byteOffset", 0) + item.get("byteOffset", 0)
    stride = view.get("byteStride", width * dtype.itemsize)
    count = int(item["count"])
    end = offset + (count - 1) * stride + width * dtype.itemsize if count else offset
    if offset < 0 or stride < width * dtype.itemsize or end > len(binary) or end > view.get("byteOffset", 0) + view["byteLength"]:
        raise ValueError("Accessor exceeds its buffer view")
    return np.ndarray((count, width), dtype=dtype, buffer=binary, offset=offset, strides=(stride, dtype.itemsize)).copy()


def crease_fan_normals(position: np.ndarray, indices: np.ndarray, angle: float = 45.0) -> tuple[np.ndarray, dict]:
    position = np.asarray(position, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if not 0 < angle < 180 or not len(indices) or not np.isfinite(position).all():
        raise ValueError("Invalid positions, triangles or crease angle")
    if indices.min() < 0 or indices.max() >= len(position):
        raise ValueError("Triangle index exceeds positions")
    if len(np.unique(indices)) != indices.size:
        raise ValueError("Normal-only conservative copy requires unique expanded corner indices; vertex splitting would change old geometry accessors")
    unique, welded = np.unique(position, axis=0, return_inverse=True)
    faces = welded[indices]
    triangles = position[indices]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    face_normals = cross / np.maximum(lengths[:, None], 1e-30)
    degenerate = lengths <= 1e-25
    face_normals[degenerate] = [0, 0, 1]
    count = len(faces)
    # Edge array order and corresponding flattened corner-node IDs agree.
    endpoints = [(0, 1), (1, 2), (2, 0)]
    edges = np.vstack([faces[:, pair] for pair in endpoints])
    corner_nodes = np.vstack([np.column_stack([np.arange(count) * 3 + a, np.arange(count) * 3 + b]) for a, b in endpoints])
    sort_endpoints = np.argsort(edges, axis=1, kind="stable")
    edges = np.take_along_axis(edges, sort_endpoints, axis=1)
    corner_nodes = np.take_along_axis(corner_nodes, sort_endpoints, axis=1)
    _unique_edges, inverse, edge_counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(edge_counts)[:-1]]
    manifold_starts = starts[edge_counts == 2]
    left, right = order[manifold_starts], order[manifold_starts + 1]
    left_face, right_face = corner_nodes[left, 0] // 3, corner_nodes[right, 0] // 3
    eligible = (left_face != right_face) & ~degenerate[left_face] & ~degenerate[right_face]
    eligible &= np.sum(face_normals[left_face] * face_normals[right_face], axis=1) >= np.cos(np.deg2rad(angle))
    left, right = left[eligible], right[eligible]
    row, col = corner_nodes[left].reshape(-1), corner_nodes[right].reshape(-1)
    graph = sparse.coo_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(3 * count, 3 * count)).tocsr()
    fan_count, labels = connected_components(graph, directed=False)
    weighted_normals = np.repeat(cross, 3, axis=0)
    sums = np.column_stack([np.bincount(labels, weights=weighted_normals[:, axis], minlength=fan_count) for axis in range(3)])
    norms = np.linalg.norm(sums, axis=1)
    sums /= np.maximum(norms[:, None], 1e-30)
    invalid = norms <= 1e-25
    sums[invalid] = [0, 0, 1]
    normals = np.zeros_like(position, dtype=np.float32)
    normals[indices.reshape(-1)] = sums[labels].astype(np.float32)
    unused = np.linalg.norm(normals, axis=1) < 1e-10
    normals[unused] = [0, 0, 1]
    return normals, {
        "crease_degrees": angle, "triangles": count, "corner_vertices": len(position),
        "unique_geometric_positions": len(unique), "edge_connected_corner_fans": int(fan_count),
        "smooth_manifold_edge_connections": len(left), "nonmanifold_edges_not_smoothed": int((edge_counts > 2).sum()),
        "degenerate_faces": int(degenerate.sum()), "unused_vertices": int(unused.sum()),
        "maximum_unit_length_error": float(np.abs(np.linalg.norm(normals, axis=1) - 1).max()),
        "method": "exact-position weld, shared-manifold-edge connected fans with crease threshold, area-weighted fan normals; point-only contacts remain separate",
    }


def primitive_list(doc):
    return [primitive for mesh in doc["meshes"] for primitive in mesh["primitives"]]


def encoded_glb(doc, binary):
    encoded = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    return struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(encoded), 0x4E4F534A) + encoded + struct.pack("<II", len(binary), 0x004E4942) + binary


def append_normals(source: Path, destination: Path, angle=45.0) -> list[dict]:
    if destination.exists() or source.resolve() == destination.resolve():
        raise FileExistsError("Normal copy must use a new destination")
    doc, binary = load_glb(source)
    doc = copy.deepcopy(doc)
    summaries = []
    for primitive in primitive_list(doc):
        if primitive.get("mode", 4) != 4 or "NORMAL" in primitive["attributes"]:
            raise ValueError("Expected triangle primitives without existing NORMAL")
        position = accessor(doc, binary, primitive["attributes"]["POSITION"])
        indices = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
        normals, summary = crease_fan_normals(position, indices, angle)
        payload = normals.astype("<f4").tobytes()
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(payload), "target": 34962})
        acc = len(doc["accessors"])
        doc["accessors"].append({"bufferView": view, "componentType": 5126, "count": len(position), "type": "VEC3"})
        primitive["attributes"]["NORMAL"] = acc
        binary += payload
        summaries.append(summary)
    doc["buffers"][0]["byteLength"] = len(binary)
    destination.write_bytes(encoded_glb(doc, binary))
    return summaries


def validate_normal_only(source: Path, candidate: Path, angle=45.0) -> dict:
    source_doc, source_bin = load_glb(source)
    candidate_doc, candidate_bin = load_glb(candidate)
    if candidate_bin[:len(source_bin)] != source_bin:
        raise ValueError("Original BIN prefix changed, including positions/indices/UVs/embedded images")
    clean = copy.deepcopy(candidate_doc)
    source_primitives, candidate_primitives = primitive_list(source_doc), primitive_list(clean)
    if len(source_primitives) != len(candidate_primitives):
        raise ValueError("Primitive count changed")
    if len(candidate_doc["accessors"]) != len(source_doc["accessors"]) + len(source_primitives) or len(candidate_doc["bufferViews"]) != len(source_doc["bufferViews"]) + len(source_primitives):
        raise ValueError("Expected exactly one appended normal accessor/view per primitive")
    summaries = []
    expected_normal_offset = len(source_bin)
    for old, new in zip(source_primitives, candidate_primitives):
        if "NORMAL" in old["attributes"] or "NORMAL" not in new["attributes"]:
            raise ValueError("Expected addition of NORMAL only")
        normal_accessor = new["attributes"].pop("NORMAL")
        if normal_accessor < len(source_doc["accessors"]):
            raise ValueError("NORMAL must use a newly appended accessor")
        normal_entry = candidate_doc["accessors"][normal_accessor]
        normal_view = candidate_doc["bufferViews"][normal_entry["bufferView"]]
        if normal_view.get("byteOffset", 0) < len(source_bin):
            raise ValueError("NORMAL payload overlaps the original BIN prefix")
        position = accessor(source_doc, source_bin, old["attributes"]["POSITION"])
        indices = accessor(source_doc, source_bin, old["indices"]).reshape(-1, 3)
        expected, summary = crease_fan_normals(position, indices, angle)
        actual = accessor(candidate_doc, candidate_bin, normal_accessor)
        if normal_view.get("byteOffset", 0) != expected_normal_offset or normal_view["byteLength"] != expected.nbytes or normal_entry.get("byteOffset", 0) != 0:
            raise ValueError("Unexpected gap or non-normal data in appended payload")
        expected_normal_offset += expected.nbytes
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=2e-6, rtol=1e-6):
            raise ValueError("Normals differ from the specified crease-aware edge-connected fan algorithm")
        if float(np.max(np.abs(np.linalg.norm(actual, axis=1) - 1))) > 1e-5:
            raise ValueError("Normals are not finite unit vectors")
        for semantic, index in old["attributes"].items():
            if not np.array_equal(accessor(source_doc, source_bin, index), accessor(candidate_doc, candidate_bin, new["attributes"][semantic])):
                raise ValueError(f"Original attribute changed: {semantic}")
        if not np.array_equal(accessor(source_doc, source_bin, old["indices"]), accessor(candidate_doc, candidate_bin, new["indices"])):
            raise ValueError("Triangle indices changed")
        summaries.append(summary)
    if expected_normal_offset != len(candidate_bin) or candidate_doc["buffers"][0]["byteLength"] != len(candidate_bin):
        raise ValueError("Unexpected appended BIN data beyond normals")
    clean["accessors"] = clean["accessors"][:len(source_doc["accessors"])]
    clean["bufferViews"] = clean["bufferViews"][:len(source_doc["bufferViews"])]
    clean["buffers"][0]["byteLength"] = source_doc["buffers"][0]["byteLength"]
    if clean != source_doc:
        raise ValueError("GLB JSON changed beyond appended NORMAL declarations and buffer length")
    return {
        "schema": "re3d-scan9-explicit-normal-only-validation-v1", "status": "passed",
        "source": {"path": str(source.resolve()), "sha256": sha256(source)},
        "candidate": {"path": str(candidate.resolve()), "sha256": sha256(candidate)},
        "original_bin_prefix_unchanged": True, "original_bin_prefix_bytes": len(source_bin),
        "positions_indices_uvs_embedded_images_materials_and_scene_transforms_unchanged": True,
        "json_only_adds_normals_and_buffer_length": True, "changes_geometry": False,
        "normal_generation": summaries,
        "scope": "Display-only copy of this exact source GLB; no real depth/geometry pit repair. If source is a local-seam texture candidate, that candidate's own texture is retained.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New validation/output directory")
    parser.add_argument("--candidate", type=Path, help="Validate an existing independent copy instead of creating one")
    parser.add_argument("--crease-degrees", type=float, default=45.0)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Keep previous normal validation results")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    original_hash = sha256(args.source)
    candidate = args.candidate or args.output / "mesh.glb"
    if args.candidate is None:
        append_normals(args.source, candidate, args.crease_degrees)
    result = validate_normal_only(args.source, candidate, args.crease_degrees)
    if original_hash != sha256(args.source):
        raise RuntimeError("Source GLB changed during independent normal validation")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["source_hash_unchanged_during_validation"] = True
    (args.output / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "candidate": str(candidate), "seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
