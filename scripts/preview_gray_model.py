"""Export a separate, untextured gray GLB from an existing Re3D model."""

import argparse
import json
from pathlib import Path

import numpy as np

from normalized_artifact import pack_glb
from validate_scan9_normals import accessor, crease_fan_normals, load_glb


def read_vector(document, binary, index, semantic):
    entry = document["accessors"][index]
    if entry["type"] != "VEC3" or entry["componentType"] != 5126:
        raise ValueError(f"{semantic} must be a float32 VEC3 accessor")
    values = accessor(document, binary, index)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{semantic} must contain finite values")
    return values


def make_preview(source, normal_policy):
    document, source_binary = load_glb(source)
    meshes = document.get("meshes", [])
    if len(meshes) != 1 or len(meshes[0]["primitives"]) != 1:
        raise ValueError("Expected one mesh with one primitive")
    primitive = meshes[0]["primitives"][0]
    if primitive.get("mode", 4) != 4 or "indices" not in primitive:
        raise ValueError("Expected indexed triangles")
    if primitive.get("targets") or any(document.get(key) for key in ("animations", "skins", "extensionsRequired")):
        raise ValueError("Expected a static mesh without morph targets or required extensions")

    source_attributes = primitive["attributes"]
    positions = read_vector(document, source_binary, source_attributes["POSITION"], "POSITION")
    index_entry = document["accessors"][primitive["indices"]]
    component_type = index_entry["componentType"]
    if index_entry["type"] != "SCALAR" or component_type not in (5121, 5123, 5125):
        raise ValueError("Expected unsigned integer triangle indices")
    indices = accessor(document, source_binary, primitive["indices"]).reshape(-1)
    if not len(indices) or len(indices) % 3 or int(indices.max()) >= len(positions):
        raise ValueError("Triangle indices must form complete faces within POSITION")

    normals = None
    normal_action = "missing_detected"
    if "NORMAL" in source_attributes:
        normals = read_vector(document, source_binary, source_attributes["NORMAL"], "NORMAL")
        if normals.shape != positions.shape:
            raise ValueError("NORMAL count must match POSITION")
        normal_action = "preserved"
    elif normal_policy == "crease45":
        normals, _ = crease_fan_normals(positions, indices.reshape(-1, 3))
        normals = normals.astype("<f4", copy=False)
        normal_action = "generated_crease45_opt_in"

    binary = bytearray()
    views, accessors = [], []

    def add(values, kind, component, target):
        binary.extend(b"\0" * (-len(binary) % 4))
        raw = values.tobytes()
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw), "target": target})
        binary.extend(raw)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(values), "type": kind})
        return len(accessors) - 1

    position_id = add(positions, "VEC3", 5126, 34962)
    accessors[position_id].update(min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist())
    attributes = {"POSITION": position_id}
    if normals is not None:
        attributes["NORMAL"] = add(normals, "VEC3", 5126, 34962)
    index_id = add(indices, "SCALAR", component_type, 34963)
    node_keys = {"mesh", "children", "matrix", "translation", "rotation", "scale", "name"}
    preview = {
        "asset": {"version": "2.0", "generator": "Re3D gray preview"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
        "materials": [{"name": "Neutral gray", "pbrMetallicRoughness": {
            "baseColorFactor": [0.55, 0.55, 0.55, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9,
        }}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": index_id, "material": 0, "mode": 4}]}],
        "nodes": [{key: value for key, value in node.items() if key in node_keys} for node in document["nodes"]],
        "scenes": document["scenes"],
    }
    if "scene" in document:
        preview["scene"] = document["scene"]
    return pack_glb(preview, bytes(binary)), normal_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing textured GLB")
    parser.add_argument("--output", type=Path, required=True, help="New .glb file for the gray preview")
    parser.add_argument("--normal-policy", choices=("preserve", "crease45"), default="preserve",
                        help="With crease45, generate display normals only when the source has none")
    args = parser.parse_args()

    source, output = args.source, args.output
    if source.suffix.lower() != ".glb" or output.suffix.lower() != ".glb":
        parser.error("Source and output must be .glb files")
    if source.resolve() == output.resolve() or output.exists() or output.is_symlink():
        parser.error("Choose a new output .glb path")

    created = False
    try:
        preview, action = make_preview(source, args.normal_policy)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            created = True
            stream.write(preview)
    except (OSError, ValueError, KeyError, IndexError) as error:
        if created:
            output.unlink(missing_ok=True)
        parser.error(str(error))
    print(json.dumps({"output": str(output.resolve()), "normal_action": action}))


if __name__ == "__main__":
    main()
