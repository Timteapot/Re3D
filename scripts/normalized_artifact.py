"""Strict single-atlas OBJ -> GLB export with original image bytes.

The receipt is the publication marker.  No image encoder and no mesh repair,
welding, triangulation or implicit normal generation is used.  Public identity
and receipt helpers only hash files/metadata; they never decode photographs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import uuid

import numpy as np
from PIL import Image


EXPORT_POLICY_VERSION = "native-atlas-glb-v1"
MANIFEST_SCHEMA = "re3d-normalized-openmvs-artifact-v2"
MANIFEST_NAME = "artifact_manifest.json"
ROOT = Path(__file__).resolve().parents[1]


def file_record(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _policy(normal_policy, obj_copy):
    if normal_policy not in ("preserve", "crease45") or obj_copy not in ("copy", "hardlink"):
        raise ValueError("normal_policy=preserve|crease45; obj_copy=copy|hardlink")
    return {"version": EXPORT_POLICY_VERSION, "normal_policy": normal_policy, "obj_copy": obj_copy,
        "image_policy": "original JPEG/PNG bytes once; preserve PNG alpha and MTL opacity",
        "geometry_policy": "triangles only; expand original corners without welding or reordering; float32 attributes/uint32 indices",
        "source_NORMAL_unit_tolerance": 1e-4, "single_material_single_diffuse_atlas": True}


def build_normalization_identity(obj, mtl, texture, *, normal_policy="preserve", obj_copy="copy"):
    """Hash the request and export implementation; no PIL image decode/mesh load."""
    policy = _policy(normal_policy, obj_copy)
    dependencies = [Path(__file__), Path(__file__).with_name("normalize_openmvs_output.py")]
    if normal_policy == "crease45":
        dependencies.append(Path(__file__).with_name("validate_scan9_normals.py"))
    return {"export_policy_version": EXPORT_POLICY_VERSION, "policy": policy,
        "inputs": {name: file_record(path) for name, path in (("obj", obj), ("mtl", mtl), ("texture", texture))},
        "implementation_records": [file_record(path) for path in dependencies]}


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_receipt(output, expected_identity=None, *, verify_hashes=True):
    """Validate a NEW receipt, identity and complete output hashes, without decode.

    Legacy/partial/policy-mismatched outputs require a new Scene/output revision.
    This function never rewrites a manifest or an artifact.
    """
    output = Path(output).resolve(strict=True)
    path = output / MANIFEST_NAME
    if not path.is_file():
        raise ValueError("Missing completed export receipt; use a new Scene/output revision")
    data = _load_json(path)
    if (data.get("schema") != MANIFEST_SCHEMA or data.get("export_policy_version") != EXPORT_POLICY_VERSION
            or data.get("status") != "completed"):
        raise ValueError("Legacy/unsupported export receipt; use a new Scene/output revision")
    if data.get("identity_sha256") != object_hash(data.get("identity")):
        raise ValueError("Invalid export identity digest")
    if (data["identity"].get("export_policy_version") != EXPORT_POLICY_VERSION
            or data.get("policy") != _policy(data.get("policy", {}).get("normal_policy"), data.get("policy", {}).get("obj_copy"))):
        raise ValueError("Unsupported export policy; use a new Scene/output revision")
    if expected_identity is not None and data["identity"] != expected_identity:
        raise ValueError("Input or export policy changed; use a new Scene/output revision")
    if (data.get("policy") != data["identity"].get("policy") or data.get("inputs") != data["identity"].get("inputs")
            or data.get("implementation_records") != data["identity"].get("implementation_records")):
        raise ValueError("Receipt identity/policy fields disagree")
    outputs = data.get("outputs", {})
    if set(outputs) != {"obj", "mtl", "texture", "glb"}:
        raise ValueError("Incomplete export output records")
    for key, saved in outputs.items():
        artifact = Path(saved["path"]).resolve(strict=True)
        if artifact.parent != output or str(artifact) != data.get(key):
            raise ValueError("Output path escapes the receipt directory or differs from legacy path key")
        if not artifact.is_file() or artifact.stat().st_size != saved["bytes"]:
            raise ValueError("Export output size differs: " + str(artifact))
        if verify_hashes and file_record(artifact) != saved:
            raise ValueError("Export output hash differs: " + str(artifact))
    return data


def _reference(text):
    value = text.strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    if not value or value.startswith("-"):
        raise ValueError("Empty/option-bearing texture reference unsupported")
    return value


def read_single_mtl(path, texture):
    materials, maps, name = [], [], None
    kd, opacity, exponent = [1., 1., 1.], None, 1.
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        fields = raw.split()
        if not fields or fields[0].startswith("#"):
            continue
        key = fields[0]
        if key == "newmtl":
            name = " ".join(fields[1:]); materials.append(name)
        elif key.startswith("map_") or key in ("bump", "disp", "decal", "norm", "refl"):
            if key != "map_Kd":
                raise ValueError("Additional material maps unsupported; do not collapse multiple maps/atlases")
            maps.append((Path(path).parent / _reference(raw.split(maxsplit=1)[1])).resolve(strict=True))
        elif key == "Kd":
            if len(fields) != 4: raise ValueError("Require RGB Kd")
            kd = list(map(float, fields[1:]))
        elif key in ("d", "Tr"):
            if len(fields) != 2: raise ValueError("Unsupported material opacity declaration")
            value = float(fields[1]); value = value if key == "d" else 1 - value
            if opacity is not None and abs(opacity - value) > 1e-8:
                raise ValueError("Conflicting d/Tr opacity; no silent opacity override")
            opacity = value
        elif key == "Ns":
            exponent = float(fields[1])
    opacity = 1. if opacity is None else opacity
    if (len(materials) != 1 or not materials[0] or len(maps) != 1 or maps[0] != Path(texture).resolve(strict=True)
            or not np.isfinite(kd + [opacity, exponent]).all() or any(x < 0 or x > 1 for x in kd + [opacity]) or exponent < 0):
        raise ValueError("Require exactly one material with one explicitly bound supplied atlas and valid Kd/opacity")
    return {"name": materials[0], "Kd": kd, "opacity": opacity, "Ns": exponent}


def read_obj(path, mtl, material_name):
    vertices, texcoords, normals, faces, uv_ids, normal_ids = [], [], [], [], [], []
    mtls, used = [], set(); current = None
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, raw in enumerate(stream, 1):
            fields = raw.split()
            if not fields or fields[0].startswith("#"): continue
            key = fields[0]
            if key == "mtllib":
                mtls.append((Path(path).parent / _reference(raw.split(maxsplit=1)[1])).resolve(strict=True))
            elif key == "usemtl":
                current = " ".join(fields[1:]); used.add(current)
            elif key in ("v", "vt", "vn"):
                required = 3 if key == "vt" else 4
                if len(fields) != required: raise ValueError(f"Unsupported {key} arity at OBJ line {number}")
                target = vertices if key == "v" else texcoords if key == "vt" else normals
                target.append(tuple(map(float, fields[1:])))
            elif key == "f":
                if len(fields) != 4 or current != material_name:
                    raise ValueError(f"Require material-bound triangles at OBJ line {number}; no silent triangulation")
                vi, ti, ni = [], [], []
                for corner in fields[1:]:
                    parts = corner.split("/")
                    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
                        raise ValueError("Every triangle corner requires position and UV")
                    def index(value, count):
                        integer = int(value); result = integer - 1 if integer > 0 else count + integer
                        if integer == 0 or not 0 <= result < count: raise ValueError("OBJ index out of range")
                        return result
                    vi.append(index(parts[0], len(vertices))); ti.append(index(parts[1], len(texcoords)))
                    ni.append(index(parts[2], len(normals)) if len(parts) == 3 and parts[2] else -1)
                faces.append(vi); uv_ids.append(ti); normal_ids.append(ni)
            elif key not in ("o", "g", "s"):
                raise ValueError(f"Unsupported OBJ declaration {key!r}; no silent topology/material conversion")
    if mtls != [Path(mtl).resolve(strict=True)] or used != {material_name}:
        raise ValueError("OBJ must explicitly bind exactly the supplied MTL and its single material")
    vertex = np.asarray(vertices, np.float64).reshape(-1, 3); face = np.asarray(faces, np.int64).reshape(-1, 3)
    uv = np.asarray(texcoords, np.float64).reshape(-1, 2); ni = np.asarray(normal_ids, np.int64).reshape(-1, 3)
    if not len(face) or not np.isfinite(vertex).all() or not np.isfinite(uv).all(): raise ValueError("Empty/nonfinite OBJ")
    if np.any((ni >= 0).any(axis=1) != (ni >= 0).all(axis=1)) or ((ni >= 0).any() and (ni < 0).any()):
        raise ValueError("Partial source NORMAL coverage unsupported; preserve complete normals or detect missing")
    normal = None
    if (ni >= 0).any():
        values = np.asarray(normals, np.float64).reshape(-1, 3)
        normal = values[ni].reshape(-1, 3).astype("<f4")
        if not np.isfinite(normal).all() or np.max(np.abs(np.linalg.norm(normal, axis=1) - 1)) > 1e-4:
            raise ValueError("Source normals are not finite unit vectors within declared tolerance; no silent repair")
    position = vertex[face].reshape(-1, 3).astype("<f4")
    uv_corner = uv[np.asarray(uv_ids, np.int64)].reshape(-1, 2).copy()
    uv_corner[:, 1] = 1 - uv_corner[:, 1]
    uv_corner = uv_corner.astype("<f4")
    if not np.isfinite(position).all() or not np.isfinite(uv_corner).all() or len(position) > np.iinfo(np.uint32).max:
        raise ValueError("Geometry/UV overflows supported GLB float32/uint32 encoding")
    return position, uv_corner, normal, {"source_vertices": len(vertex), "faces": len(face),
        "expanded_vertices": len(position), "source_normal_present": normal is not None,
        "maximum_position_float32_quantization": float(np.max(np.abs(position.astype(np.float64) - vertex[face].reshape(-1, 3)))),
        "winding_and_face_order_preserved": True, "OBJ_bottom_left_to_GLB_top_left_UV": True}


def image_info(path):
    with Image.open(path) as probe:
        probe.verify()
    with Image.open(path) as image:
        if image.getexif().get(274, 1) not in (None, 1): raise ValueError("Non-upright image orientation unsupported")
        if image.format == "JPEG" and image.mode in ("RGB", "L"):
            mime, suffix = "image/jpeg", ".jpg"
            if Path(path).suffix.lower() not in (".jpg", ".jpeg"): raise ValueError("JPEG bytes/extension mismatch")
        elif image.format == "PNG" and image.mode in ("1", "P", "L", "LA", "RGB", "RGBA"):
            mime, suffix = "image/png", ".png"
            if Path(path).suffix.lower() != ".png": raise ValueError("PNG bytes/extension mismatch")
        else:
            raise ValueError("Support upright JPEG RGB/L or standard PNG (including RGBA/palette alpha) only")
        result = {"mime": mime, "suffix": suffix, "width": image.width, "height": image.height, "mode": image.mode,
                  "has_alpha": image.mode in ("RGBA", "LA") or "transparency" in image.info}
        return result


def pack_glb(document, binary):
    text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8"); text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4); total = 28 + len(text) + len(binary)
    if total > np.iinfo(np.uint32).max: raise ValueError("GLB exceeds 4GiB container")
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(binary), 0x004E4942) + binary


def parse_glb(data):
    if len(data) < 28 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Require complete GLB2")
    length, kind = struct.unpack_from("<II", data, 12); start = 20; end = start + length
    if kind != 0x4E4F534A or length % 4 or end + 8 > len(data): raise ValueError("Invalid JSON chunk")
    size, kind = struct.unpack_from("<II", data, end)
    if kind != 0x004E4942 or size % 4 or end + 8 + size != len(data): raise ValueError("Require one JSON and one BIN chunk")
    return json.loads(data[start:end]), data[end + 8:]


def build_glb(position, uv, normal, material, atlas, info):
    binary = bytearray(); views, accessors = [], []
    def payload(raw, target=None):
        binary.extend(b"\0" * (-len(binary) % 4)); offset = len(binary); binary.extend(raw)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None: view["target"] = target
        views.append(view); return len(views) - 1
    def attribute(array, kind):
        view = payload(array.tobytes(), 34962); item = {"bufferView": view, "componentType": 5126, "count": len(array), "type": kind}
        if kind == "VEC3" and len(accessors) == 0: item.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        accessors.append(item); return len(accessors) - 1
    attributes = {"POSITION": attribute(position, "VEC3"), "TEXCOORD_0": attribute(uv, "VEC2")}
    if normal is not None: attributes["NORMAL"] = attribute(normal, "VEC3")
    index_view = payload(np.arange(len(position), dtype="<u4").tobytes(), 34963)
    index = len(accessors); accessors.append({"bufferView": index_view, "componentType": 5125, "count": len(position), "type": "SCALAR"})
    image_view = payload(atlas)
    alpha = "BLEND" if info["has_alpha"] or material["opacity"] < 1 else "OPAQUE"
    document = {"asset": {"version": "2.0", "generator": EXPORT_POLICY_VERSION}, "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views, "accessors": accessors, "images": [{"bufferView": image_view, "mimeType": info["mime"]}],
        "textures": [{"source": 0}], "materials": [{"name": material["name"], "alphaMode": alpha,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": material["Kd"] + [material["opacity"]],
                "metallicFactor": 0., "roughnessFactor": float((2 / (material["Ns"] + 2)) ** .25)}}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": index, "material": 0, "mode": 4}]}],
        "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}
    return pack_glb(document, bytes(binary)), alpha


def _normalized_obj(source, target, obj_copy):
    if obj_copy == "hardlink":
        declarations = []
        with Path(source).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.split()[:1] == ["mtllib"]: declarations.append(line.strip())
        if declarations != ["mtllib mesh.mtl"]:
            raise ValueError("hardlink requires source already declaring exactly mtllib mesh.mtl; use copy")
        os.link(source, target); return
    with Path(source).open(encoding="utf-8-sig") as src, Path(target).open("x", encoding="utf-8", newline="\n") as dst:
        for line in src:
            dst.write("mtllib mesh.mtl\n" if line.split()[:1] == ["mtllib"] else line.rstrip("\r\n") + "\n")


def normalize(obj, mtl, texture, output, *, normal_policy="preserve", obj_copy="copy"):
    identity = build_normalization_identity(obj, mtl, texture, normal_policy=normal_policy, obj_copy=obj_copy)
    obj, mtl, texture = (Path(identity["inputs"][key]["path"]) for key in ("obj", "mtl", "texture"))
    output = Path(output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    if (len({obj, mtl, texture}) != 3 or any(path.is_relative_to(output) for path in (obj, mtl, texture))
            or any(os.path.samefile(a, b) for a, b in ((obj, mtl), (obj, texture), (mtl, texture)))):
        raise ValueError("Source inputs must be distinct and outside the output target")
    if output.exists() and not output.is_dir(): raise ValueError("Output target must be a directory")
    if output.exists() and any(output.iterdir()):
        data = validate_receipt(output, identity)
        return {**data, "normalization_action": "skipped_identical_verified"}
    lock = output.parent / ("." + output.name + ".normalize.lock")
    with lock.open("x", encoding="ascii") as stream: stream.write(str(os.getpid()))
    stage = output.parent / ("." + output.name + ".normalize-" + uuid.uuid4().hex)
    try:
        if output.exists() and any(output.iterdir()): raise ValueError("Output appeared concurrently; choose a new revision")
        material = read_single_mtl(mtl, texture); info = image_info(texture); atlas = texture.read_bytes()
        position, uv, normal, geometry = read_obj(obj, mtl, material["name"])
        action = "preserved" if normal is not None else "missing_detected"
        normal_extra = None
        if normal is None and normal_policy == "crease45":
            from validate_scan9_normals import crease_fan_normals
            normal, normal_extra = crease_fan_normals(position, np.arange(len(position)).reshape(-1, 3), 45.)
            action = "generated_crease45_opt_in"
        packed, alpha_mode = build_glb(position, uv, normal, material, atlas, info)
        doc, binary = parse_glb(packed); image_view = doc["bufferViews"][doc["images"][0]["bufferView"]]
        embedded = binary[image_view["byteOffset"]:image_view["byteOffset"] + image_view["byteLength"]]
        if embedded != atlas: raise ValueError("Embedded atlas bytes changed")
        stage.mkdir()
        _normalized_obj(obj, stage / "mesh.obj", obj_copy)
        (stage / "mesh.mtl").write_text("\n".join(("map_Kd texture" + info["suffix"] if raw.split()[:1] == ["map_Kd"] else raw)
            for raw in mtl.read_text(encoding="utf-8-sig").splitlines()) + "\n", encoding="utf-8")
        (stage / ("texture" + info["suffix"])).write_bytes(atlas); (stage / "mesh.glb").write_bytes(packed)
        outputs = {}
        for key, name in (("obj", "mesh.obj"), ("mtl", "mesh.mtl"), ("texture", "texture" + info["suffix"]), ("glb", "mesh.glb")):
            outputs[key] = {**file_record(stage / name), "path": str(output / name)}
        data = {"schema": MANIFEST_SCHEMA, "status": "completed", "export_policy_version": EXPORT_POLICY_VERSION,
            "identity": identity, "identity_sha256": object_hash(identity), "inputs": identity["inputs"], "policy": identity["policy"],
            "implementation_records": identity["implementation_records"], "outputs": outputs,
            **{key: value["path"] for key, value in outputs.items()},
            **{"source_" + key: value["path"] for key, value in identity["inputs"].items()},
            "texture_info": {**info, "alphaMode": alpha_mode, "original_bytes_embedded_once": True,
                "embedded_sha256": hashlib.sha256(embedded).hexdigest(), "embedded_bytes": len(embedded), "image_reencoded": False},
            "geometry": geometry, "normals": {"source_present": geometry["source_normal_present"], "action": action,
                "glb_present": normal is not None, "policy": normal_policy,
                "payload_sha256": hashlib.sha256(normal.astype("<f4").tobytes()).hexdigest() if normal is not None else None,
                "generation": normal_extra}, "publication": "complete sibling staging directory atomically renamed; manifest is final marker"}
        (stage / MANIFEST_NAME).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if build_normalization_identity(obj, mtl, texture, normal_policy=normal_policy, obj_copy=obj_copy) != identity:
            raise ValueError("Input or export implementation changed during normalization")
        if output.exists(): output.rmdir()  # Only empty output scaffold is replaceable.
        stage.rename(output)
        return validate_receipt(output, identity)
    finally:
        # No recursive deletion: remove only our known private staging files.
        if (stage.is_dir() and not stage.is_symlink() and stage.resolve().parent == output.parent.resolve()
                and stage.name.startswith("." + output.name + ".normalize-")):
            for name in ("mesh.obj", "mesh.mtl", "mesh.glb", "texture.jpg", "texture.png", MANIFEST_NAME):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()
        lock.unlink(missing_ok=True)


def accessor(document, binary, index):
    item = document["accessors"][index]
    if item.get("sparse"): raise ValueError("Sparse accessor unsupported")
    view = document["bufferViews"][item["bufferView"]]
    if view.get("buffer", 0) != 0: raise ValueError("External buffer unsupported")
    widths, dtypes = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}, {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    if item["type"] not in widths or item["componentType"] not in dtypes: raise ValueError("Unsupported accessor encoding")
    width, dtype = widths[item["type"]], np.dtype(dtypes[item["componentType"]])
    count = item["count"]; start = view.get("byteOffset", 0) + item.get("byteOffset", 0); stride = view.get("byteStride", width * dtype.itemsize)
    stop = start + (count - 1) * stride + width * dtype.itemsize if count else start
    if count < 0 or start < 0 or stride < width * dtype.itemsize or stop > len(binary) or stop > view.get("byteOffset", 0) + view["byteLength"]:
        raise ValueError("Accessor outside bufferView")
    return np.ndarray((count, width), dtype=dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize)).copy()


def validate_artifact(output, *, allow_legacy=True):
    """Read-only geometry/image/NORMAL validation; legacy loss is disclosed."""
    output = Path(output).resolve(strict=True); manifest = _load_json(output / MANIFEST_NAME)
    legacy = manifest.get("schema") != MANIFEST_SCHEMA
    if legacy:
        if not allow_legacy: raise ValueError("Legacy export requires a new Scene, not overwrite")
        for key in ("obj", "mtl", "texture", "glb"):
            if Path(manifest[key]).resolve(strict=True).parent != output: raise ValueError("Legacy output escapes directory")
    else:
        manifest = validate_receipt(output)
    paths = {key: Path(manifest[key]) for key in ("obj", "mtl", "texture", "glb")}
    material = read_single_mtl(paths["mtl"], paths["texture"])
    position, uv, source_normal, geometry = read_obj(paths["obj"], paths["mtl"], material["name"])
    info = image_info(paths["texture"]); atlas = paths["texture"].read_bytes()
    document, binary = parse_glb(paths["glb"].read_bytes()); declared = document.get("buffers", [])
    if len(declared) != 1 or "uri" in declared[0] or not 0 <= len(binary) - declared[0]["byteLength"] <= 3: raise ValueError("Invalid embedded BIN")
    primitives = [p for mesh in document.get("meshes", []) for p in mesh.get("primitives", [])]
    if len(primitives) != 1 or primitives[0].get("mode", 4) != 4: raise ValueError("Require one textured triangle primitive")
    primitive = primitives[0]; actual_position = accessor(document, binary, primitive["attributes"]["POSITION"])
    actual_uv = accessor(document, binary, primitive["attributes"]["TEXCOORD_0"])
    indices = accessor(document, binary, primitive["indices"]).reshape(-1)
    if len(indices) != geometry["faces"] * 3 or not len(indices) or indices.max() >= len(actual_position): raise ValueError("GLB topology/count differs from OBJ")
    images, textures = document.get("images", []), document.get("textures", [])
    if len(images) != 1 or len(textures) != 1 or textures[0].get("source") != 0 or "uri" in images[0]: raise ValueError("Require one embedded atlas")
    if images[0].get("mimeType") != info["mime"]: raise ValueError("Atlas MIME differs from actual format")
    view = document["bufferViews"][images[0]["bufferView"]]; start = view.get("byteOffset", 0)
    if view.get("buffer", 0) != 0 or start < 0 or view["byteLength"] < 1 or start + view["byteLength"] > declared[0]["byteLength"]: raise ValueError("Image outside BIN")
    embedded = binary[start:start + view["byteLength"]]; same = embedded == atlas
    normal_index = primitive["attributes"].get("NORMAL"); normal = None if normal_index is None else accessor(document, binary, normal_index)
    if normal is not None and (normal.shape != actual_position.shape or not np.isfinite(normal).all() or np.max(np.abs(np.linalg.norm(normal, axis=1) - 1)) > 1e-4): raise ValueError("Invalid GLB NORMAL")
    if not legacy:
        if not same: raise ValueError("Embedded JPEG/PNG bytes differ from native atlas")
        referenced = [primitive["indices"], *primitive["attributes"].values()]
        used_views = {document["accessors"][index]["bufferView"] for index in referenced} | {images[0]["bufferView"]}
        if len(referenced) != len(document["accessors"]) or used_views != set(range(len(document["bufferViews"]))):
            raise ValueError("Unused accessor/bufferView payload; redundant image storage unsupported")
        if not np.array_equal(actual_position, position) or not np.array_equal(actual_uv, uv) or not np.array_equal(indices, np.arange(len(position))): raise ValueError("GLB positions/UV/order differ from OBJ corners")
        expected_alpha = "BLEND" if info["has_alpha"] or material["opacity"] < 1 else "OPAQUE"
        gm = document["materials"][primitive["material"]]
        if (gm.get("alphaMode", "OPAQUE") != expected_alpha or gm["pbrMetallicRoughness"].get("baseColorFactor") != material["Kd"] + [material["opacity"]]
                or gm["pbrMetallicRoughness"].get("metallicFactor") != 0.): raise ValueError("Diffuse/Kd/opacity/alpha semantics differ")
        saved = manifest["normals"]
        if saved["glb_present"] != (normal is not None) or saved["source_present"] != (source_normal is not None): raise ValueError("NORMAL detection receipt disagrees")
        if source_normal is not None:
            if saved["action"] != "preserved" or not np.array_equal(normal, source_normal): raise ValueError("Existing source vn changed")
        elif manifest["policy"]["normal_policy"] == "preserve":
            if normal is not None or saved["action"] != "missing_detected": raise ValueError("Default silently generated NORMAL")
        elif normal is None or saved["action"] != "generated_crease45_opt_in": raise ValueError("Opt-in normal record differs")
        if normal is not None and hashlib.sha256(normal.astype("<f4").tobytes()).hexdigest() != saved["payload_sha256"]: raise ValueError("NORMAL payload hash differs")
        if (manifest["texture_info"]["mime"] != info["mime"] or manifest["texture_info"]["has_alpha"] != info["has_alpha"]
                or manifest["texture_info"]["embedded_sha256"] != hashlib.sha256(embedded).hexdigest()): raise ValueError("Texture receipt disagrees")
    return {"status": "pass", "legacy_manifest_read_only": legacy, "export_policy_version": manifest.get("export_policy_version"),
        "obj_vertices": geometry["source_vertices"], "obj_faces": geometry["faces"], "glb_vertices": len(actual_position), "glb_faces": len(indices) // 3,
        "texture_name": paths["texture"].name, "texture_mime": info["mime"], "texture_alpha": info["has_alpha"], "embedded_native_bytes_equal": same,
        "normal_present": normal is not None, "normal_action": manifest.get("normals", {}).get("action", "legacy_detected_present" if normal is not None else "legacy_detected_missing"),
        "legacy_note": "Legacy texture loss disclosed; no manifest/artifact rewritten" if legacy else None}
