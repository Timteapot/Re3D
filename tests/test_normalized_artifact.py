"""Synthetic export/receipt gates only: no retained scene/model is read."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import normalized_artifact as artifact


def fixture(root, *, rgba=False, normals=False, opacity="d 1", mtl_name="source.mtl"):
    source = root / "input"; source.mkdir()
    texture = source / ("atlas.png" if rgba else "atlas.jpg")
    yy, xx = np.mgrid[:9, :11]
    pixels = np.stack(((xx * 23 + yy * 5) % 256, (xx * 7 + yy * 29) % 256, (xx * 17 + yy * 11) % 256), axis=-1).astype(np.uint8)
    if rgba:
        pixels = np.concatenate((pixels, ((xx + yy) % 3 * 127).astype(np.uint8)[..., None]), axis=2)
        Image.fromarray(pixels).save(texture, format="PNG")
    else:
        Image.fromarray(pixels).save(texture, format="JPEG", quality=93, subsampling=0)
    mtl = source / mtl_name
    mtl.write_text("newmtl tile\nKd 0.2 0.4 0.6\nNs 1\n" + opacity + "\nmap_Kd " + texture.name + "\n", encoding="utf-8")
    obj = source / "native.obj"
    text = "mtllib " + mtl_name + "\n" + "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0.1\n" + "vt 0.12 0.21\nvt 0.93 0.17\nvt 0.08 0.89\nvt 0.91 0.87\n"
    if normals:
        text += "vn 0 0 1\nvn 0.6 0.8 0\nvn 0 1 0\n"
    text += "usemtl tile\n" + ("f 1/1/1 2/2/2 3/3/3\nf 3/3/3 2/2/2 4/4/1\n" if normals else "f 1/1 2/2 3/3\nf 3/3 2/2 4/4\n")
    obj.write_text(text, encoding="utf-8")
    return obj, mtl, texture


def embedded(folder):
    doc, binary = artifact.parse_glb((folder / "mesh.glb").read_bytes())
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    return doc, binary, binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]


class NormalizedArtifactTests(unittest.TestCase):
    def test_jpeg_payload_once_default_detects_missing_normals_and_verified_skip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root); output = root / "out"
            result = artifact.normalize(obj, mtl, texture, output)
            doc, binary, payload = embedded(output)
            self.assertEqual(payload, texture.read_bytes())
            self.assertEqual(binary.count(payload), 1)
            self.assertEqual(doc["images"][0]["mimeType"], "image/jpeg")
            self.assertNotIn("NORMAL", doc["meshes"][0]["primitives"][0]["attributes"])
            self.assertEqual(result["normals"]["action"], "missing_detected")
            self.assertEqual({p.name for p in output.iterdir()}, {"mesh.obj", "mesh.mtl", "texture.jpg", "mesh.glb", "artifact_manifest.json"})
            self.assertFalse(os.path.samefile(obj, output / "mesh.obj"))
            snapshots = {p.name: p.read_bytes() for p in output.iterdir()}
            skipped = artifact.normalize(obj, mtl, texture, output)
            self.assertEqual(skipped["normalization_action"], "skipped_identical_verified")
            self.assertEqual(snapshots, {p.name: p.read_bytes() for p in output.iterdir()})
            self.assertEqual(artifact.validate_artifact(output)["status"], "pass")

    def test_RGBA_Kd_opacity_and_existing_normal_UV_values_preserved(self):
        for opacity in ("d 0.4", "Tr 0.6"):
            with self.subTest(opacity=opacity), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); obj, mtl, texture = fixture(root, rgba=True, normals=True, opacity=opacity); output = root / "out"
                original = texture.read_bytes(); result = artifact.normalize(obj, mtl, texture, output)
                doc, binary, payload = embedded(output); primitive = doc["meshes"][0]["primitives"][0]
                self.assertEqual(payload, original); self.assertEqual(doc["images"][0]["mimeType"], "image/png")
                material = doc["materials"][0]
                self.assertEqual(material["alphaMode"], "BLEND")
                self.assertEqual(material["pbrMetallicRoughness"]["baseColorFactor"], [.2, .4, .6, .4])
                self.assertEqual(material["pbrMetallicRoughness"]["metallicFactor"], 0)
                actual = artifact.accessor(doc, binary, primitive["attributes"]["NORMAL"])
                expected = np.array([[0, 0, 1], [.6, .8, 0], [0, 1, 0], [0, 1, 0], [.6, .8, 0], [0, 0, 1]], dtype="<f4")
                np.testing.assert_array_equal(actual, expected)
                uv = np.array([[.12, .21], [.93, .17], [.08, .89], [.08, .89], [.93, .17], [.91, .87]])
                uv[:, 1] = 1 - uv[:, 1]
                np.testing.assert_array_equal(artifact.accessor(doc, binary, primitive["attributes"]["TEXCOORD_0"]), uv.astype("<f4"))
                self.assertEqual(result["normals"]["action"], "preserved")
                self.assertTrue(artifact.validate_artifact(output)["texture_alpha"])
                self.assertIn("texture.png", (output / "mesh.mtl").read_text())

    def test_missing_normals_45_is_opt_in_and_existing_normals_never_replaced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root); result = artifact.normalize(obj, mtl, texture, root / "out", normal_policy="crease45")
            self.assertEqual(result["normals"]["action"], "generated_crease45_opt_in")
            self.assertTrue(artifact.validate_artifact(root / "out")["normal_present"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root, normals=True); result = artifact.normalize(obj, mtl, texture, root / "out", normal_policy="crease45")
            self.assertEqual(result["normals"]["action"], "preserved")

    def test_unsupported_material_atlas_topology_and_partial_normals_guard(self):
        cases = ("multi_material", "multi_atlas", "quad", "partial_normal", "conflicting_opacity")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); obj, mtl, texture = fixture(root)
                if case == "multi_material": mtl.write_text(mtl.read_text() + "newmtl other\n")
                elif case == "multi_atlas": mtl.write_text(mtl.read_text() + "map_Kd " + texture.name + "\n")
                elif case == "quad": obj.write_text(obj.read_text().replace("f 1/1 2/2 3/3", "f 1/1 2/2 3/3 4/4"))
                elif case == "partial_normal": obj.write_text(obj.read_text().replace("usemtl", "vn 0 0 1\nusemtl").replace("f 1/1 2/2 3/3", "f 1/1/1 2/2 3/3"))
                else: mtl.write_text(mtl.read_text() + "Tr 1\n")
                original = [p.read_bytes() for p in (obj, mtl, texture)]
                with self.assertRaises((ValueError, OSError)): artifact.normalize(obj, mtl, texture, root / "out")
                self.assertEqual(original, [p.read_bytes() for p in (obj, mtl, texture)])
                self.assertFalse((root / "out/artifact_manifest.json").exists())
                self.assertFalse(list(root.glob(".out.normalize*")))

    def test_changed_identity_policy_legacy_partial_and_tamper_require_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root); output = root / "out"
            artifact.normalize(obj, mtl, texture, output); old = (output / "mesh.glb").read_bytes()
            with self.assertRaisesRegex(ValueError, "new Scene/output revision"):
                artifact.normalize(obj, mtl, texture, output, normal_policy="crease45")
            self.assertEqual(old, (output / "mesh.glb").read_bytes())
            with (output / "mesh.glb").open("ab") as stream: stream.write(b"tamper")
            with self.assertRaises(ValueError): artifact.validate_receipt(output)
        for mode in ("legacy", "partial"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); obj, mtl, texture = fixture(root); output = root / "out"; output.mkdir()
                (output / ("artifact_manifest.json" if mode == "legacy" else "mesh.glb")).write_text("{}")
                with self.assertRaises(ValueError): artifact.normalize(obj, mtl, texture, output)

    def test_atomic_failure_cleanup_and_source_output_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root); output = root / "out"; output.mkdir()
            identity = artifact.build_normalization_identity(obj, mtl, texture)
            with patch.object(artifact, "build_normalization_identity", side_effect=[identity, {**identity, "changed": True}]):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    artifact.normalize(obj, mtl, texture, output)
            self.assertEqual(list(output.iterdir()), [])
            self.assertFalse(list(root.glob(".out.normalize*")))
            with self.assertRaisesRegex(ValueError, "outside the output"):
                artifact.normalize(obj, mtl, texture, obj.parent)

    def test_hardlink_only_explicit_already_compatible_OBJ_and_no_link_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root, mtl_name="mesh.mtl"); before = obj.read_bytes()
            try:
                artifact.normalize(obj, mtl, texture, root / "out", obj_copy="hardlink")
            except PermissionError:
                # Some managed Windows filesystems deny CreateHardLink even
                # between writable paths.  Verify failure stayed atomic; the
                # portable copy default is covered independently.
                self.assertEqual(obj.read_bytes(), before)
                self.assertFalse((root / "out").exists())
                self.assertFalse(list(root.glob(".out.normalize*")))
                self.skipTest("Managed filesystem denies native hardlinks; copy default remains supported")
            self.assertTrue(os.path.samefile(obj, root / "out/mesh.obj")); self.assertEqual(before, obj.read_bytes())
            self.assertEqual(artifact.normalize(obj, mtl, texture, root / "out", obj_copy="hardlink")["normalization_action"], "skipped_identical_verified")

    def test_legacy_manifest_is_read_only_and_actual_texture_name_is_used(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); obj, mtl, texture = fixture(root, rgba=True); output = root / "out"
            manifest = artifact.normalize(obj, mtl, texture, output)
            legacy = {key: manifest[key] for key in ("obj", "mtl", "texture", "glb")}
            marker = output / "artifact_manifest.json"; marker.write_text(json.dumps(legacy)); saved = marker.read_bytes()
            result = artifact.validate_artifact(output)
            self.assertTrue(result["legacy_manifest_read_only"]); self.assertEqual(result["texture_name"], "texture.png")
            self.assertEqual(saved, marker.read_bytes())


if __name__ == "__main__": unittest.main()
