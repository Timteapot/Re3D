from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_scan9_normals as normal


def expanded(triangles):
    positions = np.asarray(triangles, dtype=np.float32).reshape(-1, 3)
    return positions, np.arange(len(positions)).reshape(-1, 3)


def minimal_glb(path):
    position, index = expanded([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, 0], [0, -1, 0.2]]])
    uv = np.tile(np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4"), (2, 1))
    payloads = [position.astype("<f4").tobytes(), uv.tobytes(), index.astype("<u4").tobytes(), b"embedded_image_bytes"]
    views, binary = [], b""
    for payload in payloads:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(payload)})
        binary += payload + b"\0" * (-len(payload) % 4)
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": [{"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": len(position)}, {"bufferView": 1, "componentType": 5126, "type": "VEC2", "count": len(uv)}, {"bufferView": 2, "componentType": 5125, "type": "SCALAR", "count": index.size}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}], "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}}], "images": [{"bufferView": 3, "mimeType": "image/png"}], "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}
    path.write_bytes(normal.encoded_glb(doc, binary))


class EdgeFanNormalTests(unittest.TestCase):
    def test_uv_expanded_shared_edge_smooths_mild_angle(self):
        p, f = expanded([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, 0], [0, -1, 0.2]]])
        n, info = normal.crease_fan_normals(p, f, 45)
        np.testing.assert_allclose(n[0], n[4])
        np.testing.assert_allclose(n[1], n[3])
        self.assertGreater(abs(n[0, 1]), 0.01)
        self.assertEqual(info["smooth_manifold_edge_connections"], 1)

    def test_ninety_degree_edge_remains_sharp(self):
        p, f = expanded([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, 0], [0, 0, 1]]])
        n, info = normal.crease_fan_normals(p, f, 45)
        np.testing.assert_allclose(n[0], [0, 0, 1])
        np.testing.assert_allclose(n[4], [0, 1, 0])
        self.assertEqual(info["smooth_manifold_edge_connections"], 0)

    def test_point_touching_shells_never_share_normals_even_at_small_angle(self):
        p, f = expanded([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [-1, 0, 0], [0, -1, 0.2]]])
        n, info = normal.crease_fan_normals(p, f, 45)
        np.testing.assert_allclose(n[0], [0, 0, 1])
        self.assertGreater(np.linalg.norm(n[0] - n[3]), 0.1)
        self.assertEqual(info["smooth_manifold_edge_connections"], 0)

    def test_shared_indices_require_geometry_changing_split_and_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique expanded corner"):
            normal.crease_fan_normals(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0.2]]), np.array([[0, 1, 2], [1, 0, 3]]))


class GlbProofTests(unittest.TestCase):
    def test_independent_copy_preserves_bin_materials_uv_indices_and_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "source.glb", root / "normal.glb"
            minimal_glb(source)
            source_hash = normal.sha256(source)
            normal.append_normals(source, candidate)
            report = normal.validate_normal_only(source, candidate)
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["changes_geometry"])
            self.assertEqual(normal.sha256(source), source_hash)
            old_doc, old_bin = normal.load_glb(source)
            new_doc, new_bin = normal.load_glb(candidate)
            self.assertEqual(new_bin[:len(old_bin)], old_bin)
            self.assertEqual(new_doc["materials"], old_doc["materials"])

    def test_geometry_tamper_is_rejected_by_original_bin_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "source.glb", root / "normal.glb"
            minimal_glb(source)
            normal.append_normals(source, candidate)
            doc, binary = normal.load_glb(candidate)
            changed = bytearray(binary)
            changed[0] ^= 1
            candidate.write_bytes(normal.encoded_glb(doc, bytes(changed)))
            with self.assertRaisesRegex(ValueError, "BIN prefix"):
                normal.validate_normal_only(source, candidate)

    def test_material_change_is_rejected_even_with_identical_geometry_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "source.glb", root / "normal.glb"
            minimal_glb(source)
            normal.append_normals(source, candidate)
            doc, binary = normal.load_glb(candidate)
            doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0] = 0.5
            candidate.write_bytes(normal.encoded_glb(doc, binary))
            with self.assertRaisesRegex(ValueError, "GLB JSON changed"):
                normal.validate_normal_only(source, candidate)


if __name__ == "__main__":
    unittest.main()
