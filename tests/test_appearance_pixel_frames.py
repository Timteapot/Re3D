from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import appearance_pixel_frames as frames
import calibrate_multiview_appearance as appearance
import extract_colmap_cameras as exporter


class AppearancePixelFrameTests(unittest.TestCase):
    def test_known_pixel_radiance_and_ray_use_matching_coordinate_frames(self):
        k = np.array([[4., 0, 3.5], [0, 5., 2.5], [0, 0, 1.]])
        xyz = np.array([[0., 0., 2.], [.25, -.1, 2.]])
        projected = xyz @ k.T
        source_xy = projected[:, :2] / projected[:, 2:]
        array_xy = frames.camera_to_array_pixels(source_xy)
        np.testing.assert_array_equal(array_xy[0], [3, 2])
        yy, xx = np.mgrid[:6, :7]
        image = np.repeat((xx + 10 * yy)[..., None], 3, axis=2).astype(float)
        self.assertEqual(appearance.bilinear(image, array_xy[:1])[0, 0], 23.)
        self.assertEqual(appearance.bilinear(image, source_xy[:1])[0, 0], 28.5)
        offsets = np.array([[0, 0], [-2, 0], [2, 0], [0, -2], [0, 2]])
        array_bundle = array_xy[:, None, :] + offsets
        source_bundle = frames.array_to_camera_pixels(array_bundle)
        source_rays = np.concatenate((source_bundle, np.ones((*source_bundle.shape[:2], 1))), axis=2) @ np.linalg.inv(k).T
        to_array = np.array([[1, 0, -.5], [0, 1, -.5], [0, 0, 1.]])
        array_rays = np.concatenate((array_bundle, np.ones((*array_bundle.shape[:2], 1))), axis=2) @ np.linalg.inv(to_array @ k).T
        np.testing.assert_allclose(source_rays, array_rays, atol=1e-15)
        np.testing.assert_allclose(source_rays[:, 0] * xyz[:, 2, None], xyz, atol=1e-15)
        wrong = np.c_[array_xy, np.ones(len(array_xy))] @ np.linalg.inv(k).T
        self.assertGreater(np.linalg.norm(wrong[0] * 2 - xyz[0]), .1)

    def test_native_integer_frame_is_identity_and_contract_rejects_double_shift(self):
        xy = np.array([[0., 0.], [12.25, 8.75]])
        np.testing.assert_array_equal(frames.camera_to_array_pixels(xy, "integer-center"), xy)
        np.testing.assert_array_equal(frames.array_to_camera_pixels(xy, "integer-center"), xy)
        contract = frames.sampling_contract("colmap-edge")
        source = xy + .5
        samples = {"samples_schema": np.asarray(frames.SAMPLES_SCHEMA),
                   "sampling_profile": np.asarray(frames.SAMPLING_PROFILE),
                   "camera_pixel_frame": np.asarray("colmap-edge"),
                   "photo_xy_pixel_frame": np.asarray("integer-center"),
                   "pixel_contract_json": np.asarray(json.dumps(contract)),
                   "sampling_identity": np.asarray("a" * 64),
                   "photo_xy": xy, "photo_xy_source_camera": source}
        self.assertEqual(frames.require_array_sample_contract(samples), contract)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            frames.require_array_sample_contract({**samples, "photo_xy": xy - .5})
        with self.assertRaisesRegex(ValueError, "Legacy/unversioned"):
            frames.require_array_sample_contract({"photo_xy": xy})
        with self.assertRaisesRegex(ValueError, "source-camera frame"):
            frames.require_array_sample_contract(samples, expected_camera_frame="integer-center")
        with self.assertRaisesRegex(ValueError, "schema/profile"):
            frames.require_array_sample_contract({**samples, "sampling_profile": np.asarray("legacy-v1")})

    def test_colmap_export_declares_frame_without_changing_K_or_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cameras.txt").write_text("1 PINHOLE 32 32 6 6 15.5 15.5\n", encoding="utf-8")
            (root / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n", encoding="utf-8")
            output = root / "new-cameras.npz"
            with patch.object(sys, "argv", ["extract", "--model", str(root), "--output", str(output)]):
                exporter.main()
            with np.load(output, allow_pickle=False) as saved:
                self.assertEqual(saved["camera_pixel_frame"].item(), "colmap-edge")
                self.assertEqual(saved["camera_pixel_frame_schema"].item(), "re3d-camera-pixel-frame-v1")
                np.testing.assert_array_equal(saved["intrinsics"][0], [[6, 0, 15.5], [0, 6, 15.5], [0, 0, 1]])
                np.testing.assert_array_equal(saved["camera_poses"][0], np.eye(4))

    def test_collector_samples_array_centers_but_casts_source_frame_rays(self):
        vertices = np.array([[-.3, -.3, 2], [.3, -.3, 2], [0, .3, 2.]])
        captured = []

        class Value:
            def __init__(self, value):
                self.value = value

            def numpy(self):
                return self.value

        class PlaneScene:
            def __init__(self, **kwargs):
                pass

            def add_triangles(self, *args):
                return 0

            def cast_rays(self, rays):
                captured.append(rays.copy())
                return {"t_hit": Value(np.full(rays.shape[:2], 2., np.float32)),
                        "primitive_normals": Value(np.broadcast_to([0., 0., 1.], (*rays.shape[:2], 3)).copy())}

        fake = SimpleNamespace(io=SimpleNamespace(read_triangle_mesh=lambda *a, **k: SimpleNamespace(vertices=vertices, triangles=np.array([[0, 1, 2]]))),
                               t=SimpleNamespace(geometry=SimpleNamespace(RaycastingScene=PlaneScene)),
                               core=SimpleNamespace(Tensor=lambda value: value))
        partition = lambda points, *args: (np.c_[np.arange(len(points)), np.zeros((len(points), 2), int)], np.arange(len(points)) % 2 == 0, 1.)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            yy, xx = np.mgrid[:32, :32]
            rgb = np.repeat((80 + xx + yy)[..., None], 3, axis=2).astype(np.uint8)
            Image.fromarray(rgb).save(root / "a.png")
            for frame, principal in (("colmap-edge", 15.5), ("integer-center", 15.)):
                with self.subTest(frame=frame):
                    camera = root / (frame + ".npz")
                    k = np.array([[6, 0, principal], [0, 6, principal], [0, 0, 1.]])
                    np.savez(camera, names=np.array(["a.png"]), intrinsics=k[None], camera_poses=np.eye(4)[None],
                             camera_pixel_frame=np.asarray(frame), camera_pixel_frame_schema=np.asarray("re3d-camera-pixel-frame-v1"))
                    with patch.object(appearance, "o3d", fake), patch.object(appearance, "spatial_partition", partition):
                        data = appearance.collect_observations(root / "unused-plane.ply", camera, root,
                            appearance.Parameters(samples=8), camera_pixel_frame=frame)
                    self.assertTrue(data["valid"].all())
                    source_xy = data["source_pixels"][:, 0]
                    array_xy = data["pixels"][:, 0]
                    np.testing.assert_array_equal(array_xy, frames.camera_to_array_pixels(source_xy, frame))
                    rays = captured[-1]
                    np.testing.assert_allclose(rays[:, 0, :3] + rays[:, 0, 3:] * 2, data["points"], atol=1e-7)
                    expected = appearance.bilinear(appearance.srgb_to_linear(rgb / 255), array_xy)
                    np.testing.assert_allclose(data["colors"][:, 0], expected, atol=1e-7)
                    if frame == "integer-center":
                        with patch.object(appearance, "o3d", fake), patch.object(appearance, "spatial_partition", partition):
                            with self.assertRaisesRegex(ValueError, "explicit matching"):
                                appearance.collect_observations(root / "unused-plane.ply", camera, root, appearance.Parameters(samples=8))
                        invalid_metadata = [
                            ({"camera_pixel_frame": np.asarray(frame), "camera_pixel_frame_schema": np.asarray("unknown-v99")}, "Unknown or malformed"),
                            ({"camera_pixel_frame": np.asarray(frame), "camera_pixel_frame_schema": np.asarray(["re3d-camera-pixel-frame-v1"])}, "Unknown or malformed"),
                            ({"camera_pixel_frame": np.asarray(7)}, "scalar Unicode"),
                            ({"camera_pixel_frame": np.asarray([frame])}, "scalar Unicode"),
                            ({"camera_pixel_frame_schema": np.asarray("re3d-camera-pixel-frame-v1")}, "requires camera_pixel_frame"),
                        ]
                        for metadata, message in invalid_metadata:
                            np.savez(camera, names=np.array(["a.png"]), intrinsics=k[None], camera_poses=np.eye(4)[None], **metadata)
                            with patch.object(appearance, "o3d", fake), patch.object(appearance, "spatial_partition", partition):
                                with self.assertRaisesRegex(ValueError, message):
                                    appearance.collect_observations(root / "unused-plane.ply", camera, root,
                                        appearance.Parameters(samples=8), camera_pixel_frame=frame)
            # Historical extractor NPZs have neither declaration. The default
            # remains the documented COLMAP source contract, without guessing K.
            legacy = root / "legacy-cameras.npz"
            np.savez(legacy, names=np.array(["a.png"]), intrinsics=np.array([[[6, 0, 15.5], [0, 6, 15.5], [0, 0, 1.]]]), camera_poses=np.eye(4)[None])
            with patch.object(appearance, "o3d", fake), patch.object(appearance, "spatial_partition", partition):
                data = appearance.collect_observations(root / "unused-plane.ply", legacy, root, appearance.Parameters(samples=8))
            self.assertEqual(data["pixel_contract"]["camera_pixel_frame"], "colmap-edge")
            np.testing.assert_array_equal(data["pixels"], data["source_pixels"] - .5)


if __name__ == "__main__":
    unittest.main()
