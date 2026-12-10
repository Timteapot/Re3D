from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from da3_adapter import (  # noqa: E402
    c2w_to_w2c,
    camera_group_geometry,
    canonical_grid,
    confidence_rank_weights,
    map_prediction_to_canonical,
    measure_applied_depth_scale,
    nearest_groups,
)
import run_depthanything3_batched as runner  # noqa: E402


def cameras(count=3):
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    poses[:, 0, 3] = np.cos(angles)
    poses[:, 1, 3] = np.sin(angles)
    return poses


class GeometryTests(unittest.TestCase):
    def test_camera_inverse_preserves_rotated_translated_world_point(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        pose[:3, 3] = [3, 4, 5]
        point_cam = np.array([1, 2, 7, 1])
        point_world = pose @ point_cam
        np.testing.assert_allclose(c2w_to_w2c(pose[None])[0] @ point_world, point_cam)

    def test_rejects_mirrored_or_nonrigid_pose(self):
        poses = cameras()
        poses[0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "determinant"):
            c2w_to_w2c(poses)

    def test_rejects_cocentered_and_collinear_scale_groups(self):
        with self.assertRaisesRegex(ValueError, "at least 3"):
            camera_group_geometry(cameras(2))
        with self.assertRaisesRegex(ValueError, "baseline"):
            camera_group_geometry(np.repeat(np.eye(4)[None], 3, axis=0))
        poses = cameras()
        poses[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        with self.assertRaisesRegex(ValueError, "collinear"):
            camera_group_geometry(poses)

    def test_groups_cover_core_once_and_use_context_for_tail(self):
        poses = cameras(9)
        groups = nearest_groups(poses, 4)
        cores = [i for core, _context in groups for i in core]
        self.assertEqual(sorted(cores), list(range(9)))
        self.assertEqual(len(cores), len(set(cores)))
        self.assertEqual(len(groups[-1][0]), 1)
        self.assertEqual(len(groups[-1][1]), 3)
        for core, context in groups:
            self.assertFalse(set(core) & set(context))
            camera_group_geometry(poses[core + context])

    def test_native_scale_is_measured_and_rejects_perpixel_deformation(self):
        raw = np.arange(1, 13).reshape(3, 2, 2).astype(np.float32)
        report = measure_applied_depth_scale(raw, raw * 3.0)
        self.assertAlmostEqual(report["scale_to_colmap"], 3.0)
        self.assertTrue(report["scale_already_applied"])
        distorted = raw * 3.0
        distorted[0, 0, 0] *= 1.1
        with self.assertRaisesRegex(ValueError, "group scale"):
            measure_applied_depth_scale(raw, distorted)


class GridTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[4, 0, 3], [0, 4, 2], [0, 0, 1]], dtype=float)

    def test_identity_grid_retains_z_depth_and_rawconfidence(self):
        depth = np.arange(1, 36, dtype=np.float32).reshape(5, 7)
        conf = depth + 2
        mapped, mask, raw, weights, info = map_prediction_to_canonical(depth, conf, self.k, self.k, (5, 7), (5, 7))
        np.testing.assert_array_equal(mapped, depth)
        np.testing.assert_array_equal(raw, conf)
        self.assertTrue(mask.all())
        self.assertEqual(info["covered_field_ratio"], 1)
        self.assertLessEqual(float(weights.max()), 1)

    def test_center_crop_is_placed_into_original_fov_without_stretch(self):
        # Original 5x7, processed 3x3 is the crop x=2..4, y=1..3.
        processed_k = self.k.copy()
        processed_k[0, 2] -= 2
        processed_k[1, 2] -= 1
        crop_depth = np.arange(10, 19, dtype=np.float32).reshape(3, 3)
        result, mask, _raw, _weights, info = map_prediction_to_canonical(crop_depth, np.full((3, 3), 4), processed_k, self.k, (5, 7), (5, 7))
        expected = np.zeros((5, 7), dtype=np.float32)
        expected[1:4, 2:5] = crop_depth
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(mask, expected > 0)
        self.assertTrue(info["full_source_field_of_view"])
        self.assertLess(info["covered_field_ratio"], 1)

    def test_resize_crop_mapping_preserves_camera_rays(self):
        # Source camera scaled by 1/2 then cropped left=1, top=0.
        source_k = np.array([[8, 0, 4], [0, 8, 3], [0, 0, 1]], dtype=float)
        processed_k = source_k.copy()
        processed_k[:2] *= 0.5
        processed_k[0, 2] -= 1
        depth = np.full((3, 3), 7, dtype=np.float32)
        result, mask, _raw, _weights, info = map_prediction_to_canonical(depth, depth, processed_k, source_k, (6, 8), (6, 8))
        self.assertTrue(np.all(result[mask] == 7))  # Z never converted to ray length.
        self.assertTrue(np.all(result[:, :2] == 0))
        canonical_k = np.asarray(info["canonical_intrinsics"])
        mapping = np.asarray(info["canonical_to_processed"])
        pixel = np.array([4, 2, 1.0])
        np.testing.assert_allclose(np.linalg.inv(canonical_k) @ pixel, np.linalg.inv(processed_k) @ mapping @ pixel)

    def test_invalid_depth_does_not_bleed_across_interpolation_footprint(self):
        k = np.eye(3)
        processed_k = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])
        depth = np.array([[5, np.nan], [5, 5]], dtype=np.float32)
        result, mask, _raw, _weights, _info = map_prediction_to_canonical(depth, np.full((2, 2), 3), processed_k, k, (3, 3), (3, 3))
        self.assertFalse(mask[0, 1])  # Half of the footprint is invalid.
        self.assertFalse(mask[1, 1])
        self.assertEqual(result[1, 1], 0)
        self.assertTrue(np.isfinite(result).all())

    def test_alpha_and_sky_remove_depth_without_fake_background(self):
        depth = np.full((5, 7), 10, dtype=np.float32)
        alpha = np.full((5, 7), 255, dtype=np.uint8)
        alpha[:, :2] = 0
        sky = np.zeros((5, 7), dtype=bool)
        sky[0] = True
        mapped, mask, raw, weights, _info = map_prediction_to_canonical(depth, depth, self.k, self.k, (5, 7), (5, 7), source_alpha=alpha, sky=sky)
        self.assertFalse(mask[:, :2].any())
        self.assertFalse(mask[0].any())
        for values in (mapped, raw, weights):
            self.assertTrue(np.all(values[~mask] == 0))

    def test_rank_confidence_handles_ties_and_keeps_raw_scores_separate(self):
        raw = np.array([[2, 2, 4, 10, 99]], dtype=np.float32)
        mask = np.array([[1, 1, 1, 1, 0]], dtype=bool)
        result = confidence_rank_weights(raw, mask)
        self.assertEqual(result[0, 0], result[0, 1])
        self.assertLess(result[0, 1], result[0, 2])
        self.assertLess(result[0, 2], result[0, 3])
        self.assertEqual(result[0, 4], 0)
        np.testing.assert_array_equal(raw, [[2, 2, 4, 10, 99]])

    def test_fov_grid_never_upsamples_original(self):
        self.assertEqual(canonical_grid((800, 600), 504), (504, 378))
        self.assertEqual(canonical_grid((200, 100), 504), (200, 100))

    def test_rejects_warp_that_changes_camera_rays(self):
        processed_k = self.k.copy()
        processed_k[1, 0] = 0.3
        with self.assertRaisesRegex(ValueError, "same camera"):
            map_prediction_to_canonical(np.ones((5, 7)), np.ones((5, 7)), processed_k, self.k, (5, 7), (5, 7))


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeModel:
    calls = []
    fail = False
    degenerate_prediction = False

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append((path, kwargs))
        return cls()

    def __init__(self):
        self.model = self
        self.callback = None

    def to(self, _device):
        return self

    def eval(self):
        return self

    def register_forward_hook(self, callback):
        self.callback = callback
        return SimpleNamespace(remove=lambda: None)

    def inference(self, **kwargs):
        if self.fail:
            raise RuntimeError("CUDA out of memory (synthetic test)")
        count = len(kwargs["image"])
        depth = np.full((count, 5, 7), 2, dtype=np.float32)
        conf = np.full_like(depth, 3)
        raw_poses = kwargs["extrinsics"].copy()
        if self.degenerate_prediction:
            raw_poses[:, :3, 3] = 0
        self.callback(self, (), {"depth": FakeTensor(depth[None]), "depth_conf": FakeTensor(conf[None]), "extrinsics": FakeTensor(raw_poses[None]), "intrinsics": FakeTensor(kwargs["intrinsics"][None])})
        return SimpleNamespace(depth=depth * 2, conf=conf, extrinsics=kwargs["extrinsics"][:, :3, :], intrinsics=kwargs["intrinsics"], sky=None)


class RunnerContractTests(unittest.TestCase):
    def prepare(self, root):
        images = root / "images"
        images.mkdir()
        names = [f"image_{i}.png" for i in range(3)]
        for name in names:
            Image.new("RGB", (7, 5), (50, 100, 150)).save(images / name)
        np.savez(root / "cameras.npz", names=np.asarray(names), intrinsics=np.repeat(np.array([[4, 0, 3], [0, 4, 2], [0, 0, 1]])[None], 3, axis=0), camera_poses=cameras())
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"synthetic checkpoint bytes, never loaded")
        source = root / "vendor"
        source.mkdir()
        api = SimpleNamespace(__file__=str(source / "api.py"), DepthAnything3=FakeModel)
        torch = SimpleNamespace(__version__="synthetic", version=SimpleNamespace(cuda=None), cuda=SimpleNamespace(is_available=lambda: False))
        args = runner.build_parser().parse_args(["--images", str(images), "--cameras", str(root / "cameras.npz"), "--output", str(root / "output"), "--model", str(model), "--source-dir", str(source), "--device", "cpu"])
        return args, api, torch, names

    def test_cpu_fake_inference_writes_complete_downstream_list_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, api, torch, names = self.prepare(root)
            FakeModel.calls, FakeModel.fail = [], False
            with mock.patch.object(runner, "source_provenance", return_value={"commit": "synthetic"}), mock.patch.object(runner.importlib, "import_module", side_effect=lambda name: {"torch": torch, "depth_anything_3.api": api}[name]):
                result = runner.run(args)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(FakeModel.calls, [(str((root / "model").resolve()), {"local_files_only": True})])
            manifest = json.loads((args.output / "prediction_manifest.json").read_text())
            self.assertIsInstance(manifest, list)
            self.assertEqual([item["name"] for item in manifest], names)
            self.assertEqual([item["scale_to_colmap"] for item in manifest], [2, 2, 2])
            for item in manifest:
                depth = np.load(args.output / "depth" / f"{Path(item['name']).stem}_depth.npy")
                np.testing.assert_array_equal(depth, np.full((5, 7), 4))
            self.assertTrue((args.output / "depth_provenance.json").is_file())
            with self.assertRaises(FileExistsError):
                runner.run(args)

    def test_failed_inference_records_oom_without_completion_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, api, torch, _names = self.prepare(Path(temporary))
            FakeModel.fail = True
            try:
                with mock.patch.object(runner, "source_provenance", return_value={"commit": "synthetic"}), mock.patch.object(runner.importlib, "import_module", side_effect=lambda name: {"torch": torch, "depth_anything_3.api": api}[name]):
                    with self.assertRaisesRegex(RuntimeError, "out of memory"):
                        runner.run(args)
            finally:
                FakeModel.fail = False
            report = json.loads((args.output / "inference_report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["out_of_memory"])
            self.assertEqual(report["groups"][0]["status"], "failed")
            self.assertFalse((args.output / "prediction_manifest.json").exists())

    def test_degenerate_predicted_trajectory_fails_without_using_another_group_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, api, torch, _names = self.prepare(Path(temporary))
            FakeModel.degenerate_prediction = True
            try:
                with mock.patch.object(runner, "source_provenance", return_value={"commit": "synthetic"}), mock.patch.object(runner.importlib, "import_module", side_effect=lambda name: {"torch": torch, "depth_anything_3.api": api}[name]):
                    with self.assertRaisesRegex(ValueError, "baseline"):
                        runner.run(args)
            finally:
                FakeModel.degenerate_prediction = False
            report = json.loads((args.output / "inference_report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["cross_group_scale_reuse"])
            self.assertEqual(report["images_written"], 0)
            self.assertFalse((args.output / "prediction_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
