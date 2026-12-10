from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_da3_offline import (  # noqa: E402
    DA3OfflinePipeline, IDENTITY_SCRIPTS, LABEL, RunJournal, atomic_json, image_records, model_records, object_hash,
)


class JournalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.work, self.outputs, self.logs = (self.root / name for name in ("work", "outputs", "logs"))
        self.identity = {"scene": "synthetic", "model_sha256": "frozen", "config": {"resolution": 504}}

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def journal(self, resume: bool = False, **overrides) -> RunJournal:
        return RunJournal(self.work, self.outputs, self.logs, overrides.get("identity", self.identity),
                          resume, overrides.get("dry_run", False))

    def test_new_scene_refuses_an_existing_legacy_output(self) -> None:
        self.outputs.mkdir()
        (self.outputs / "legacy-result").write_text("keep")
        with self.assertRaisesRegex(FileExistsError, "must be empty"):
            self.journal().initialize()
        self.assertEqual((self.outputs / "legacy-result").read_text(), "keep")

    def test_resume_rejects_changed_model_or_config_identity(self) -> None:
        self.journal().initialize()
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.journal(resume=True, identity={**self.identity, "model_sha256": "other"}).initialize()

    def test_resume_verifies_arrays_and_does_not_rerun_a_complete_step(self) -> None:
        journal = self.journal()
        journal.initialize()
        marker = self.work / "raw/manifest.json"
        array = self.work / "raw/image_depth.npy"
        executed = []

        def execute() -> None:
            executed.append(True)
            marker.parent.mkdir()
            marker.write_text("[]")
            array.write_bytes(b"synthetic-depth")

        command = ["fake-python", "fake-inference", "--resolution", "504"]
        journal.step("40-da3-inference", command, marker, lambda: [marker.parent], execute, "camera1")
        resumed = self.journal(resume=True)
        resumed.initialize()
        resumed.step("40-da3-inference", command, marker, lambda: [marker.parent], execute, "camera1")
        self.assertEqual(len(executed), 1)
        array.write_bytes(b"tampered-depth")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            resumed.step("40-da3-inference", command, marker, lambda: [marker.parent], execute, "camera1")

    def test_extra_raw_file_is_also_detected(self) -> None:
        journal = self.journal()
        journal.initialize()
        marker = self.work / "raw/manifest.json"

        def execute() -> None:
            marker.parent.mkdir()
            marker.write_text("[]")

        journal.step("raw", ["fake"], marker, lambda: [marker.parent], execute)
        (marker.parent / "stale.npy").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            journal.step("raw", ["fake"], marker, lambda: [marker.parent], execute)

    def test_changed_camera_or_command_is_rejected(self) -> None:
        journal = self.journal()
        journal.initialize()
        marker = self.work / "result.json"
        journal.step("raw", ["fake", "504"], marker, lambda: [marker],
                     lambda: marker.write_text("ok"), "camera1")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            journal.step("raw", ["fake", "504"], marker, lambda: [marker], lambda: None, "camera2")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            journal.step("raw", ["fake", "336"], marker, lambda: [marker], lambda: None, "camera1")

    def test_failed_stage_is_not_silently_retried(self) -> None:
        journal = self.journal()
        journal.initialize()
        marker = self.work / "incomplete.json"

        def fail() -> None:
            raise RuntimeError("Stage raw failed with exit code 7")

        with self.assertRaisesRegex(RuntimeError, "exit code 7"):
            journal.step("raw", ["fake"], marker, lambda: [marker], fail)
        receipt = json.loads((journal.directory / "stages/raw.started.json").read_text())
        self.assertEqual(receipt["exit_code"], 7)
        self.assertGreaterEqual(receipt["elapsed_seconds"], 0)
        with self.assertRaisesRegex(FileExistsError, "partial stage"):
            journal.step("raw", ["fake"], marker, lambda: [marker], lambda: None)

    def test_unreceipted_marker_is_rejected(self) -> None:
        journal = self.journal()
        journal.initialize()
        marker = self.work / "old-marker.json"
        marker.write_text("old")
        with self.assertRaisesRegex(FileExistsError, "Unreceipted"):
            journal.step("raw", ["fake"], marker, lambda: [marker], lambda: None)

    def test_cameras_are_frozen_after_extraction(self) -> None:
        journal = self.journal()
        journal.initialize()
        journal.bind("cameras", {"sha256": "one"})
        journal.bind("cameras", {"sha256": "one"})
        with self.assertRaisesRegex(ValueError, "cameras identity changed"):
            journal.bind("cameras", {"sha256": "two"})

    def test_artifact_cannot_escape_scene(self) -> None:
        journal = self.journal()
        journal.initialize()
        outside = self.root / "protected-source.obj"
        outside.write_text("source")
        with self.assertRaisesRegex(ValueError, "outside the new Scene"):
            journal.snapshot(outside)
        self.assertEqual(outside.read_text(), "source")

    def test_dry_run_does_not_create_directories(self) -> None:
        journal = self.journal(dry_run=True)
        journal.initialize()
        journal.step("fake", ["fake"], self.work / "marker", lambda: [], lambda: None)
        self.assertFalse(self.work.exists())


class IdentityTests(unittest.TestCase):
    def test_changed_camera_grid_helper_rejects_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "images"
            images.mkdir()
            for name in ("one.jpg", "two.jpg", "three.jpg"):
                (images / name).write_bytes(b"synthetic-image")
            scripts = root / "scripts"
            scripts.mkdir()
            for name in IDENTITY_SCRIPTS:
                (scripts / name).write_text("# synthetic module\n")
            self.assertTrue((scripts / "da3_adapter.py").is_file())
            model = root / "model"
            model.mkdir()
            atomic_json(model / "config.json", {"test": True})
            (model / "model.safetensors").write_bytes(b"synthetic-weights")
            source = root / "source"
            source.mkdir()
            (source / "pyproject.toml").write_text("# source policy")
            baseline, paths = root / "baseline.json", root / "paths.json"
            atomic_json(baseline, {"test": True})
            atomic_json(paths, {"test": True})
            pipeline = DA3OfflinePipeline(
                "helper-identity-test", images, ROOT / "configs/da3-offline.example.json",
                ROOT / "configs/paths.example.json", dry_run=True,
            )
            pipeline.model, pipeline.source_dir = model, source
            pipeline.map_python = pipeline.da3_python = pipeline.texturemesh = Path(sys.executable)
            with mock.patch.object(pipeline, "script", side_effect=lambda name: scripts / name), \
                    mock.patch.object(pipeline, "exe", return_value=Path(sys.executable)):
                before = pipeline.make_identity(baseline, paths)
                journal = RunJournal(root / "work", root / "output", root / "logs", before, False)
                journal.initialize()
                (scripts / "da3_adapter.py").write_text("# changed camera-grid transform\n")
                after = pipeline.make_identity(baseline, paths)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                RunJournal(root / "work", root / "output", root / "logs", after, True).initialize()

    def test_model_payload_hash_changes_when_weights_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            atomic_json(root / "config.json", {"architecture": "synthetic"})
            (root / "model.safetensors").write_bytes(b"weights1")
            before = object_hash(model_records(root))
            (root / "model.safetensors").write_bytes(b"weights2")
            self.assertNotEqual(before, object_hash(model_records(root)))

    def test_duplicate_image_stems_cannot_alias_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("0001.jpg", "0001.png", "0002.jpg"):
                (root / name).write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "stems must be unique"):
                image_records(root)


class OfflinePlanTests(unittest.TestCase):
    def make_pipeline(self, stop_after: str = "complete") -> DA3OfflinePipeline:
        return DA3OfflinePipeline(
            "da3-synthetic-plan-no-runtime", ROOT / "data/scenes/unused-test-input",
            ROOT / "configs/da3-offline.example.json", ROOT / "configs/paths.example.json",
            dry_run=True, stop_after=stop_after,
        )

    def test_da3_uses_a_separate_interpreter_and_output_label(self) -> None:
        pipeline = self.make_pipeline()
        calls = []
        with mock.patch.object(pipeline, "step", side_effect=lambda name, command, marker: calls.append((name, command, marker))):
            pipeline.da3_branch(Path("synthetic-cameras.npz"), 1600, 1200)
        inference = calls[0]
        self.assertIn("da3-large-1.1", str(inference[1][0]))
        self.assertIn("run_depthanything3_batched.py", str(inference[1][1]))
        self.assertEqual(inference[2], pipeline.raw / "prediction_manifest.json")
        self.assertTrue(all("run_mapanything" not in str(command) for _, command, _ in calls))
        normalization = next(command for name, command, _ in calls if name == "46-da3-normalize")
        self.assertEqual(normalization[-1], pipeline.outputs / LABEL)
        validation = next(command for name, command, _ in calls if name == "90-da3-validate")
        self.assertIn(LABEL, validation)
        self.assertNotIn("A-v4", validation)

    def test_handoff_retains_existing_crossview_confidence_contract(self) -> None:
        pipeline = self.make_pipeline(stop_after="handoff")
        calls = []
        with mock.patch.object(pipeline, "step", side_effect=lambda name, command, marker: calls.append((name, command, marker))):
            pipeline.da3_branch(Path("synthetic-cameras.npz"), 1600, 1200)
        exporter = next(command for name, command, _ in calls if name == "43-da3-export-dmap")
        self.assertEqual(exporter[exporter.index("--depth") + 1], pipeline.optimized)
        self.assertTrue(any(name == "43a-da3-validate-dmap" for name, _, _ in calls))
        self.assertTrue(any(name == "43b-da3-stage-openmvs" for name, _, _ in calls))
        self.assertFalse(any(name == "44-da3-fuse" for name, _, _ in calls))

    def test_raw_stop_does_not_launch_later_stages(self) -> None:
        pipeline = self.make_pipeline(stop_after="raw")
        with mock.patch.object(pipeline, "step") as step:
            pipeline.da3_branch(Path("synthetic-cameras.npz"), 1600, 1200)
        self.assertEqual(step.call_count, 1)

    def test_inherited_re3d_run_directory_cannot_redirect_the_experiment(self) -> None:
        with mock.patch.dict("os.environ", {"RE3D_WORK_DIR": "D:/protected/work",
                                            "RE3D_OUTPUT_DIR": "D:/protected/outputs",
                                            "RE3D_LOG_DIR": "D:/protected/logs"}):
            pipeline = self.make_pipeline()
        self.assertEqual(pipeline.work, (ROOT / "work" / pipeline.scene).resolve())
        self.assertEqual(pipeline.outputs, (ROOT / "outputs" / pipeline.scene).resolve())
        self.assertEqual(pipeline.logs, (ROOT / "logs" / pipeline.scene).resolve())


if __name__ == "__main__":
    unittest.main()
