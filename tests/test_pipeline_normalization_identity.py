"""Normalization orchestration/receipt tests; no native tools or image decoding."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import normalized_artifact as export  # noqa: E402
from run_pipeline import Pipeline, normalization_options  # noqa: E402
from run_da3_offline import DA3OfflinePipeline, IDENTITY_SCRIPTS, LABEL  # noqa: E402


class NormalizationCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.native = self.root / "native"
        self.native.mkdir()
        self.sources = [self.native / name for name in ("source.obj", "source.mtl", "atlas.jpg")]
        for index, path in enumerate(self.sources):
            path.write_bytes(f"source hash fixture {index}".encode())
        self.output = self.root / "outputs" / "B-v2"
        self.receipt = self.output / "artifact_manifest.json"
        self.pipeline = Pipeline(
            "normalization-unit", None, {"b"}, ROOT / "configs/pipeline.json",
            ROOT / "configs/paths.example.json", False,
            work_dir=self.root / "work", output_dir=self.root / "outputs", log_dir=self.root / "logs",
        )
        self.command = [
            "fake-python", ROOT / "scripts/normalize_openmvs_output.py",
            "--obj", self.sources[0], "--mtl", self.sources[1], "--texture", self.sources[2],
            "--normal-policy", "preserve", "--obj-copy", "copy", "--output", self.output,
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def identity(self, policy="preserve"):
        return export.build_normalization_identity(*self.sources, normal_policy=policy)

    def completed_receipt(self, identity=None):
        """Only exercise the pure receipt/hash API, not the GLB exporter."""
        identity = self.identity() if identity is None else identity
        self.output.mkdir(parents=True, exist_ok=True)
        outputs = {}
        for key, name in (("obj", "mesh.obj"), ("mtl", "mesh.mtl"),
                          ("texture", "texture.jpg"), ("glb", "mesh.glb")):
            path = self.output / name
            path.write_bytes(f"final {key} receipt hash fixture".encode())
            outputs[key] = export.file_record(path)
        manifest = {
            "schema": export.MANIFEST_SCHEMA, "export_policy_version": export.EXPORT_POLICY_VERSION,
            "status": "completed", "identity": identity, "identity_sha256": export.object_hash(identity),
            "policy": identity["policy"], "inputs": identity["inputs"],
            "implementation_records": identity["implementation_records"], "outputs": outputs,
            **{key: value["path"] for key, value in outputs.items()},
        }
        self.receipt.write_text(json.dumps(manifest), encoding="utf-8")

    def test_legacy_glb_refused_before_any_upstream_stage(self):
        self.output.mkdir(parents=True)
        legacy = self.output / "mesh.glb"
        legacy.write_bytes(b"keep legacy result")
        with mock.patch.object(self.pipeline, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "new Scene/output revision"):
                self.pipeline.run()
        prepare.assert_not_called()
        self.assertEqual(legacy.read_bytes(), b"keep legacy result")

    def test_matching_receipt_verifies_without_running_export(self):
        self.completed_receipt()
        with mock.patch.object(self.pipeline, "_run_step") as run:
            self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_not_called()

    def test_v2_input_mismatch_is_refused_before_upstream_work(self):
        folder = self.pipeline.b_openmvs
        folder.mkdir(parents=True)
        sources = [folder / name for name in ("scene_textured_final.obj", "scene_textured_final.mtl",
                                              "scene_textured_final_material_00_map_Kd.jpg")]
        for source in sources:
            source.write_bytes(b"original producer hash fixture")
        self.completed_receipt(export.build_normalization_identity(*sources))
        sources[0].write_bytes(b"changed producer")
        with mock.patch.object(self.pipeline, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "input/code/policy"):
                self.pipeline.run()
        prepare.assert_not_called()

    def test_changed_source_refuses_reuse_and_preserves_final_artifact(self):
        self.completed_receipt()
        previous = (self.output / "mesh.glb").read_bytes()
        self.sources[0].write_bytes(b"changed native geometry")
        with mock.patch.object(self.pipeline, "_run_step") as run:
            with self.assertRaisesRegex(ValueError, "input/code/policy"):
                self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_not_called()
        self.assertEqual((self.output / "mesh.glb").read_bytes(), previous)

    def test_changed_normal_policy_refuses_reuse(self):
        self.completed_receipt()
        command = list(self.command)
        command[command.index("--normal-policy") + 1] = "crease45"
        with mock.patch.object(self.pipeline, "_run_step") as run:
            with self.assertRaisesRegex(ValueError, "input/code/policy"):
                self.pipeline.step("36-b-normalize", command, self.receipt)
        run.assert_not_called()

    def test_changed_export_code_identity_refuses_reuse(self):
        self.completed_receipt()
        changed = deepcopy(self.identity())
        changed["implementation_records"][0]["sha256"] = "changed-code"
        with mock.patch.object(export, "build_normalization_identity", return_value=changed):
            with mock.patch.object(self.pipeline, "_run_step") as run:
                with self.assertRaisesRegex(ValueError, "input/code/policy"):
                    self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_not_called()

    def test_same_size_final_artifact_tamper_is_not_a_verified_skip(self):
        self.completed_receipt()
        glb = self.output / "mesh.glb"
        previous = glb.read_bytes()
        glb.write_bytes(bytes([previous[0] ^ 1]) + previous[1:])
        with mock.patch.object(self.pipeline, "_run_step") as run:
            with self.assertRaisesRegex(ValueError, "final artifacts changed"):
                self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_not_called()
        self.assertNotEqual(glb.read_bytes(), previous)

    def test_fresh_export_needs_a_complete_hash_verified_receipt(self):
        identity = self.identity()
        with mock.patch.object(self.pipeline, "_run_step", side_effect=lambda *args: self.completed_receipt(identity)) as run:
            self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_called_once_with("36-b-normalize", self.command, self.receipt)
        self.assertEqual(export.validate_receipt(self.output, identity)["status"], "completed")

    def test_exit_zero_without_receipt_does_not_complete_or_retry_partial_export(self):
        def partial(*args):
            self.output.mkdir(parents=True)
            (self.output / "mesh.glb").write_bytes(b"keep partial for inspection")

        with mock.patch.object(self.pipeline, "_run_step", side_effect=partial):
            with self.assertRaisesRegex(RuntimeError, "complete normalization receipt"):
                self.pipeline.step("36-b-normalize", self.command, self.receipt)
        with mock.patch.object(self.pipeline, "_run_step") as run:
            with self.assertRaisesRegex(ValueError, "new Scene/output revision"):
                self.pipeline.step("36-b-normalize", self.command, self.receipt)
        run.assert_not_called()
        self.assertEqual((self.output / "mesh.glb").read_bytes(), b"keep partial for inspection")

    def test_dry_plan_never_hashes_missing_inputs_or_creates_outputs(self):
        self.pipeline.dry_run = True
        for source in self.sources:
            source.unlink()
        with mock.patch.object(export, "build_normalization_identity") as build:
            self.pipeline.step("36-b-normalize", self.command, self.receipt)
        build.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_other_stage_marker_behavior_is_unchanged(self):
        marker = self.root / "old-depth-marker"
        marker.write_bytes(b"keep existing depth")
        with mock.patch.object(self.pipeline, "_run_step") as run:
            self.pipeline.step("35-b-reconstruct", ["fake-native"], marker)
        run.assert_not_called()


class NormalizationWiringTests(unittest.TestCase):
    def test_legacy_config_inherits_preserve_and_explicit_opt_in_is_validated(self):
        self.assertEqual(normalization_options({}), {"normal_policy": "preserve", "obj_copy": "copy"})
        self.assertEqual(normalization_options({"normalization": {"normal_policy": "crease45"}})["normal_policy"], "crease45")
        for options in ({"normal_policy": "smooth"}, {"normal_policy": []}, {"obj_copy": "overwrite"}):
            with self.assertRaises(ValueError):
                normalization_options({"normalization": options})

    def test_texture_passes_policy_and_uses_final_receipt_as_marker(self):
        pipeline = Pipeline("normalization-dry-plan", None, {"c"}, ROOT / "configs/pipeline.json",
                            ROOT / "configs/paths.example.json", True)
        with mock.patch.object(pipeline, "step") as step:
            pipeline.texture("13-c", Path("native"), "C")
        name, command, marker = step.call_args.args
        self.assertEqual(name, "13-c-normalize")
        self.assertEqual(command[command.index("--normal-policy") + 1], "preserve")
        self.assertEqual(command[-1], pipeline.outputs / "C")
        self.assertEqual(marker, pipeline.outputs / "C/artifact_manifest.json")

    def test_da3_binds_shared_export_coordinate_and_opt_in_normal_code(self):
        for name in ("normalized_artifact.py", "appearance_pixel_frames.py", "validate_scan9_normals.py"):
            self.assertIn(name, IDENTITY_SCRIPTS)
        pipeline = object.__new__(DA3OfflinePipeline)
        pipeline.outputs = Path("synthetic-outputs")
        for name in ("raw", "calibrated", "optimized", "canonical"):
            setattr(pipeline, name, Path("synthetic-work") / name)
        final = pipeline.outputs / LABEL
        self.assertEqual(pipeline.artifacts_for("46-da3-normalize", final / "artifact_manifest.json"), [final])


if __name__ == "__main__":
    unittest.main()
