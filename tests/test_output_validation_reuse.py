"""Exercise only the final validator on temporary synthetic artifacts."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from normalized_artifact import normalize
from run_pipeline import Pipeline


class OutputValidationReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pipeline = Pipeline(
            "validation-test", None, {"c"}, ROOT / "configs/pipeline.json",
            ROOT / "configs/paths.example.json", dry_run=False,
            work_dir=root / "work", output_dir=root / "output", log_dir=root / "logs",
        )
        self.pipeline.map_python = Path(sys.executable)
        self.pipeline.base_env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.report = self.pipeline.outputs / "validation.json"
        self.pipeline.outputs.mkdir()
        self.sources = root / "a.obj", root / "a.mtl", root / "a.jpg"
        obj, mtl, texture = self.sources
        obj.write_text(
            "mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\nusemtl tile\nf 1/1 2/2 3/3\n",
            encoding="utf-8",
        )
        mtl.write_text("newmtl tile\nKd 1 1 1\nd 1\nmap_Kd a.jpg\n", encoding="utf-8")
        Image.new("RGB", (4, 4), "white").save(texture)

    def validate(self):
        with redirect_stdout(StringIO()) as output:
            self.pipeline.validate()
        return output.getvalue()

    def test_matching_report_is_rechecked_and_tamper_does_not_replace_it(self):
        folder = self.pipeline.outputs / "C"
        normalize(*self.sources, folder)
        self.validate()
        original = self.report.read_bytes()
        self.assertTrue(json.loads(original)["all_passed"])
        self.assertIn("[run] 90-validate", self.validate())
        (folder / "mesh.glb").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "90-validate"):
            self.validate()
        self.assertEqual(self.report.read_bytes(), original)
        self.assertEqual((folder / "mesh.glb").read_bytes(), b"changed")

    def test_failed_report_never_signals_success_even_after_repair(self):
        with self.assertRaisesRegex(RuntimeError, "90-validate"):
            self.validate()
        failed = self.report.read_bytes()
        self.assertFalse(json.loads(failed)["all_passed"])
        with self.assertRaisesRegex(RuntimeError, "90-validate"):
            self.validate()
        normalize(*self.sources, self.pipeline.outputs / "C")
        with self.assertRaisesRegex(RuntimeError, "90-validate"):
            self.validate()
        self.assertEqual(self.report.read_bytes(), failed)

    def test_changed_selection_and_legacy_reports_are_preserved(self):
        normalize(*self.sources, self.pipeline.outputs / "C")
        self.validate()
        previous = self.report.read_bytes()
        normalize(*self.sources, self.pipeline.outputs / "B-v2")
        self.pipeline.branches.add("b")
        for data in (previous, b'{"all_passed": true}', b'{'):
            with self.subTest(report=data[:25]):
                self.report.write_bytes(data)
                with self.assertRaisesRegex(RuntimeError, "90-validate"):
                    self.validate()
                self.assertEqual(self.report.read_bytes(), data)

    def test_dry_run_has_no_standard_validation_step(self):
        self.pipeline.branches = {"a", "b", "c"}
        self.pipeline.dry_run = True
        with patch.object(self.pipeline, "step") as step:
            self.pipeline.validate()
        step.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_da3_journal_can_delegate_a_combined_validation_without_marker(self):
        for label in ("C", "DA3-Large-1.1"):
            normalize(*self.sources, self.pipeline.outputs / label)
        with redirect_stdout(StringIO()):
            self.pipeline.step("90-da3-validate", [
                self.pipeline.map_python, self.pipeline.script("validate_outputs.py"),
                "--outputs", self.pipeline.outputs, "--branches", "C", "DA3-Large-1.1",
                "--report", self.report,
            ], None)
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["all_passed"])
        self.assertEqual(set(report["branches"]), {"C", "DA3-Large-1.1"})


if __name__ == "__main__":
    unittest.main()
