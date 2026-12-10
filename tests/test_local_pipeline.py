from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_local_pipeline import LocalPipeline
from run_pipeline import DEFAULT_TEXTUREMESH, LEGACY_TEXTUREMESH, Pipeline


class LocalPipelineTests(unittest.TestCase):
    def make_pipeline(self, pipeline_class, branches):
        return pipeline_class(
            "texture-defaults-test", None, branches, ROOT / "configs/pipeline.json",
            ROOT / "configs/paths.example.json", dry_run=True,
        )

    def test_generated_texture_commands_use_the_intended_route_policy(self):
        with patch.dict("os.environ", {"RE3D_TEXTUREMESH_EXE": str(DEFAULT_TEXTUREMESH)}):
            for pipeline_class in (Pipeline, LocalPipeline):
                pipeline = self.make_pipeline(pipeline_class, {"a", "b", "c"})
                for label, folder in (("A-v4", pipeline.a_openmvs), ("B-v2", pipeline.b_openmvs),
                                      ("C", pipeline.c_openmvs)):
                    with self.subTest(entry=pipeline_class.__name__, branch=label):
                        with patch.object(Pipeline, "step") as step:
                            pipeline.texture(label, folder, label)
                        command = step.call_args_list[0].args[1]
                        self.assertEqual(command[command.index("--global-seam-leveling") + 1], "0")
                        expected_local = "1" if pipeline_class is LocalPipeline and label in {"B-v2", "C"} else "0"
                        self.assertEqual(command[command.index("--local-seam-leveling") + 1], expected_local)

    def test_legacy_texturemesh_is_refused_for_local_b_or_c(self):
        with patch.dict("os.environ", {"RE3D_TEXTUREMESH_EXE": str(LEGACY_TEXTUREMESH)}):
            self.make_pipeline(LocalPipeline, {"a"})
            for branch in ("b", "c"):
                with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, "eeedab7"):
                    self.make_pipeline(LocalPipeline, {branch})


if __name__ == "__main__":
    unittest.main()
