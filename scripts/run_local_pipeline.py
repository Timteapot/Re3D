"""Apply workstation defaults while reusing the frozen pipeline runner."""
from __future__ import annotations

import argparse
from pathlib import Path

from run_pipeline import LEGACY_TEXTUREMESH, ROOT, Pipeline, parse_branches


class LocalPipeline(Pipeline):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.branches.intersection({"b", "c"}) and self.texturemesh.resolve() == LEGACY_TEXTUREMESH.resolve():
            raise ValueError(
                "Local B-v2/C seam leveling requires a TextureMesh build containing eeedab7; "
                "use the bundled fixed VC18 build or configure RE3D_TEXTUREMESH_EXE"
            )

    def step(self, name: str, command: list[Path | str], marker: Path | None = None) -> None:
        if command[0] == self.texturemesh:
            work_index = command.index("-w") + 1
            if command[work_index] in (self.b_openmvs, self.c_openmvs):
                if marker is not None and marker.exists():
                    print(f"[reuse] {name}: keeping existing texture; use a new Scene for new defaults", flush=True)
                command = command.copy()
                command[command.index("--global-seam-leveling") + 1] = "0"
                command[command.index("--local-seam-leveling") + 1] = "1"
        super().step(name, command, marker)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Re3D A-v4, B-v2 and C pipeline.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--branches", default="all", help="all or comma-separated a,b,c")
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.local.json")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    LocalPipeline(
        scene=args.scene,
        images=args.images,
        branches=parse_branches(args.branches),
        config_path=ROOT / "configs/pipeline.json",
        paths_path=args.paths,
        dry_run=args.dry_run,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    ).run()


if __name__ == "__main__":
    main()
