"""Replay one frozen scan9 route in a fresh Scene. Default: print only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[2]
# All plan-time imports use the standard library and do not touch the checkout.
sys.dont_write_bytecode = True
sys.path.insert(0, str(CHECKOUT / "scripts"))
from run_da3_offline import file_record, object_hash, read_json, sha256, source_records, tree_records


def locations(archive: Path, new: Path, config: Path | None) -> dict[str, Path]:
    historical_da3 = archive / "work/da3-large11-scan9-49v-20261105-v1"
    configurable = {
        "camera_scene": historical_da3,
        "template_scene": historical_da3,
        "map_python": archive.parent / "environments/feedforward-mvs/mapanything/python.exe",
        "da3_python": archive / "environments/runtime/da3-large-1.1/Scripts/python.exe",
        "map_model": archive / "models/mapanything",
        "da3_model": archive / "models/depth-anything-3/DA3-LARGE-1.1",
        "map_source": archive / "vendor/map-anything",
        "da3_source": archive / "vendor/depth-anything-3",
        "torch_home": archive / "models/torch",
        "openmvs": archive / "vendor/openmvs-2.4.0-windows/vc17/x64/Release",
        "texturemesh": archive / "vendor/openmvs-2.4.0-33d9484-windows/vc18/x64/Release/TextureMesh.exe",
    }
    if config:
        for key, value in read_json(config).items():
            if key not in configurable or not isinstance(value, str) or not value.strip():
                raise ValueError(f"Unknown or invalid runtime path {key!r}")
            configurable[key] = (config.resolve().parent / value).resolve()
    protected = [CHECKOUT, archive / "work", archive / "outputs", archive / "logs", *configurable.values()]
    if new.exists() or any(new.is_relative_to(p) or p.is_relative_to(new) for p in protected):
        raise ValueError("Choose a nonexistent Scene outside the checkout, archived Scenes and runtime inputs")
    return dict(configurable, work=new / "work", outputs=new / "outputs", scripts=CHECKOUT / "scripts",
                monitor=HERE.parent / "monitor", legacy=HERE / "legacy")


def expand(value: str, paths: dict[str, Path]) -> str:
    if not value.startswith("@"):
        return value
    root, _, tail = value[1:].partition("/")
    return str(paths[root] / tail)


def verify_inventory(records: dict, expected: dict, label: str) -> None:
    if len(records) != expected["file_count"] or object_hash(records) != expected["sha256"]:
        raise ValueError(f"Historical {label} inventory differs (file count, names, sizes or SHA-256)")


def check_code(recipe: list[dict], paths: dict, frozen: dict) -> None:
    used = {v for step in recipe for v in step["argv"]}
    imports = {"@scripts/openmvs_dmap.py"}
    if "@da3_python" in used:
        imports.add("@scripts/da3_adapter.py")
    else:
        imports.add("@scripts/run_mapanything.py")
    for item, expected in frozen["script_sha256"].items():
        if item in used | imports and sha256(Path(expand(item, paths))) != expected:
            raise ValueError(f"Script differs from the completed stage receipts: {item}")
    for item in used:
        if item.startswith("@monitor/") and not Path(expand(item, paths)).is_file():
            raise FileNotFoundError(expand(item, paths))


def verify_runtime(route: str, recipe: list[dict], paths: dict, frozen: dict) -> None:
    for tool in {step["argv"][0] for step in recipe}:
        if sha256(Path(expand(tool, paths))) != frozen["tool_sha256"][tool[1:]]:
            raise ValueError(f"Runtime differs from the original Windows executable: {tool}")
    model = "da3_model" if route == "da3" else "map_model"
    for name, expected in frozen["model_files"][model].items():
        if sha256(paths[model] / name) != expected:
            raise ValueError(f"Historical checkpoint mismatch: {model}/{name}")
    probe = ("import json,sys; from importlib.metadata import version; "
             "print(json.dumps({name: version(name) for name in sys.argv[1:]}))")
    interpreters = ["map_python", "da3_python"] if route == "da3" else ["map_python"]
    for key in interpreters:
        expected_packages = frozen["runtime_packages"][key]
        observed = json.loads(subprocess.check_output(
            [str(paths[key]), "-I", "-B", "-c", probe, *expected_packages], text=True))
        if observed != expected_packages:
            raise ValueError(f"{key} package versions differ from the archived environment binding")
    if route == "da3":
        if object_hash(source_records(paths["da3_source"])) != frozen["da3_source_payload_sha256"]:
            raise ValueError("DA3 source code or configuration differs from the archived source snapshot")
        # source_provenance() in the published DA3 runner also checks a clean tracked tree.
        rev = subprocess.check_output(["git", "-c", f"safe.directory={paths['da3_source'].as_posix()}",
            "-C", str(paths["da3_source"]), "rev-parse", "HEAD"], text=True).strip()
        if rev != frozen["source_revisions"]["da3_source"]:
            raise ValueError("DA3 checkout revision differs from the archived environment binding")
    else:
        blobs = {}
        for folder in ("mapanything", "configs"):
            for p in (paths["map_source"] / folder).rglob("*"):
                if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".json"}:
                    raw = p.read_bytes().replace(b"\r\n", b"\n")
                    blob = b"blob " + str(len(raw)).encode() + b"\x00" + raw
                    blobs[p.relative_to(paths["map_source"]).as_posix()] = hashlib.sha1(blob).hexdigest()
        if object_hash(blobs) != frozen["map_source_blobs_sha256"]:
            raise ValueError("MapAnything runtime source/config differs from the published Re3D baseline")
        if not (paths["torch_home"] / "hub/facebookresearch_dinov2_main/hubconf.py").is_file():
            raise FileNotFoundError("The DINOv2 Torch Hub source cache for A-v4 is missing")


def shared_inputs(paths: dict, frozen: dict, *, copy: bool) -> None:
    work = paths["work"]
    for part in ("input", "shared"):
        src, dst = paths["camera_scene"] / part, work / part
        verify_inventory(tree_records(src), frozen["shared_payloads"][part], part)
        if copy:
            shutil.copytree(src, dst)
            verify_inventory(tree_records(dst), frozen["shared_payloads"][part], f"copied {part}")
    if sha256(paths["camera_scene"] / "shared/cameras_refined.npz") != frozen["camera_sha256"]:
        raise ValueError("Camera NPZ differs from the shared camera binding")
    target = work / "branches/c_openmvs"
    source = paths["template_scene"] / "branches/c_openmvs"
    files = [source / "scene.mvs", *sorted(source.glob("depth*.dmap"))]
    expected = frozen["shared_payloads"]["c_templates"]
    verify_inventory({p.name: file_record(p) for p in files}, expected, "C templates")
    if copy:
        target.mkdir(parents=True)
        for p in files:
            shutil.copy2(p, target / p.name)
        verify_inventory(tree_records(target), expected, "copied C templates")


def run(args: argparse.Namespace) -> None:
    new = args.new_scene.resolve()
    paths = locations(args.archive_root.resolve(), new, args.paths)
    frozen = read_json(HERE / "identity.json")
    history = read_json(HERE / f"{args.route}.json")
    # Both branches use the very template bytes that passed the historical A-v4 gate.
    recipe = [step for step in history if step["stage"] not in {"10-c-interface", "11-c-densify"}]
    check_code(recipe, paths, frozen)
    print(f"route={args.route} Scene={new}", flush=True)
    if args.verify_inputs:
        shared_inputs(paths, frozen, copy=False)
        print("Verified archive input/shared, camera NPZ and 50 C template files; no Scene created.")
        return
    if args.verify_runtime:
        verify_runtime(args.route, recipe, paths, frozen)
        print("Verified stage tools, model, source and package metadata; no Scene created.")
        return
    print(f"Planned copy of input/shared from {paths['camera_scene']}")
    print(f"Planned copy of C scene.mvs and 49 DMAPs from {paths['template_scene']}")
    commands = [(s, [expand(v, paths) for v in s["argv"]]) for s in recipe]
    if not args.execute:
        for step, cmd in commands:
            print(f"[{step['stage']}] {subprocess.list2cmdline(cmd)}")
        return
    verify_runtime(args.route, recipe, paths, frozen)
    new.mkdir(parents=True, exist_ok=False)
    logs = new / "logs"
    logs.mkdir()
    shared_inputs(paths, frozen, copy=True)
    torch_cache = new / "cache/torch"
    if args.route == "a-v4":
        # A-v4 initializes DINOv2 from the local Hub source; its weights are in MapAnything.
        source = paths["torch_home"] / "hub/facebookresearch_dinov2_main"
        target = torch_cache / "hub/facebookresearch_dinov2_main"
        shutil.copytree(source / "dinov2", target / "dinov2", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(source / "hubconf.py", target / "hubconf.py")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", HF_HOME=str(new / "cache/huggingface"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONPATH=str(paths["map_source"]), TORCH_HOME=str(torch_cache))
    for step, cmd in commands:
        name = step["stage"]
        print(f"[run] {name}", flush=True)
        start = time.perf_counter()
        with (logs / f"{name}.log").open("xb") as log:
            result = subprocess.run(cmd, cwd=new, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
        record = {"stage": name, "argv": cmd, "exit_code": result.returncode, "elapsed_seconds": elapsed}
        (logs / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        result.check_returncode()
        for marker in step["expect"]:
            if not Path(expand(marker, paths)).exists():
                raise FileNotFoundError(f"Missing {name} completion artifact: {marker}")
    print(f"Complete. See {paths['outputs']} for models and structural validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("da3", "a-v4"))
    parser.add_argument("--archive-root", type=Path, required=True, help="Historical Re3D artifact root")
    parser.add_argument("--new-scene", type=Path, required=True, help="Nonexistent standalone output Scene")
    parser.add_argument("--paths", type=Path, help="Runtime/input overrides relative to this JSON file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run frozen stages; default only prints commands")
    mode.add_argument("--verify-inputs", action="store_true", help="Read-only streamed hash check of shared inputs")
    mode.add_argument("--verify-runtime", action="store_true", help="Read-only tool/source/package preflight")
    run(parser.parse_args())
