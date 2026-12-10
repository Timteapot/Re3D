"""Read-only artifact validation; actual atlas filename/MIME comes from manifest."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from normalized_artifact import validate_artifact

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--branches", nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = {"schema": "re3d-output-validation-v2", "all_passed": True, "branches": {}}
    output = args.outputs.resolve(strict=True)
    for label in args.branches:
        if Path(label).name != label or label in (".", ".."):
            raise ValueError("Unsafe branch name")
        try:
            folder = (output / label).resolve(strict=True)
            if folder.parent != output: raise ValueError("Branch escapes outputs")
            result["branches"][label] = {**validate_artifact(folder), "errors": []}
        except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
            result["branches"][label] = {"status": "fail", "errors": [str(error)]}
            result["all_passed"] = False
    report = args.report.resolve()
    protected = {p.resolve() for label in args.branches for p in (output / label).glob("*") if p.is_file()}
    if report in protected: raise ValueError("Report cannot replace an artifact/manifest")
    if report.exists():
        if json.loads(report.read_text(encoding="utf-8-sig")) != result:
            raise FileExistsError("Changed/legacy report; use a new output/report revision")
    else:
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["all_passed"] else 1)

if __name__ == "__main__":
    main()
