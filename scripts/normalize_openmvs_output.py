"""Publish one single-atlas OBJ/GLB without re-encoding its texture."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from normalized_artifact import normalize

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("obj", "mtl", "texture", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--normal-policy", choices=("preserve", "crease45"), default="preserve", help="Existing NORMAL preserved; missing only detected unless crease45 explicitly requested")
    parser.add_argument("--obj-copy", choices=("copy", "hardlink"), default="copy", help="hardlink requires already-compatible immutable mtllib mesh.mtl OBJ; the link is never rewritten")
    args = parser.parse_args()
    result = normalize(args.obj, args.mtl, args.texture, args.output, normal_policy=args.normal_policy, obj_copy=args.obj_copy)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))

if __name__ == "__main__":
    main()
