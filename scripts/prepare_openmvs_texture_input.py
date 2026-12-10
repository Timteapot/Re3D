from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


PASSTHROUGH_POLICY = "opaque-rgb-jpeg-passthrough-v1"
SUPPORTED = {".png", ".jpg", ".jpeg"}


def file_record(path: Path) -> dict:
    path = path.resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def sparse_records(root: Path) -> list[dict]:
    """Record a plain sparse tree without following links outside its identity."""
    rows = []
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        for name in directories + files:
            path = Path(current) / name
            if path.is_symlink() or path.resolve(strict=True) != path.absolute():
                raise ValueError(f"Sparse input/output links are unsupported: {path}")
        for name in files:
            path = Path(current) / name
            saved = file_record(path)
            rows.append({"relative_path": path.relative_to(root).as_posix(),
                         "bytes": saved["bytes"], "sha256": saved["sha256"]})
    return sorted(rows, key=lambda row: row["relative_path"])


def passthrough_reasons(path: Path, image: Image.Image, alpha: np.ndarray,
                        foreground: np.ndarray) -> list[str]:
    reasons = []
    if image.format != "JPEG":
        reasons.append("not_jpeg")
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        reasons.append("jpeg_extension_mismatch")
    if image.mode != "RGB":
        reasons.append("not_rgb")
    if image.getexif().get(274, 1) != 1:
        reasons.append("orientation_not_upright")
    if image.info.get("icc_profile"):
        reasons.append("icc_profile_present")
    if not np.all(alpha == 255) or not foreground.all():
        reasons.append("non_opaque_or_requires_extension")
    return reasons


def prepare_texture_input(images: Path, sparse: Path, output: Path,
                          alpha_threshold: int = 128,
                          opaque_jpeg_policy: str = "reencode") -> dict:
    if opaque_jpeg_policy not in {"reencode", "preserve-eligible"}:
        raise ValueError("opaque_jpeg_policy must be reencode or preserve-eligible")
    opt_in = opaque_jpeg_policy == "preserve-eligible"
    image_paths = sorted(path for path in images.iterdir() if path.suffix.lower() in SUPPORTED)
    if opt_in:
        images, sparse = images.resolve(strict=True), sparse.resolve(strict=True)
        output = output.resolve()
        if not images.is_dir() or not sparse.is_dir():
            raise ValueError("Source images and sparse must be directories")
        roots = (images, sparse, output)
        if any(a.is_relative_to(b) or b.is_relative_to(a)
               for index, a in enumerate(roots) for b in roots[index + 1:]):
            raise ValueError("Opt-in image, sparse and output trees must be disjoint, without nesting")
        if output.exists():
            raise FileExistsError("Opt-in output must be a new directory; preserve old and partial outputs")
        image_paths = sorted(path for path in images.iterdir() if path.suffix.lower() in SUPPORTED)
        if not image_paths:
            raise ValueError("Opt-in preparation requires supported source images")
        destinations = [name for path in image_paths for name in (path.name, path.stem + ".mask.png")]
        if len({name.casefold() for name in destinations}) != len(destinations):
            raise ValueError("Image/mask output names collide")
        for path in image_paths:
            if path.is_symlink() or path.resolve(strict=True).parent != images or not path.is_file():
                raise ValueError("Opt-in source images must be plain files directly in the source tree")
        source_sparse = sparse_records(sparse)
        implementation = file_record(Path(__file__))
        # No recursive overwrite/cleanup in this path.  A failed run stays as a
        # partial new Scene, without a completed manifest, for inspection.
        output.mkdir(parents=True, exist_ok=False)

    output_images = output / "images"
    output_sparse = output / "sparse"
    output_images.mkdir(parents=True, exist_ok=True)
    if not opt_in and output_sparse.exists():
        shutil.rmtree(output_sparse)
    shutil.copytree(sparse, output_sparse)

    records = []
    for path in image_paths:
        source = file_record(path) if opt_in else None
        with Image.open(path) as decoded:
            decoded.load()  # Reject incomplete/corrupt images before passthrough.
            rgba = np.asarray(decoded.convert("RGBA"))
            alpha = rgba[:, :, 3]
            foreground = alpha >= alpha_threshold
            reasons = passthrough_reasons(path, decoded, alpha, foreground) if opt_in else []
        rgb = rgba[:, :, :3].copy()
        if not np.any(foreground):
            raise ValueError(f"No opaque foreground in {path}")

        image_output = output_images / path.name
        mask_output = output_images / f"{path.stem}.mask.png"
        eligible = opt_in and not reasons
        if eligible:
            shutil.copyfile(path, image_output)
        else:
            # Original extension/re-encoding path, including its default JPEG
            # encoder settings, remains the default and the fallback.
            nearest = distance_transform_edt(
                ~foreground, return_distances=False, return_indices=True
            )
            filled = rgb[nearest[0], nearest[1]]
            rgb[~foreground] = filled[~foreground]
            Image.fromarray(rgb, mode="RGB").save(image_output)
        Image.fromarray((foreground.astype(np.uint8) * 255), mode="L").save(mask_output)
        row = {"name": path.name, "foreground_fraction": float(foreground.mean()),
               "image": str(image_output.resolve()), "mask": str(mask_output.resolve())}
        if opt_in:
            if os.path.samefile(path, image_output) or file_record(path) != source:
                raise ValueError("Source image changed or output aliases it")
            delivered = file_record(image_output)
            if eligible and any(delivered[key] != source[key] for key in ("bytes", "sha256")):
                raise ValueError("Eligible JPEG bytes changed")
            row.update(source_record=source, image_record=delivered, mask_record=file_record(mask_output),
                       action="copied_original_jpeg" if eligible else "legacy_reencode",
                       passthrough_eligible=bool(eligible), ineligible_reasons=reasons)
        records.append(row)

    manifest = {
        "source_images": str(images.resolve()),
        "source_sparse": str(sparse.resolve()),
        "output": str(output.resolve()),
        "count": len(records),
        "alpha_threshold": alpha_threshold,
        "image_method": "nearest opaque-pixel color extension",
        "mask_convention": "<image-stem>.mask.png; 0 background, 255 foreground",
        "images": records,
    }
    if opt_in:
        copied_sparse = sparse_records(output_sparse)
        if copied_sparse != source_sparse or sparse_records(sparse) != source_sparse:
            raise ValueError("Sparse files changed during copying")
        for row in source_sparse:
            if os.path.samefile(sparse / row["relative_path"], output_sparse / row["relative_path"]):
                raise ValueError("Copied sparse file aliases its source")
        current_names = [path.name for path in sorted(path for path in images.iterdir() if path.suffix.lower() in SUPPORTED)]
        if current_names != [path.name for path in image_paths]:
            raise ValueError("Source image identities changed during preparation")
        for row in records:
            if file_record(Path(row["source_record"]["path"])) != row["source_record"]:
                raise ValueError("Source image changed during preparation")
        if file_record(Path(__file__)) != implementation:
            raise ValueError("Preparation implementation changed during execution")
        identity = {"policy_version": PASSTHROUGH_POLICY, "requested_opaque_jpeg_policy": opaque_jpeg_policy,
                    "alpha_threshold": alpha_threshold, "implementation": implementation,
                    "source_images": str(images), "source_sparse": str(sparse),
                    "source_image_records": [{"name": row["name"], "source_record": row["source_record"]} for row in records],
                    "source_sparse_files": source_sparse}
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        manifest.update(schema="re3d-openmvs-texture-input-preserve-eligible-v1", status="completed",
                        policy_version=PASSTHROUGH_POLICY, requested_opaque_jpeg_policy=opaque_jpeg_policy,
                        implementation=implementation, identity=identity, identity_sha256=identity_hash,
                        sparse_output_files=copied_sparse,
                        image_method="Original bytes for eligible opaque upright RGB JPEG without ICC; legacy extension/reencode otherwise")
        temporary = output / ".manifest.json.writing"
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
        if (output / "manifest.json").exists():
            raise FileExistsError("Completed manifest appeared concurrently")
        temporary.rename(output / "manifest.json")
    else:
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an isolated OpenMVS input with RGB images and alpha masks."
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sparse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha-threshold", type=int, default=128)
    parser.add_argument("--opaque-jpeg-policy", choices=("reencode", "preserve-eligible"), default="reencode",
                        help="Opt-in needs a new disjoint output; eligible JPEG bytes copied, other images keep the legacy processing")
    args = parser.parse_args()
    manifest = prepare_texture_input(args.images, args.sparse, args.output, args.alpha_threshold, args.opaque_jpeg_policy)
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "images"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
