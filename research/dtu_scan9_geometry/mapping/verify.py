"""Recompute scan9 image identity from local JPEGs and official rectified PNGs."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin


HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_rgb(directory, record, jpeg_profile=None):
    path = directory / record["name"]
    encoded = path.read_bytes()
    if len(encoded) != record["bytes"] or digest(encoded) != record["sha256"]:
        raise ValueError(f"Encoded bytes differ for {path}")
    if "crc32" in record and f"{zlib.crc32(encoded):08x}" != record["crc32"]:
        raise ValueError(f"Official archive member CRC32 differs for {path}")
    with Image.open(io.BytesIO(encoded)) as image:
        if image.size != (1600, 1200):
            raise ValueError(f"Unexpected source raster for {path}")
        if jpeg_profile is not None:
            sampling = JpegImagePlugin.get_sampling(image)
            tables = {str(k): v for k, v in image.quantization.items()}
            if sampling != jpeg_profile["jpeg_sampling"] or tables != jpeg_profile["jpeg_quantization"]:
                raise ValueError(f"JPEG sampling or quantization tables differ for {path}")
        rgb = np.asarray(image.convert("RGB"))
    if "decoded_rgb_sha256" in record and digest(rgb) != record["decoded_rgb_sha256"]:
        raise ValueError(f"Decoded RGB bytes differ for {path}")
    return rgb


def image_mae(local, official):
    return cv2.norm(local, official, cv2.NORM_L1) / local.size


def thumbnail(rgb):
    return cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA)


def phase_diagnostic(official, local):
    a = cv2.cvtColor(official, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(local, cv2.COLOR_RGB2GRAY).astype(np.float32)
    boxes = [(x, y, x + 400, y + 400) for y in (0, 400, 800) for x in (0, 400, 800, 1200)]
    box = max(boxes, key=lambda xy: float(a[xy[1]:xy[3], xy[0]:xy[2]].std()))
    x0, y0, x1, y1 = box
    window = cv2.createHanningWindow((400, 400), cv2.CV_32F)
    shift, _ = cv2.phaseCorrelate(a[y0:y1, x0:x1], b[y0:y1, x0:x1], window)
    return list(box), np.array(shift)


def verify(jpeg_dir, png_dir):
    manifest = json.loads((HERE / "identity.json").read_text(encoding="utf-8"))
    settings = manifest["verification"]
    limits = settings["thresholds_fixed_before_matrix"]
    tolerances = settings["comparison_tolerances"]
    jpeg_names = [f"{index:08d}.jpg" for index in range(49)]
    official_names = [f"rect_{view:03d}_3_r5000.png" for view in range(1, 50)]
    by_local = {row["local_name"]: row for row in manifest["images"]}
    by_png = {row["official_png"]["name"]: row["official_png"] for row in manifest["images"]}
    if set(by_local) != set(jpeg_names) or set(by_png) != set(official_names) or len(manifest["images"]) != 49:
        raise ValueError("Frozen identities must cover all 49 input JPEGs and official light3 PNGs")

    local = []
    for name in jpeg_names:
        record = by_local[name]["local_jpeg"]
        profile = manifest["jpeg_encoding_profiles"][record["encoding_profile"]]
        local.append(load_rgb(jpeg_dir, record, profile))
    official = [load_rgb(png_dir, by_png[name]) for name in official_names]
    local_small = [thumbnail(image) for image in local]
    official_small = [thumbnail(image) for image in official]
    matrix = np.array([[image_mae(a, b) for b in official_small] for a in local_small], dtype="<f8")
    matrix_digest = digest(matrix)
    if matrix_digest != settings["thumbnail_matrix_sha256_float64_le_c_order"]:
        raise ValueError("49 by 49 thumbnail matrix differs from the historical scores")
    order = np.argsort(matrix, axis=1, kind="stable")
    winners = order[:, 0]
    if len(np.unique(winners)) != 49 or not np.array_equal(np.argmin(matrix, axis=0)[winners], np.arange(49)):
        raise ValueError("Content matching did not produce a unique mutual assignment")

    matched_maes, view_gaps, thumb_gaps, score_diffs, phase_diffs = [], [], [], [], []
    observed_ids = []
    for index, name in enumerate(jpeg_names):
        row = by_local[name]
        win, runner = (int(j) for j in order[index, :2])
        observed_ids.append(win + 1)
        if row["official_view_id"] != win + 1 or row["official_png"]["name"] != official_names[win]:
            raise ValueError(f"Observed official ID differs for {name}")
        historical = row["historical"]
        if historical["next_best_other_view_id"] != runner + 1:
            raise ValueError(f"Thumbnail runner-up differs for {name}")
        source, target = local[index], official[win]
        best = image_mae(source, target)
        second = image_mae(source, official[runner])
        mse = cv2.norm(source, target, cv2.NORM_L2SQR) / source.size
        thumb_gap = matrix[index, runner] - matrix[index, win]
        if best > limits["maximum_full_frame_winner_rgb_mae"] or thumb_gap < limits["minimum_thumbnail_other_view_mae_gap"]:
            raise ValueError(f"Historical content thresholds failed for {name}")
        measured = {
            "same_raster_full_rgb_mae_0_255": best,
            "same_raster_full_rgb_rmse_0_255": math.sqrt(mse),
            "same_raster_psnr_db": 10 * math.log10(255**2 / mse),
            "next_best_other_view_full_rgb_mae": second,
            "view_uniqueness_gap_full_rgb_mae": second - best,
            "thumbnail_best_rgb_mae": matrix[index, win],
            "thumbnail_runner_up_rgb_mae": matrix[index, runner],
            "thumbnail_view_uniqueness_gap": thumb_gap,
        }
        for key, value in measured.items():
            error = abs(value - historical[key])
            if error > tolerances["historical_full_score_absolute"]:
                raise ValueError(f"{name} {key} differs by {error}")
            score_diffs.append(float(error))
        box, shift = phase_diagnostic(target, source)
        prior_phase = historical["spatial_preprocessing_diagnostic"]
        if box != prior_phase["fixed_grid_selected_textured_patch_xyxy"]:
            raise ValueError(f"Diagnostic patch selection differs for {name}")
        phase_diffs.append(float(np.max(np.abs(shift - prior_phase["unapplied_phase_shift_xy_pixels"]))))
        matched_maes.append(best)
        view_gaps.append(second - best)
        thumb_gaps.append(float(thumb_gap))

    # Only camera 001 has all seven numbered lights plus the max-light exposure.
    anchor = manifest["lighting_anchor"]
    first_local = int(np.argmin(matrix[:, 0]))
    ranked = []
    lighting_diffs = []
    for record in anchor["images"]:
        if record["best_local_jpeg"] != jpeg_names[first_local]:
            raise ValueError("Camera 001 JPEG identity differs from the lighting receipt")
        image = official[0] if record["name"] == official_names[0] else load_rgb(png_dir, record)
        mae = image_mae(local[first_local], image)
        difference = abs(mae - record["historical_full_rgb_mae"])
        if difference > tolerances["historical_lighting_mae_absolute"]:
            raise ValueError(f"Lighting score differs for {record['name']} by {difference}")
        lighting_diffs.append(difference)
        ranked.append((mae, record["name"]))
    ranked.sort()
    if [p[1] for p in ranked[:2]] != [anchor["best_lighting"], anchor["next_lighting"]]:
        raise ValueError("Camera 001 lighting winner or runner-up differs")

    return {
        "passed": True, "jpeg_images": len(local), "official_png_images": len(official) + len(ranked) - 1,
        "thumbnail_matrix_comparisons": int(matrix.size), "thumbnail_matrix_sha256": matrix_digest,
        "observed_official_ids_in_jpeg_order": observed_ids,
        "maximum_full_frame_winner_rgb_mae": max(matched_maes),
        "minimum_full_frame_runner_up_gap": min(view_gaps), "minimum_thumbnail_runner_up_gap": min(thumb_gaps),
        "historical_per_view_fields_checked": len(score_diffs), "maximum_per_view_score_difference": max(score_diffs),
        "maximum_unapplied_diagnostic_shift_difference_pixels": max(phase_diffs),
        "camera001_lighting_mae_ranked": [{"name": n, "mae": v} for v, n in ranked],
        "camera001_lighting_winner_gap": ranked[1][0] - ranked[0][0],
        "maximum_historical_lighting_mae_difference": max(lighting_diffs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpeg-dir", type=Path, required=True, help="Retained scan9 local JPEG directory")
    parser.add_argument("--png-dir", type=Path, required=True, help="Extracted official scan9 PNG directory")
    parser.add_argument("--output", type=Path, help="New optional JSON receipt")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new receipt filename")
    cv2.setNumThreads(4)
    result = verify(args.jpeg_dir, args.png_dir)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
