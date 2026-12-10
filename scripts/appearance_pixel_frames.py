"""Explicit appearance-sampling pixel frames; no camera/depth file mutation."""
from __future__ import annotations

import json

import numpy as np


CAMERA_PIXEL_FRAMES = ("colmap-edge", "integer-center")
DEFAULT_CAMERA_PIXEL_FRAME = "colmap-edge"
SAMPLING_PROFILE = "integer-center-v2"
PHOTO_XY_PIXEL_FRAME = "integer-center"
SAMPLES_SCHEMA = "re3d-same-surface-appearance-samples-v2"
CALIBRATION_SCHEMA = "re3d-same-surface-appearance-calibration-v2"


def sampling_contract(camera_pixel_frame=DEFAULT_CAMERA_PIXEL_FRAME,
                      sampling_profile=SAMPLING_PROFILE):
    if camera_pixel_frame not in CAMERA_PIXEL_FRAMES:
        raise ValueError(f"Unknown camera pixel frame: {camera_pixel_frame}")
    if sampling_profile != SAMPLING_PROFILE:
        raise ValueError(f"Unsupported appearance sampling profile: {sampling_profile}")
    offset = -.5 if camera_pixel_frame == "colmap-edge" else 0.
    return {"schema": "re3d-appearance-pixel-contract-v2",
            "sampling_profile": sampling_profile, "camera_pixel_frame": camera_pixel_frame,
            "photo_xy_pixel_frame": PHOTO_XY_PIXEL_FRAME, "samples_schema": SAMPLES_SCHEMA,
            "camera_to_array_offset": [offset, offset],
            "ray_coordinate_policy": "source camera K with matched source-frame coordinates; do not feed array coordinates to an unshifted K",
            "array_coordinate_policy": "image gates and bilinear use saved array integer-center photo_xy; no second halfpixel correction"}


def _pixels(xy):
    value = np.asarray(xy, np.float64)
    if value.ndim < 1 or value.shape[-1] != 2:
        raise ValueError("Pixel coordinates require a final dimension of2")
    # Projections with invalid Z may be NaN; the caller retains its bounds gate.
    return value


def camera_to_array_pixels(xy, camera_pixel_frame=DEFAULT_CAMERA_PIXEL_FRAME,
                           sampling_profile=SAMPLING_PROFILE):
    contract = sampling_contract(camera_pixel_frame, sampling_profile)
    return _pixels(xy) + np.asarray(contract["camera_to_array_offset"])


def array_to_camera_pixels(xy, camera_pixel_frame=DEFAULT_CAMERA_PIXEL_FRAME,
                           sampling_profile=SAMPLING_PROFILE):
    contract = sampling_contract(camera_pixel_frame, sampling_profile)
    return _pixels(xy) - np.asarray(contract["camera_to_array_offset"])


def _scalar_string(samples, name):
    if name not in samples:
        raise ValueError(f"Legacy/unversioned appearance cache lacks {name}; rebuild a v2 cache in a new Scene, do not relabel or migrate it")
    value = np.asarray(samples[name])
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"Appearance cache {name} must be a scalar Unicode string")
    return str(value.item())


def require_array_sample_contract(samples, expected_camera_frame=None,
                                  expected_profile=SAMPLING_PROFILE):
    """Validate an already loaded v2 sample mapping/NPZ without opening files.

    Old caches deliberately fail closed. This function does not shift saved
    coordinates: their source/array relation is checked, not applied twice.
    """
    schema = _scalar_string(samples, "samples_schema")
    profile = _scalar_string(samples, "sampling_profile")
    camera_frame = _scalar_string(samples, "camera_pixel_frame")
    array_frame = _scalar_string(samples, "photo_xy_pixel_frame")
    if schema != SAMPLES_SCHEMA or profile != expected_profile or array_frame != PHOTO_XY_PIXEL_FRAME:
        raise ValueError("Appearance cache schema/profile/photo_xy frame differs from the required v2 array-center contract")
    if expected_camera_frame is not None and camera_frame != expected_camera_frame:
        raise ValueError("Appearance cache source-camera frame does not match the manifest")
    contract = sampling_contract(camera_frame, profile)
    try:
        declared = json.loads(_scalar_string(samples, "pixel_contract_json"))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Appearance cache pixel contract JSON is invalid") from error
    if declared != contract:
        raise ValueError("Appearance cache pixel contract differs from its explicit frame/profile")
    identity = _scalar_string(samples, "sampling_identity")
    if len(identity) != 64 or any(character not in "0123456789abcdef" for character in identity):
        raise ValueError("Appearance cache requires a versioned SHA256 sampling identity")
    if "photo_xy" not in samples or "photo_xy_source_camera" not in samples:
        raise ValueError("Appearance cache lacks source/array coordinate evidence; rebuild v2 in a new Scene")
    array_xy = np.asarray(samples["photo_xy"], np.float64)
    source_xy = np.asarray(samples["photo_xy_source_camera"], np.float64)
    if (array_xy.ndim != 2 or array_xy.shape[1] != 2 or source_xy.shape != array_xy.shape
            or not np.isfinite(array_xy).all() or not np.isfinite(source_xy).all()
            or not np.array_equal(array_xy, camera_to_array_pixels(source_xy, camera_frame, profile))):
        raise ValueError("Saved photo_xy is not the declared source projection converted exactly once to array centers")
    return contract
