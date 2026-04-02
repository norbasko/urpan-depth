from __future__ import annotations

from pathlib import Path

import numpy as np


REQUIRED_BUNDLE_KEYS = (
    "depth_range_m",
    "valid_mask",
    "confidence",
    "hit_type",
)


def save_depth_bundle(
    path: Path,
    *,
    depth_range_m: np.ndarray,
    valid_mask: np.ndarray,
    confidence: np.ndarray,
    hit_type: np.ndarray,
    support_count: np.ndarray | None = None,
    reproj_err_px: np.ndarray | None = None,
    depth_dispersion_rel: np.ndarray | None = None,
    incidence_score: np.ndarray | None = None,
) -> None:
    depth = np.asarray(depth_range_m, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=np.uint8)
    conf = np.asarray(confidence, dtype=np.float32)
    hit = np.asarray(hit_type, dtype=np.uint8)
    shape = depth.shape
    if mask.shape != shape or conf.shape != shape or hit.shape != shape:
        raise ValueError("All bundle arrays must share the same HxW shape")

    payload: dict[str, np.ndarray] = {
        "depth_range_m": depth,
        "valid_mask": mask,
        "confidence": conf,
        "hit_type": hit,
    }
    if support_count is not None:
        payload["support_count"] = np.asarray(support_count, dtype=np.float32)
    if reproj_err_px is not None:
        payload["reproj_err_px"] = np.asarray(reproj_err_px, dtype=np.float32)
    if depth_dispersion_rel is not None:
        payload["depth_dispersion_rel"] = np.asarray(depth_dispersion_rel, dtype=np.float32)
    if incidence_score is not None:
        payload["incidence_score"] = np.asarray(incidence_score, dtype=np.float32)

    for key, value in payload.items():
        if value.shape != shape:
            raise ValueError(f"Bundle array '{key}' does not match depth shape")

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_depth_bundle(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"Depth bundle missing required arrays: {', '.join(missing)}")
    return arrays
