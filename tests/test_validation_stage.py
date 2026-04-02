from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.depth_bundle import save_depth_bundle
from urbangs_depth.pointcloud import write_ply
from urbangs_depth.stages.base import StageContext
from urbangs_depth.stages.stage8_validation import (
    _compute_reprojection_consistency,
    _ray_polygon_distance_xy,
    ValidationStage,
)


def _write_depth_bundle(base: Path, frame_id: str, depth: np.ndarray, conf: np.ndarray) -> str:
    bundle_path = base / f"{frame_id}.depth_bundle.npz"
    valid_mask = np.isfinite(depth).astype(np.uint8)
    save_depth_bundle(
        bundle_path,
        depth_range_m=depth.astype(np.float32),
        valid_mask=valid_mask,
        confidence=conf.astype(np.float32),
        hit_type=np.where(valid_mask > 0, 1, 0).astype(np.uint8),
        support_count=np.full(depth.shape, 8.0, dtype=np.float32),
        reproj_err_px=np.zeros(depth.shape, dtype=np.float32),
        depth_dispersion_rel=np.zeros(depth.shape, dtype=np.float32),
        incidence_score=np.ones(depth.shape, dtype=np.float32),
    )
    return str(bundle_path)


def test_reprojection_consistency_is_near_zero_for_identical_views(tmp_path: Path) -> None:
    base = tmp_path / "depth_bundle"
    base.mkdir(parents=True, exist_ok=True)
    depth = np.full((8, 16), 5.0, dtype=np.float32)
    conf = np.ones((8, 16), dtype=np.float32)
    b0 = _write_depth_bundle(base, "f0", depth, conf)
    b1 = _write_depth_bundle(base, "f1", depth, conf)

    rows = pd.DataFrame.from_records(
        [
            {
                "frame_id": "f0",
                "width": 16,
                "height": 8,
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "cx": 0.0,
                "cy": 0.0,
                "cz": 0.0,
                "bundle_path": b0,
            },
            {
                "frame_id": "f1",
                "width": 16,
                "height": 8,
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "cx": 0.0,
                "cy": 0.0,
                "cz": 0.0,
                "bundle_path": b1,
            },
        ]
    )
    bundle_cache = {b0: {"depth_range_m": depth, "valid_mask": np.ones_like(depth, dtype=np.uint8), "confidence": conf},
                    b1: {"depth_range_m": depth, "valid_mask": np.ones_like(depth, dtype=np.uint8), "confidence": conf}}

    metrics, per_frame = _compute_reprojection_consistency(
        rows,
        bundle_cache=bundle_cache,
        confidence_threshold=0.5,
    )

    assert metrics["num_pairs"] == 1
    assert metrics["reproj_abs_err_m_median"] < 1e-6
    assert metrics["reproj_rel_err_median"] < 1e-6
    assert per_frame["f0"]["reproj_rel_err_median"] < 1e-6


def test_ray_polygon_distance_xy_matches_expected_intersection() -> None:
    polygon = np.array(
        [
            [10.0, -1.0],
            [12.0, -1.0],
            [12.0, 1.0],
            [10.0, 1.0],
            [10.0, -1.0],
        ],
        dtype=np.float64,
    )
    distance = _ray_polygon_distance_xy(
        origin_xy=np.array([0.0, 0.0], dtype=np.float64),
        direction_xy=np.array([1.0, 0.0], dtype=np.float64),
        polygon_xy=polygon,
    )
    assert abs(distance - 10.0) < 1e-6


def test_stage8_writes_root_level_qc_artifacts(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    sequence_dir = dataset_root / sequence_id
    (sequence_dir / "fixed").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 8), color=(80, 80, 80)).save(sequence_dir / "fixed" / f"{sequence_id}-frame-000001.jpg")
    Image.new("RGB", (16, 8), color=(90, 90, 90)).save(sequence_dir / "fixed" / f"{sequence_id}-frame-000002.jpg")

    stage2 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "02_enu"
    stage5 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "05_sim3"
    stage6 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "06_dense"
    stage2.mkdir(parents=True, exist_ok=True)
    stage5.mkdir(parents=True, exist_ok=True)
    stage6.mkdir(parents=True, exist_ok=True)

    sequence_output = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id
    bundle_dir = sequence_output / "depth_bundle"
    stage7_quicklooks = sequence_output / "quicklooks" / "stage7"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    stage7_quicklooks.mkdir(parents=True, exist_ok=True)

    frame_ids = [f"{sequence_id}-frame-000001", f"{sequence_id}-frame-000002"]
    pd.DataFrame.from_records(
        [
            {
                "frame_id": frame_ids[0],
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "width": 16,
                "height": 8,
                "enu_x_m": 0.0,
                "enu_y_m": 0.0,
                "enu_z_m": 0.0,
            },
            {
                "frame_id": frame_ids[1],
                "frame_idx": 1,
                "timestamp_s": 0.5,
                "width": 16,
                "height": 8,
                "enu_x_m": 0.0,
                "enu_y_m": 0.0,
                "enu_z_m": 0.0,
            },
        ]
    ).to_csv(stage2 / "manifest_enu.csv", index=False)
    (stage2 / "enu_anchor.json").write_text(
        json.dumps({"lat": 0.0, "lon": 0.0, "alt": 0.0}, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame.from_records(
        [
            {
                "frame_id": frame_ids[0],
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "tx": 0.0,
                "ty": 0.0,
                "tz": 0.0,
                "cx": 0.0,
                "cy": 0.0,
                "cz": 0.0,
            },
            {
                "frame_id": frame_ids[1],
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "tx": 0.0,
                "ty": 0.0,
                "tz": 0.0,
                "cx": 0.0,
                "cy": 0.0,
                "cz": 0.0,
            },
        ]
    ).to_csv(stage5 / "poses_metric.csv", index=False)

    write_ply(stage6 / "fused_metric.ply", np.array([[0.0, 0.0, 5.0]], dtype=np.float64))
    (stage6 / "dense_meta.json").write_text(
        json.dumps(
            {
                "fused_metric_ply": str(stage6 / "fused_metric.ply"),
                "geometry_stats_json": str(stage6 / "geometry_stats.json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (stage6 / "geometry_stats.json").write_text(json.dumps({"num_points": 1}, indent=2), encoding="utf-8")

    depth = np.full((8, 16), 5.0, dtype=np.float32)
    conf_low = np.full((8, 16), 0.1, dtype=np.float32)
    conf_high = np.full((8, 16), 0.9, dtype=np.float32)
    b0 = _write_depth_bundle(bundle_dir, frame_ids[0], depth, conf_low)
    b1 = _write_depth_bundle(bundle_dir, frame_ids[1], depth, conf_high)
    Image.new("RGB", (32, 16), color=(64, 64, 64)).save(stage7_quicklooks / "sample_rgb_depth.png")

    pd.DataFrame.from_records(
        [
            {
                "frame_id": frame_ids[0],
                "timestamp": 0.0,
                "pose_id": frame_ids[0],
                "height": 8,
                "width": 16,
                "bundle_path": b0,
                "valid_ratio": 0.1,
                "mean_confidence": 0.1,
                "mesh_hit_ratio": 0.5,
                "fallback_hit_ratio": 0.5,
                "no_hit_ratio": 0.0,
                "seam_median_abs_diff_m": 3.0,
                "seam_p90_abs_diff_m": 3.0,
                "seam_valid_disagreement_ratio": 0.0,
                "render_backend": "numpy_triangle",
                "render_version": "stage7.depth_bundle.v1",
            },
            {
                "frame_id": frame_ids[1],
                "timestamp": 0.5,
                "pose_id": frame_ids[1],
                "height": 8,
                "width": 16,
                "bundle_path": b1,
                "valid_ratio": 1.0,
                "mean_confidence": 0.9,
                "mesh_hit_ratio": 0.7,
                "fallback_hit_ratio": 0.3,
                "no_hit_ratio": 0.0,
                "seam_median_abs_diff_m": 0.0,
                "seam_p90_abs_diff_m": 0.0,
                "seam_valid_disagreement_ratio": 0.0,
                "render_backend": "numpy_triangle",
                "render_version": "stage7.depth_bundle.v1",
            },
        ]
    ).to_csv(sequence_output / "depth_index.csv", index=False)

    cfg = PipelineConfig(dataset_root=dataset_root, sequence_id=sequence_id)
    result = ValidationStage().run(StageContext(config=cfg), force=True)

    flagged = pd.read_csv(cfg.sequence_output_dir / "flagged_frames.csv")
    qc = json.loads((cfg.sequence_output_dir / "qc_report.json").read_text(encoding="utf-8"))

    assert result["status"] == "ok"
    assert (cfg.sequence_output_dir / "qc_report.md").is_file()
    assert int(flagged["any_flag"].sum()) >= 1
    assert qc["qc_status"] == "WARN"
    assert len(qc["top_flagged_frames"]) >= 1
    assert (cfg.sequence_output_dir / "quicklooks" / "stage8" / "trajectory_xy.png").is_file()
