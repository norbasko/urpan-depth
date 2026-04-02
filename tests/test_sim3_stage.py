from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.linalg import left_multiply, rotate_points
from urbangs_depth.rotations import qvec_to_rotmat, rotmat_to_qvec
from urbangs_depth.stages.base import StageContext
from urbangs_depth.stages.stage5_sim3 import Sim3Stage


def _write_stage5_inputs(
    dataset_root: Path,
    sequence_id: str,
    include_outlier: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    out_stage2 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "02_enu"
    out_stage4 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "04_sfm"
    out_stage2.mkdir(parents=True, exist_ok=True)
    out_stage4.mkdir(parents=True, exist_ok=True)

    frame_ids = [f"{sequence_id}-frame-{idx:06d}" for idx in range(1, 9)]
    visual_centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [2.0, 0.1, 0.0],
            [3.0, -0.1, 0.2],
            [4.0, 0.0, 0.2],
            [5.0, 0.2, 0.3],
            [6.0, 0.1, 0.4],
        ],
        dtype=np.float64,
    )

    q = np.array([0.9659258, 0.0, 0.2588190, 0.0], dtype=np.float64)
    r = qvec_to_rotmat(q)
    scale = 3.0
    translation = np.array([10.0, -5.0, 2.0], dtype=np.float64)
    gps_enu = scale * rotate_points(visual_centers, r) + translation[None, :]
    if include_outlier:
        gps_enu[5] += np.array([40.0, 35.0, -10.0], dtype=np.float64)

    manifest_rows = []
    pose_rows = []
    pose_q = rotmat_to_qvec(np.eye(3, dtype=np.float64))
    for idx, frame_id in enumerate(frame_ids):
        manifest_rows.append(
            {
                "frame_id": frame_id,
                "timestamp_s": idx * 0.5,
                "speed": 0.0 if idx < 2 else 3.0,
                "speed3d": 0.0 if idx < 2 else 3.0,
                "enu_x_m": gps_enu[idx, 0],
                "enu_y_m": gps_enu[idx, 1],
                "enu_z_m": gps_enu[idx, 2],
            }
        )

        center = visual_centers[idx]
        tvec = -left_multiply(np.eye(3, dtype=np.float64), center)
        pose_rows.append(
            {
                "frame_id": frame_id,
                "qw": pose_q[0],
                "qx": pose_q[1],
                "qy": pose_q[2],
                "qz": pose_q[3],
                "tx": tvec[0],
                "ty": tvec[1],
                "tz": tvec[2],
                "cx": center[0],
                "cy": center[1],
                "cz": center[2],
            }
        )

    pd.DataFrame.from_records(manifest_rows).to_csv(out_stage2 / "manifest_enu.csv", index=False)
    pd.DataFrame.from_records(pose_rows).to_csv(out_stage4 / "poses_sfm.csv", index=False)
    return visual_centers, gps_enu, scale


def test_stage5_robust_alignment_filters_stationary_and_outlier(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    _, _, true_scale = _write_stage5_inputs(dataset_root, sequence_id, include_outlier=True)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        sim3_drop_stationary_frames=True,
        sim3_stationary_speed_threshold_mps=0.5,
        sim3_min_baseline_m=5.0,
        sim3_ransac_inlier_threshold_m=5.0,
        sim3_ransac_trials=512,
        sim3_huber_delta_m=5.0,
    )
    stage = Sim3Stage()
    ctx = StageContext(config=cfg)

    result = stage.run(ctx, force=True)

    sim3_json = json.loads((cfg.sequence_output_dir / "05_sim3" / "sim3.json").read_text(encoding="utf-8"))
    corr = pd.read_csv(cfg.sequence_output_dir / "05_sim3" / "correspondences_used.csv")

    assert result["status"] == "ok"
    assert abs(sim3_json["scale"] - true_scale) < 0.1
    assert sim3_json["stationary_filter_used"] is True
    assert sim3_json["stationary_frames_dropped"] == 2
    assert sim3_json["num_correspondences_used"] == 6
    assert sim3_json["num_inliers"] == 5
    assert corr["sim3_inlier"].sum() == 5


def test_stage5_requires_minimum_baseline(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    _write_stage5_inputs(dataset_root, sequence_id, include_outlier=False)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        sim3_min_baseline_m=1000.0,
    )
    stage = Sim3Stage()
    ctx = StageContext(config=cfg)

    try:
        stage.run(ctx, force=True)
    except RuntimeError as exc:
        assert "below required minimum" in str(exc)
    else:
        raise AssertionError("Expected Stage 5 to fail when the GPS baseline is too small")
