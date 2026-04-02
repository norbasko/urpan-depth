from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.depth_bundle import load_depth_bundle
from urbangs_depth.pointcloud import write_ply, write_ply_mesh
from urbangs_depth.stages.base import StageContext
from urbangs_depth.stages.stage7_raycast import _raycast_mesh_numpy, _seam_metrics, RaycastStage


def test_raycast_mesh_numpy_hits_front_plane() -> None:
    vertices = np.array(
        [
            [-1.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [1.0, 1.0, 5.0],
            [-1.0, 1.0, 5.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    origins = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    rays = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)

    depth, face_idx = _raycast_mesh_numpy(vertices, faces, origins, rays, dmin=0.1, dmax=100.0)

    assert face_idx[0] >= 0
    assert abs(float(depth[0]) - 5.0) < 1e-6


def test_seam_metrics_zero_for_matching_columns() -> None:
    depth = np.array(
        [
            [5.0, 2.0, 5.0],
            [6.0, 3.0, 6.0],
        ],
        dtype=np.float32,
    )
    valid_mask = np.array(
        [
            [1, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.uint8,
    )

    seam_median, seam_p90, seam_disagree = _seam_metrics(depth, valid_mask)

    assert seam_median == 0.0
    assert seam_p90 == 0.0
    assert seam_disagree == 0.0


def test_stage7_writes_depth_bundles_and_root_index(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    sequence_dir = dataset_root / sequence_id
    (sequence_dir / "fixed").mkdir(parents=True, exist_ok=True)
    image_path = sequence_dir / "fixed" / f"{sequence_id}-frame-000001.jpg"
    Image.new("RGB", (16, 9), color=(80, 120, 160)).save(image_path)

    stage2 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "02_enu"
    stage5 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "05_sim3"
    stage6 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "06_dense"
    stage2.mkdir(parents=True, exist_ok=True)
    stage5.mkdir(parents=True, exist_ok=True)
    stage6.mkdir(parents=True, exist_ok=True)

    frame_id = f"{sequence_id}-frame-000001"
    pd.DataFrame.from_records(
        [
            {
                "frame_id": frame_id,
                "image_path": "fixed/" + image_path.name,
                "width": 16,
                "height": 9,
                "timestamp_s": 0.0,
            }
        ]
    ).to_csv(stage2 / "manifest_enu.csv", index=False)
    pd.DataFrame.from_records(
        [
            {
                "frame_id": frame_id,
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
            }
        ]
    ).to_csv(stage5 / "poses_metric.csv", index=False)

    points = np.array(
        [
            [0.0, 0.0, 5.0],
            [5.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    mesh_vertices = np.array(
        [
            [-2.0, -2.0, 5.0],
            [2.0, -2.0, 5.0],
            [2.0, 2.0, 5.0],
            [-2.0, 2.0, 5.0],
        ],
        dtype=np.float64,
    )
    mesh_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    write_ply(stage6 / "fused_metric.ply", points)
    np.save(stage6 / "fused_metric.point_confidence.npy", np.array([1.0, 0.8], dtype=np.float32))
    write_ply_mesh(
        stage6 / "mesh_metric.ply",
        mesh_vertices,
        mesh_faces,
        face_confidence=np.array([1.0, 1.0], dtype=np.float32),
    )
    np.save(stage6 / "mesh_metric.face_confidence.npy", np.array([1.0, 1.0], dtype=np.float32))
    (stage6 / "dense_meta.json").write_text(
        json.dumps(
            {
                "fused_metric_ply": str(stage6 / "fused_metric.ply"),
                "fused_metric_point_confidence_npy": str(stage6 / "fused_metric.point_confidence.npy"),
                "preferred_mesh_ply": str(stage6 / "mesh_metric.ply"),
                "preferred_mesh_face_confidence_npy": str(stage6 / "mesh_metric.face_confidence.npy"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cfg = PipelineConfig(dataset_root=dataset_root, sequence_id=sequence_id, raycast_chunk_rows=2, raycast_backend="numpy")
    result = RaycastStage().run(StageContext(config=cfg), force=True)

    index_df = pd.read_csv(cfg.sequence_output_dir / "depth_index.csv")
    bundle = load_depth_bundle(cfg.sequence_output_dir / "depth_bundle" / f"{frame_id}.depth_bundle.npz")

    assert result["status"] == "ok"
    assert bundle["depth_range_m"].shape == (9, 16)
    assert bundle["hit_type"].shape == (9, 16)
    assert bundle["valid_mask"].shape == (9, 16)
    assert abs(float(bundle["depth_range_m"][4, 8]) - 5.0) < 1e-4
    assert int(bundle["hit_type"][4, 8]) == 1
    assert float(index_df.loc[0, "mesh_hit_ratio"]) > 0.0
    assert float(index_df.loc[0, "fallback_hit_ratio"]) > 0.0
    assert float(index_df.loc[0, "no_hit_ratio"]) < 1.0
    assert "seam_p90_abs_diff_m" in index_df.columns
    assert (cfg.sequence_output_dir / "quicklooks" / "stage7" / f"{frame_id}_rgb_depth.png").is_file()
