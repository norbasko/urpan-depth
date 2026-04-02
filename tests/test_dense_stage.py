from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.pointcloud import write_ply, write_ply_mesh
from urbangs_depth.stages.base import StageContext
from urbangs_depth.stages.stage6_dense import DenseStage, _build_temporal_source_lists, _global_depth_bounds


def _write_stage6_inputs(dataset_root: Path, sequence_id: str, centers: np.ndarray) -> None:
    stage4 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "04_sfm"
    stage5 = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "05_sim3"
    sparse_dir = stage4 / "sparse" / "0"
    sparse_txt_dir = stage4 / "sparse_txt"
    cube_dir = stage4 / "cubemap" / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    sparse_txt_dir.mkdir(parents=True, exist_ok=True)
    cube_dir.mkdir(parents=True, exist_ok=True)
    stage5.mkdir(parents=True, exist_ok=True)

    for face in ("front", "right", "back", "left", "up", "down"):
        face_dir = cube_dir / f"pano_{face}"
        face_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, centers.shape[0] + 1):
            (face_dir / f"{sequence_id}-frame-{idx:06d}.jpg").write_bytes(b"mock")

    image_lines = [
        "# Mock COLMAP images.txt",
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
        "# POINTS2D[]",
    ]
    point_lines = [
        "# 3D point list with one line of data per point:",
        "# POINT3D_ID X Y Z R G B ERROR TRACK[]",
    ]
    point_ids = list(range(1, 17))
    for point_id in point_ids:
        x = ((point_id % 4) - 1.5) * 0.2
        y = ((point_id // 4) - 1.5) * 0.2
        z = 5.0 + 0.05 * point_id
        point_lines.append(f"{point_id} {x:.6f} {y:.6f} {z:.6f} 128 128 128 0.5")
    image_id = 1
    for idx in range(1, centers.shape[0] + 1):
        frame_id = f"{sequence_id}-frame-{idx:06d}"
        for camera_id, face in enumerate(("front", "right", "back", "left", "up", "down"), start=1):
            image_lines.append(f"{image_id} 1 0 0 0 0 0 0 {camera_id} pano_{face}/{frame_id}.jpg")
            obs = " ".join(f"{j}.0 {j}.0 {point_id}" for j, point_id in enumerate(point_ids))
            image_lines.append(obs)
            image_id += 1
    (sparse_txt_dir / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (sparse_txt_dir / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="utf-8")

    (stage4 / "sfm_meta.json").write_text(
        json.dumps(
            {
                "sparse_model_dir": str(sparse_dir),
                "sparse_txt_dir": str(sparse_txt_dir),
                "cubemap_image_dir": str(cube_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (stage5 / "sim3.json").write_text(
        json.dumps(
            {
                "scale": 1.0,
                "rotation": np.eye(3, dtype=np.float64).tolist(),
                "translation": [0.0, 0.0, 0.0],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame.from_records(
        [
            {
                "frame_id": f"{sequence_id}-frame-{idx:06d}",
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "tx": -float(center[0]),
                "ty": -float(center[1]),
                "tz": -float(center[2]),
                "cx": float(center[0]),
                "cy": float(center[1]),
                "cz": float(center[2]),
            }
            for idx, center in enumerate(centers, start=1)
        ]
    ).to_csv(stage5 / "poses_metric.csv", index=False)


def _cmd_output_path(cmd: list[str]) -> Path:
    return Path(cmd[cmd.index("--output_path") + 1])


def test_stage6_writes_geometry_stats_and_global_mesh(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    _write_stage6_inputs(dataset_root, sequence_id, centers)

    point_sets = [center[None, :] + np.array([[0.0, 0.0, 5.0], [0.1, 0.0, 5.0], [-0.1, 0.1, 5.2]]) for center in centers]
    fused_points = np.vstack(point_sets)
    mesh_vertices = np.array(
        [
            [-1.0, -1.0, 5.0],
            [0.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [-1.0, 0.0, 5.0],
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
            [-1.0, 1.0, 5.0],
            [0.0, 1.0, 5.0],
            [1.0, 1.0, 5.0],
            [2.0, -1.0, 5.0],
            [2.0, 0.0, 5.0],
            [2.0, 1.0, 5.0],
        ],
        dtype=np.float64,
    )
    mesh_faces = np.array(
        [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [3, 4, 7],
            [3, 7, 6],
            [4, 5, 8],
            [4, 8, 7],
            [2, 9, 10],
            [2, 10, 5],
            [5, 10, 11],
            [5, 11, 8],
        ],
        dtype=np.int64,
    )

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        subcmd = cmd[1]
        if subcmd == "stereo_fusion":
            fused = _cmd_output_path(cmd)
            fused.parent.mkdir(parents=True, exist_ok=True)
            write_ply(fused, fused_points)
            return
        if subcmd == "poisson_mesher":
            meshed = _cmd_output_path(cmd)
            meshed.parent.mkdir(parents=True, exist_ok=True)
            write_ply_mesh(meshed, mesh_vertices, mesh_faces)
            return

    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.run_cmd", fake_run_cmd)
    monkeypatch.setattr(
        "urbangs_depth.stages.stage6_dense.shutil.copy2",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("copy2 should not be used for Stage 6 copy-back")),
    )

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        dense_coverage_min_points=1,
        dense_coverage_radius_m=6.0,
        dense_mesh_min_points=10,
        dense_mesh_min_faces=2,
        dense_mesh_min_coverage_ratio=0.5,
    )
    result = DenseStage().run(StageContext(config=cfg), force=True)

    meta = json.loads((cfg.sequence_output_dir / "06_dense" / "dense_meta.json").read_text(encoding="utf-8"))
    stats = json.loads(Path(meta["geometry_stats_json"]).read_text(encoding="utf-8"))
    point_conf = np.load(meta["fused_metric_point_confidence_npy"])
    patch_match_cfg = (cfg.sequence_output_dir / "06_dense" / "workspace" / "stereo" / "patch-match.cfg").read_text(
        encoding="utf-8"
    )

    assert result["status"] == "ok"
    assert meta["preferred_mesh_name"] == "global"
    assert stats["mesh_backend_available"] is True
    assert stats["num_points"] == fused_points.shape[0]
    assert stats["num_mesh_faces"] == mesh_faces.shape[0]
    assert stats["confidence_source"] == "density_proxy"
    assert point_conf.shape[0] == fused_points.shape[0]
    assert float(point_conf.min()) >= 0.0
    assert float(point_conf.max()) <= 1.0
    assert "pano_front" in patch_match_cfg
    assert "pano_up" not in patch_match_cfg


def test_stage6_selects_subsequence_mesh_when_global_coverage_is_too_low(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    _write_stage6_inputs(dataset_root, sequence_id, centers)

    fused_points = np.array(
        [
            [0.0, -0.5, 5.0],
            [0.0, 0.5, 5.0],
            [1.0, -0.5, 5.0],
            [1.0, 0.5, 5.0],
        ],
        dtype=np.float64,
    )
    mesh_vertices = np.array(
        [
            [-0.5, -0.5, 5.0],
            [0.5, -0.5, 5.0],
            [1.5, -0.5, 5.0],
            [-0.5, 0.5, 5.0],
            [0.5, 0.5, 5.0],
            [1.5, 0.5, 5.0],
        ],
        dtype=np.float64,
    )
    mesh_faces = np.array(
        [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
        ],
        dtype=np.int64,
    )

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        subcmd = cmd[1]
        if subcmd == "stereo_fusion":
            fused = _cmd_output_path(cmd)
            fused.parent.mkdir(parents=True, exist_ok=True)
            write_ply(fused, fused_points)
            return
        if subcmd == "poisson_mesher":
            meshed = _cmd_output_path(cmd)
            meshed.parent.mkdir(parents=True, exist_ok=True)
            write_ply_mesh(meshed, mesh_vertices, mesh_faces)
            return

    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.run_cmd", fake_run_cmd)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        dense_coverage_min_points=1,
        dense_coverage_radius_m=6.0,
        dense_mesh_min_points=4,
        dense_mesh_min_faces=2,
        dense_mesh_min_coverage_ratio=0.6,
        dense_mesh_subsequence_window=2,
        dense_mesh_subsequence_stride=2,
    )
    DenseStage().run(StageContext(config=cfg), force=True)

    meta = json.loads((cfg.sequence_output_dir / "06_dense" / "dense_meta.json").read_text(encoding="utf-8"))

    assert meta["preferred_mesh_name"].startswith("subseq_")
    assert Path(meta["preferred_mesh_ply"]).is_file()
    assert len(meta["mesh_backends"]) >= 2


def test_build_temporal_source_lists_excludes_same_frame_rig_views() -> None:
    image_names = [
        "pano_front/GS000001-frame-000001.jpg",
        "pano_front/GS000001-frame-000002.jpg",
        "pano_front/GS000001-frame-000003.jpg",
        "pano_right/GS000001-frame-000001.jpg",
        "pano_right/GS000001-frame-000002.jpg",
    ]

    source_map = _build_temporal_source_lists(image_names, temporal_window=1)

    assert source_map["pano_front/GS000001-frame-000002.jpg"] == [
        "pano_front/GS000001-frame-000001.jpg",
        "pano_front/GS000001-frame-000003.jpg",
    ]
    assert "pano_right/GS000001-frame-000002.jpg" not in source_map["pano_front/GS000001-frame-000002.jpg"]


def test_global_depth_bounds_clamps_to_floor() -> None:
    bounds = _global_depth_bounds(
        {
            "img_a": {
                "depth_min": 3.4e-13,
                "depth_max": 50.0,
                "valid_depth_range": True,
            },
            "img_b": {
                "depth_min": 1.2,
                "depth_max": 75.0,
                "valid_depth_range": True,
            },
        },
        depth_min_floor_m=0.2,
    )

    assert bounds == (0.2, 75.0)


def test_stage6_filters_dense_images_to_sparse_registrations(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    _write_stage6_inputs(dataset_root, sequence_id, centers)

    sparse_txt = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "04_sfm" / "sparse_txt" / "images.txt"
    sparse_txt.write_text(
        "\n".join(
            [
                "# Mock COLMAP images.txt",
                "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
                "# POINTS2D[]",
                "1 1 0 0 0 0 0 0 1 pano_front/GS000001-frame-000001.jpg",
                "0.0 0.0 1 1.0 1.0 2 2.0 2.0 3",
                "2 1 0 0 0 0 0 0 2 pano_front/GS000001-frame-000002.jpg",
                "0.0 0.0 1 1.0 1.0 2 2.0 2.0 3",
                "3 1 0 0 0 0 0 0 3 pano_back/GS000001-frame-000001.jpg",
                "0.0 0.0 1 1.0 1.0 2 2.0 2.0 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "04_sfm" / "sparse_txt" / "points3D.txt").write_text(
        "\n".join(
            [
                "# 3D point list with one line of data per point:",
                "# POINT3D_ID X Y Z R G B ERROR TRACK[]",
                "1 0.0 0.0 5.0 128 128 128 0.5",
                "2 0.2 0.0 5.2 128 128 128 0.5",
                "3 -0.2 0.0 5.4 128 128 128 0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    fused_points = np.array([[0.0, 0.0, 5.0]], dtype=np.float64)

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        subcmd = cmd[1]
        if subcmd == "stereo_fusion":
            fused = _cmd_output_path(cmd)
            fused.parent.mkdir(parents=True, exist_ok=True)
            write_ply(fused, fused_points)
            return
        if subcmd == "poisson_mesher":
            meshed = _cmd_output_path(cmd)
            meshed.parent.mkdir(parents=True, exist_ok=True)
            write_ply_mesh(
                meshed,
                np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0]], dtype=np.float64),
                np.array([[0, 1, 2]], dtype=np.int64),
            )
            return

    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.run_cmd", fake_run_cmd)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        dense_coverage_min_points=1,
        dense_coverage_radius_m=6.0,
        dense_mesh_min_points=1,
        dense_mesh_min_faces=1,
        dense_mesh_min_coverage_ratio=0.0,
        dense_patch_match_min_sparse_points=3,
    )
    DenseStage().run(StageContext(config=cfg), force=True)

    dense_image_list = (cfg.sequence_output_dir / "06_dense" / "dense_image_list.txt").read_text(encoding="utf-8").splitlines()

    assert dense_image_list == [
        "pano_back/GS000001-frame-000001.jpg",
        "pano_front/GS000001-frame-000001.jpg",
        "pano_front/GS000001-frame-000002.jpg",
    ]


def test_stage6_filters_out_images_without_positive_sparse_depth_range(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    _write_stage6_inputs(dataset_root, sequence_id, centers)

    sparse_txt_dir = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "04_sfm" / "sparse_txt"
    (sparse_txt_dir / "images.txt").write_text(
        "\n".join(
            [
                "# Mock COLMAP images.txt",
                "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
                "# POINTS2D[]",
                "1 1 0 0 0 0 0 0 1 pano_front/GS000001-frame-000001.jpg",
                "0.0 0.0 1 1.0 1.0 2 2.0 2.0 3",
                "2 1 0 0 0 0 0 0 2 pano_front/GS000001-frame-000002.jpg",
                "0.0 0.0 1 1.0 1.0 2 2.0 2.0 3",
                "3 1 0 0 0 0 0 0 3 pano_back/GS000001-frame-000001.jpg",
                "0.0 0.0 101 1.0 1.0 102 2.0 2.0 103",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (sparse_txt_dir / "points3D.txt").write_text(
        "\n".join(
            [
                "# 3D point list with one line of data per point:",
                "# POINT3D_ID X Y Z R G B ERROR TRACK[]",
                "1 0.0 0.0 5.0 128 128 128 0.5",
                "2 0.2 0.0 5.2 128 128 128 0.5",
                "3 -0.2 0.0 5.4 128 128 128 0.5",
                "101 0.0 0.0 -5.0 128 128 128 0.5",
                "102 0.2 0.0 -5.2 128 128 128 0.5",
                "103 -0.2 0.0 -5.4 128 128 128 0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    fused_points = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]], dtype=np.float64)
    patch_match_cmds: list[list[str]] = []

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        subcmd = cmd[1]
        if subcmd == "patch_match_stereo":
            patch_match_cmds.append(cmd)
            return
        if subcmd == "stereo_fusion":
            fused = _cmd_output_path(cmd)
            fused.parent.mkdir(parents=True, exist_ok=True)
            write_ply(fused, fused_points)
            return
        if subcmd == "poisson_mesher":
            meshed = _cmd_output_path(cmd)
            meshed.parent.mkdir(parents=True, exist_ok=True)
            write_ply_mesh(
                meshed,
                np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0]], dtype=np.float64),
                np.array([[0, 1, 2]], dtype=np.int64),
            )
            return

    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage6_dense.run_cmd", fake_run_cmd)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        dense_coverage_min_points=1,
        dense_coverage_radius_m=6.0,
        dense_mesh_min_points=1,
        dense_mesh_min_faces=1,
        dense_mesh_min_coverage_ratio=0.0,
        dense_patch_match_min_sparse_points=3,
        dense_mvs_faces=("front", "back"),
    )
    DenseStage().run(StageContext(config=cfg), force=True)

    dense_image_list = (cfg.sequence_output_dir / "06_dense" / "dense_image_list.txt").read_text(encoding="utf-8").splitlines()
    depth_stats = json.loads((cfg.sequence_output_dir / "06_dense" / "dense_sparse_depth_stats.json").read_text(encoding="utf-8"))
    dense_meta = json.loads((cfg.sequence_output_dir / "06_dense" / "dense_meta.json").read_text(encoding="utf-8"))

    assert dense_image_list == [
        "pano_front/GS000001-frame-000001.jpg",
        "pano_front/GS000001-frame-000002.jpg",
    ]
    assert depth_stats["pano_back/GS000001-frame-000001.jpg"]["valid_depth_range"] is False
    assert depth_stats["pano_front/GS000001-frame-000001.jpg"]["valid_depth_range"] is True
    assert dense_meta["num_dense_sparse_depth_valid_images"] == 2
    assert dense_meta["patch_match_depth_min"] > 0.0
    assert dense_meta["patch_match_depth_max"] > dense_meta["patch_match_depth_min"]
    assert any("--PatchMatchStereo.depth_min" in cmd for cmd in patch_match_cmds)
