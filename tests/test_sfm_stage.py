from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.linalg import left_multiply, matmul33
from urbangs_depth.rotations import rotmat_to_qvec
from urbangs_depth.spherical import FACE_ORDER, face_rotation_pano_to_face
from urbangs_depth.stages.stage4_sfm import (
    _aggregate_panorama_poses,
    _best_sparse_model_dir,
    _colmap_gpu_option,
    _extract_frame_face,
    _rig_config_payload,
    _simple_pinhole_params,
    SfMStage,
)
from urbangs_depth.stages.base import StageContext


def _write_image(path: Path, size: tuple[int, int] = (64, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(96, 128, 160)).save(path)


def _write_manifest_enu(path: Path, frame_ids: list[str], sequence_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sequence_dir = path.parents[3] / sequence_id
    rows = []
    for idx, frame_id in enumerate(frame_ids):
        rows.append(
            {
                "frame_idx": idx,
                "source_row_idx": idx,
                "frame_id": frame_id,
                "timestamp_s": idx * 0.5,
                "frame_timestamp_s": idx * 0.5,
                "image_path": f"fixed/{frame_id}.jpg",
                "image_name": f"{frame_id}.jpg",
                "width": 64,
                "height": 32,
                "lat": 39.0 + idx * 1e-4,
                "lon": -84.0 + idx * 1e-4,
                "alt": 200.0 + idx,
                "speed": 1.0,
                "speed3d": 1.0,
                "date_utc": f"2020-01-01 00:00:0{idx}+00:00",
                "gps_enu_x": float(idx),
                "gps_enu_y": 0.0,
                "gps_enu_z": 0.0,
                "gps_enu_x_smooth": float(idx),
                "gps_enu_y_smooth": 0.0,
                "gps_enu_z_smooth": 0.0,
                "enu_x_m": float(idx),
                "enu_y_m": 0.0,
                "enu_z_m": 0.0,
            }
        )
        _write_image(sequence_dir / "fixed" / f"{frame_id}.jpg")

    pd.DataFrame.from_records(rows).to_csv(path, index=False)


def _write_mock_images_txt(path: Path, frame_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Mock COLMAP images.txt",
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
        "# POINTS2D[]",
    ]
    image_id = 1
    for frame_idx, frame_id in enumerate(frame_ids):
        center = np.array([float(frame_idx), 0.0, 0.0], dtype=np.float64)
        r_wp = np.eye(3, dtype=np.float64)
        t_wp = -left_multiply(r_wp, center)
        for face in FACE_ORDER:
            r_fp = face_rotation_pano_to_face(face)
            r_wf = matmul33(r_fp, r_wp)
            t_wf = left_multiply(r_fp, t_wp)
            q = rotmat_to_qvec(r_wf)
            lines.append(
                f"{image_id} {q[0]} {q[1]} {q[2]} {q[3]} "
                f"{t_wf[0]} {t_wf[1]} {t_wf[2]} 1 pano_{face}/{frame_id}.jpg"
            )
            lines.append("")
            image_id += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mock_points3d_txt(path: Path) -> None:
    path.write_text("1 0.0 0.0 1.0 255 128 64 0.5\n", encoding="utf-8")


def test_aggregate_panorama_poses_recovers_centers(tmp_path: Path) -> None:
    from urbangs_depth.colmap_io import read_images_txt

    images_txt = tmp_path / "images.txt"
    frame_ids = ["GS000001-frame-000001", "GS000001-frame-000002"]
    _write_mock_images_txt(images_txt, frame_ids)
    colmap_images = read_images_txt(images_txt)

    poses = _aggregate_panorama_poses(colmap_images, {frame_id: idx for idx, frame_id in enumerate(frame_ids)})

    assert poses["frame_id"].tolist() == frame_ids
    assert np.allclose(poses[["cx", "cy", "cz"]].to_numpy(dtype=np.float64), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert np.allclose(poses[["qw", "qx", "qy", "qz"]].to_numpy(dtype=np.float64), np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
    assert np.all(poses["num_faces"].to_numpy(dtype=np.int64) == 6)


def test_stage4_mock_colmap_writes_pose_export_and_meta(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    frame_ids = [
        "GS000001-frame-000001",
        "GS000001-frame-000002",
        "GS000001-frame-000003",
    ]
    manifest_path = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "02_enu" / "manifest_enu.csv"
    _write_manifest_enu(manifest_path, frame_ids, sequence_id)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        cube_face_size=32,
        sfm_min_pose_recovery_ratio=0.6,
    )
    stage = SfMStage()
    ctx = StageContext(config=cfg)
    seen_commands: list[list[str]] = []

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        seen_commands.append(cmd)
        subcmd = cmd[1]
        out_dir = cfg.sequence_output_dir / "04_sfm"
        sparse_root = out_dir / "sparse"
        sparse_txt = out_dir / "sparse_txt"
        if subcmd == "feature_extractor":
            database_path = Path(cmd[cmd.index("--database_path") + 1])
            database_path.parent.mkdir(parents=True, exist_ok=True)
            database_path.write_text("", encoding="utf-8")
            return
        if subcmd == "rig_configurator":
            return
        if subcmd == "sequential_matcher":
            return
        if subcmd == "mapper":
            model_dir = sparse_root / "0"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "images.bin").write_bytes(b"mock-images-bin")
            return
        if subcmd == "model_analyzer":
            raise AssertionError("model_analyzer should be handled via subprocess.run")
        if subcmd == "model_converter":
            _write_mock_images_txt(sparse_txt / "images.txt", frame_ids[:2])
            _write_mock_points3d_txt(sparse_txt / "points3D.txt")
            (sparse_txt / "cameras.txt").write_text("# mock\n", encoding="utf-8")
            return
        raise AssertionError(f"Unexpected COLMAP subcommand: {subcmd}")

    class Proc:
        def __init__(self, stdout: str, stderr: str = "") -> None:
            self.stdout = stdout
            self.stderr = stderr

    def fake_subprocess_run(cmd, check=False, capture_output=True, text=True):
        if cmd[1] == "feature_extractor":
            return Proc("--FeatureExtraction.use_gpu arg (=1)\n")
        if cmd[1] == "sequential_matcher":
            return Proc("--FeatureMatching.use_gpu arg (=1)\n")
        if cmd[1] == "model_analyzer":
            return Proc(
                "\n".join(
                    [
                        "Registered frames: 12",
                        "Registered images: 12",
                        "Points: 321",
                        "Observations: 1500",
                    ]
                )
            )
        raise AssertionError(f"Unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.run_cmd", fake_run_cmd)
    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.subprocess.run", fake_subprocess_run)

    result = stage.run(ctx, force=True)

    poses_path = cfg.sequence_output_dir / "04_sfm" / "poses_sfm.csv"
    meta_path = cfg.sequence_output_dir / "04_sfm" / "sfm_meta.json"

    poses = pd.read_csv(poses_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert result["status"] == "ok"
    assert poses["frame_id"].tolist() == frame_ids[:2]
    assert meta["matching_strategy"] == "sequential"
    assert meta["valid_frame_count"] == 3
    assert meta["num_panorama_poses"] == 2
    assert abs(meta["pose_recovery_ratio"] - (2.0 / 3.0)) < 1e-9
    assert meta["missing_frame_ids"] == [frame_ids[2]]
    assert meta["virtual_view_layout"] == "rigged_cubemap"
    assert meta["selected_model_metrics"]["registered_images"] == 12
    assert Path(result["poses_sfm_csv"]).is_file()
    assert Path(result["sfm_meta_json"]).is_file()
    assert (cfg.sequence_output_dir / "04_sfm" / "rig_config.json").is_file()
    assert (cfg.sequence_output_dir / "04_sfm" / "cubemap" / "masks" / "pano_front" / f"{frame_ids[0]}.jpg.png").is_file()

    command_names = [cmd[1] for cmd in seen_commands]
    assert command_names == [
        "feature_extractor",
        "rig_configurator",
        "sequential_matcher",
        "mapper",
        "model_converter",
    ]
    feature_cmd = seen_commands[0]
    assert "--ImageReader.mask_path" in feature_cmd
    assert "--ImageReader.single_camera_per_folder" in feature_cmd
    matcher_cmd = seen_commands[2]
    assert "--FeatureMatching.rig_verification" in matcher_cmd
    assert "--FeatureMatching.skip_image_pairs_in_same_frame" in matcher_cmd
    mapper_cmd = seen_commands[3]
    assert "--Mapper.ba_refine_sensor_from_rig" in mapper_cmd


def test_stage4_mock_colmap_enforces_recovery_threshold(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    frame_ids = [
        "GS000001-frame-000001",
        "GS000001-frame-000002",
        "GS000001-frame-000003",
    ]
    manifest_path = dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / sequence_id / "02_enu" / "manifest_enu.csv"
    _write_manifest_enu(manifest_path, frame_ids, sequence_id)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        cube_face_size=32,
        sfm_min_pose_recovery_ratio=0.8,
    )
    stage = SfMStage()
    ctx = StageContext(config=cfg)

    def fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def fake_run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
        subcmd = cmd[1]
        out_dir = cfg.sequence_output_dir / "04_sfm"
        sparse_root = out_dir / "sparse"
        sparse_txt = out_dir / "sparse_txt"
        if subcmd == "feature_extractor":
            database_path = Path(cmd[cmd.index("--database_path") + 1])
            database_path.parent.mkdir(parents=True, exist_ok=True)
            database_path.write_text("", encoding="utf-8")
            return
        if subcmd == "rig_configurator":
            return
        if subcmd == "sequential_matcher":
            return
        if subcmd == "mapper":
            model_dir = sparse_root / "0"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "images.bin").write_bytes(b"mock-images-bin")
            return
        if subcmd == "model_converter":
            _write_mock_images_txt(sparse_txt / "images.txt", frame_ids[:2])
            _write_mock_points3d_txt(sparse_txt / "points3D.txt")
            return
        raise AssertionError(f"Unexpected COLMAP subcommand: {subcmd}")

    class Proc:
        def __init__(self, stdout: str, stderr: str = "") -> None:
            self.stdout = stdout
            self.stderr = stderr

    def fake_subprocess_run(cmd, check=False, capture_output=True, text=True):
        if cmd[1] == "feature_extractor":
            return Proc("--FeatureExtraction.use_gpu arg (=1)\n")
        if cmd[1] == "sequential_matcher":
            return Proc("--FeatureMatching.use_gpu arg (=1)\n")
        if cmd[1] == "model_analyzer":
            return Proc(
                "\n".join(
                    [
                        "Registered frames: 12",
                        "Registered images: 12",
                        "Points: 321",
                        "Observations: 1500",
                    ]
                )
            )
        raise AssertionError(f"Unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.shutil.which", fake_which)
    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.run_cmd", fake_run_cmd)
    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.subprocess.run", fake_subprocess_run)

    try:
        stage.run(ctx, force=True)
    except RuntimeError as exc:
        assert "below required threshold" in str(exc)
    else:
        raise AssertionError("Expected Stage 4 to fail when pose recovery ratio is below threshold")


def test_simple_pinhole_params_for_90deg_face() -> None:
    assert _simple_pinhole_params(32) == "16.000000,15.500000,15.500000"


def test_colmap_gpu_option_prefers_supported_modern_flag(monkeypatch) -> None:
    class Proc:
        stdout = "--FeatureExtraction.use_gpu arg (=1)\n"
        stderr = ""

    def fake_run(cmd, check, capture_output, text):
        assert cmd[1] == "feature_extractor"
        return Proc()

    _colmap_gpu_option.cache_clear()
    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm.subprocess.run", fake_run)

    flag = _colmap_gpu_option(
        "colmap",
        "feature_extractor",
        "--FeatureExtraction.use_gpu",
        "--SiftExtraction.use_gpu",
    )

    assert flag == "--FeatureExtraction.use_gpu"


def test_extract_frame_face_supports_rig_and_legacy_names() -> None:
    assert _extract_frame_face("pano_front/GS000001-frame-000001.jpg") == ("GS000001-frame-000001", "front")
    assert _extract_frame_face("GS000001-frame-000001__right.jpg") == ("GS000001-frame-000001", "right")
    assert _extract_frame_face("garbage.jpg") is None


def test_rig_config_payload_uses_front_reference() -> None:
    payload = _rig_config_payload(32)
    cameras = payload[0]["cameras"]
    assert len(cameras) == len(FACE_ORDER)
    assert cameras[0]["image_prefix"] == "pano_front/"
    assert cameras[0]["ref_sensor"] is True
    assert cameras[1]["image_prefix"] == "pano_right/"
    assert cameras[1]["cam_from_rig_translation"] == [0.0, 0.0, 0.0]


def test_best_sparse_model_dir_prefers_registered_images(tmp_path: Path, monkeypatch) -> None:
    sparse_root = tmp_path / "sparse"
    model_a = sparse_root / "0"
    model_b = sparse_root / "1"
    model_a.mkdir(parents=True)
    model_b.mkdir(parents=True)
    (model_a / "images.bin").write_bytes(b"a")
    (model_b / "images.bin").write_bytes(b"bb")

    metrics = {
        model_a: {"registered_images": 12, "points": 100, "observations": 500},
        model_b: {"registered_images": 24, "points": 50, "observations": 200},
    }

    def fake_analyze(colmap_bin: str, model_dir: Path) -> dict[str, int]:
        return metrics[model_dir]

    monkeypatch.setattr("urbangs_depth.stages.stage4_sfm._analyze_sparse_model", fake_analyze)

    best_dir, best_metrics = _best_sparse_model_dir("colmap", sparse_root)

    assert best_dir == model_b
    assert best_metrics["registered_images"] == 24
