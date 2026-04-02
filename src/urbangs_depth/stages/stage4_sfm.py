from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from urbangs_depth.colmap_io import ColmapImage, read_images_txt, read_points3d_txt
from urbangs_depth.config import PipelineConfig
from urbangs_depth.linalg import left_multiply, matmul33
from urbangs_depth.rotations import average_rotations, qvec_to_rotmat, rotmat_to_qvec
from urbangs_depth.spherical import FACE_ORDER, cubemap_face_rays, equirect_to_cubemap, face_rotation_pano_to_face
from urbangs_depth.stages.base import Stage, StageContext
from urbangs_depth.utils import run_cmd

FACE_FOLDER_PREFIX = "pano_"
REF_FACE = "front"


def _simple_pinhole_params(face_size: int) -> str:
    f = face_size / 2.0
    cx = (face_size - 1) / 2.0
    cy = (face_size - 1) / 2.0
    return f"{f:.6f},{cx:.6f},{cy:.6f}"


@lru_cache(maxsize=16)
def _colmap_gpu_option(colmap_bin: str, subcommand: str, modern_flag: str, legacy_flag: str) -> str:
    try:
        proc = subprocess.run(
            [colmap_bin, subcommand, "-h"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return legacy_flag

    help_text = f"{proc.stdout}\n{proc.stderr}"
    if modern_flag in help_text:
        return modern_flag
    if legacy_flag in help_text:
        return legacy_flag
    return modern_flag


def _remove_sqlite_sidecars(path: Path) -> None:
    for suffix in ("", "-shm", "-wal", "-journal"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()


def _working_database_path(config: PipelineConfig, sequence_id: str) -> Path:
    work_dir = config.colmap_workspace_root_dir / sequence_id / "04_sfm"
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir / "database.db"


def _face_folder_name(face: str) -> str:
    return f"{FACE_FOLDER_PREFIX}{face}"


def _relative_face_image_path(frame_id: str, face: str) -> str:
    return f"{_face_folder_name(face)}/{frame_id}.jpg"


def _relative_face_mask_path(frame_id: str, face: str) -> str:
    return f"{_relative_face_image_path(frame_id, face)}.png"


def _extract_frame_face(image_name: str) -> tuple[str, str] | None:
    image_path = Path(image_name)
    stem = image_path.stem
    if "__" in stem:
        frame_id, face = stem.rsplit("__", 1)
        if face in FACE_ORDER:
            return frame_id, face

    folder_name = image_path.parent.name
    if folder_name.startswith(FACE_FOLDER_PREFIX):
        face = folder_name[len(FACE_FOLDER_PREFIX) :]
        if face in FACE_ORDER:
            return stem, face
    return None


@lru_cache(maxsize=8)
def _face_forward_vectors() -> np.ndarray:
    return np.stack([cubemap_face_rays(face, 1).reshape(3) for face in FACE_ORDER], axis=0)


@lru_cache(maxsize=32)
def _face_mask(face: str, face_size: int) -> np.ndarray:
    rays = cubemap_face_rays(face, face_size).reshape(-1, 3)
    closest = np.argmax(rays @ _face_forward_vectors().T, axis=1)
    face_idx = FACE_ORDER.index(face)
    return ((closest == face_idx).astype(np.uint8) * 255).reshape(face_size, face_size)


def _rig_config_payload(face_size: int, ref_face: str = REF_FACE) -> list[dict[str, object]]:
    ref_rot = face_rotation_pano_to_face(ref_face)
    cam_params = [face_size / 2.0, (face_size - 1) / 2.0, (face_size - 1) / 2.0]
    cameras: list[dict[str, object]] = []
    for face in FACE_ORDER:
        camera: dict[str, object] = {
            "image_prefix": f"{_face_folder_name(face)}/",
            "camera_model_name": "SIMPLE_PINHOLE",
            "camera_params": cam_params,
        }
        if face == ref_face:
            camera["ref_sensor"] = True
        else:
            cam_from_rig_rot = matmul33(face_rotation_pano_to_face(face), ref_rot.T)
            camera["cam_from_rig_rotation"] = rotmat_to_qvec(cam_from_rig_rot).tolist()
            camera["cam_from_rig_translation"] = [0.0, 0.0, 0.0]
        cameras.append(camera)
    return [{"cameras": cameras}]


def _analyze_sparse_model(colmap_bin: str, model_dir: Path) -> dict[str, float | int]:
    proc = subprocess.run(
        [colmap_bin, "model_analyzer", "--path", str(model_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    text = f"{proc.stdout}\n{proc.stderr}"
    metrics = {
        "registered_images": 0,
        "registered_frames": 0,
        "points": 0,
        "observations": 0,
    }
    patterns = {
        "registered_images": r"Registered images:\s+(\d+)",
        "registered_frames": r"Registered frames:\s+(\d+)",
        "points": r"Points:\s+(\d+)",
        "observations": r"Observations:\s+(\d+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            metrics[key] = int(match.group(1))
    return metrics


def _best_sparse_model_dir(colmap_bin: str, sparse_root: Path) -> tuple[Path, dict[str, int | float]]:
    model_dirs = sorted(d for d in sparse_root.iterdir() if d.is_dir())
    if not model_dirs:
        raise RuntimeError("COLMAP mapper produced no sparse model directories")
    ranked: list[tuple[tuple[int, int, int, int], Path, dict[str, int | float]]] = []
    for model_dir in model_dirs:
        metrics = _analyze_sparse_model(colmap_bin, model_dir)
        file_size = int((model_dir / "images.bin").stat().st_size) if (model_dir / "images.bin").exists() else 0
        rank = (
            int(metrics["registered_images"]),
            int(metrics["points"]),
            int(metrics["observations"]),
            file_size,
        )
        ranked.append((rank, model_dir, metrics))
    _, best_dir, best_metrics = max(ranked, key=lambda item: item[0])
    return best_dir, best_metrics


def _aggregate_panorama_poses(
    colmap_images: list[ColmapImage],
    frame_order: dict[str, int],
) -> pd.DataFrame:
    by_frame: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: {"R": [], "C": []})

    for img in colmap_images:
        parsed = _extract_frame_face(img.name)
        if parsed is None:
            continue
        frame_id, face = parsed
        if frame_id not in frame_order:
            continue

        r_wf = qvec_to_rotmat(img.qvec)
        t_wf = img.tvec
        r_fp = face_rotation_pano_to_face(face)

        r_wp = matmul33(r_fp.T, r_wf)
        t_wp = left_multiply(r_fp.T, t_wf)
        c_w = -left_multiply(r_wp.T, t_wp)

        by_frame[frame_id]["R"].append(r_wp)
        by_frame[frame_id]["C"].append(c_w)

    rows: list[dict[str, object]] = []
    for frame_id, payload in by_frame.items():
        rots = payload["R"]
        centers = payload["C"]
        if not rots:
            continue
        r_avg = average_rotations(rots)
        c_avg = np.mean(np.stack(centers, axis=0), axis=0)
        t_avg = -left_multiply(r_avg, c_avg)
        q_avg = rotmat_to_qvec(r_avg)
        rows.append(
            {
                "frame_id": frame_id,
                "qw": float(q_avg[0]),
                "qx": float(q_avg[1]),
                "qy": float(q_avg[2]),
                "qz": float(q_avg[3]),
                "tx": float(t_avg[0]),
                "ty": float(t_avg[1]),
                "tz": float(t_avg[2]),
                "cx": float(c_avg[0]),
                "cy": float(c_avg[1]),
                "cz": float(c_avg[2]),
                "num_faces": int(len(rots)),
            }
        )

    poses_df = pd.DataFrame.from_records(rows)
    if poses_df.empty:
        return poses_df

    poses_df["_order"] = poses_df["frame_id"].map(frame_order)
    return poses_df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)


class SfMStage(Stage):
    stage_id = 4
    name = "sfm"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        if shutil.which(ctx.config.colmap_bin) is None:
            raise RuntimeError(
                f"COLMAP binary '{ctx.config.colmap_bin}' is not available in PATH. "
                "Install COLMAP or set --colmap-bin."
            )

        manifest_path = ctx.stage_output_dir(2) / "manifest_enu.csv"
        if not manifest_path.exists():
            raise FileNotFoundError("ENU manifest missing; run stage 2 first")
        manifest = pd.read_csv(manifest_path)

        out = self.output_dir(ctx)
        cube_root = out / "cubemap"
        cube_img_dir = cube_root / "images"
        mask_dir = cube_root / "masks"
        for stale_dir in (cube_root, out / "sparse", out / "sparse_txt"):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        for stale_file in (
            out / "database.db",
            out / "poses_sfm.csv",
            out / "sfm_meta.json",
            out / "sparse_points_xyz.npy",
            out / "sparse_points_rgb.npy",
            out / "rig_config.json",
        ):
            if stale_file.exists():
                stale_file.unlink()
        cube_img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        map_records: list[dict[str, object]] = []
        for row in manifest.itertuples(index=False):
            img_path = ctx.sequence_dir / str(row.image_path)
            with Image.open(img_path) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            faces = equirect_to_cubemap(rgb, face_size=ctx.config.cube_face_size)
            for face in FACE_ORDER:
                rel_image_path = _relative_face_image_path(str(row.frame_id), face)
                face_path = cube_img_dir / rel_image_path
                face_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(faces[face]).save(face_path, quality=95)

                rel_mask_path = _relative_face_mask_path(str(row.frame_id), face)
                mask_path = mask_dir / rel_mask_path
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(_face_mask(face, ctx.config.cube_face_size), mode="L").save(mask_path)
                map_records.append(
                    {
                        "frame_id": str(row.frame_id),
                        "face": face,
                        "cubemap_image": rel_image_path,
                        "cubemap_mask": rel_mask_path,
                    }
                )

        mapping_df = pd.DataFrame.from_records(map_records)
        mapping_path = cube_root / "face_mapping.csv"
        mapping_df.to_csv(mapping_path, index=False)

        database_path = out / "database.db"
        working_database_path = _working_database_path(ctx.config, ctx.config.sequence_id)
        sparse_root = out / "sparse"
        sparse_root.mkdir(parents=True, exist_ok=True)
        sparse_txt = out / "sparse_txt"
        rig_config_path = out / "rig_config.json"
        rig_config_path.write_text(
            json.dumps(_rig_config_payload(ctx.config.cube_face_size), indent=2),
            encoding="utf-8",
        )

        _remove_sqlite_sidecars(database_path)
        _remove_sqlite_sidecars(working_database_path)
        cam_params = _simple_pinhole_params(ctx.config.cube_face_size)
        mapper_command = "pose_prior_mapper" if ctx.config.experimental_use_pose_prior_mapper else "mapper"
        feature_gpu_flag = _colmap_gpu_option(
            ctx.config.colmap_bin,
            "feature_extractor",
            "--FeatureExtraction.use_gpu",
            "--SiftExtraction.use_gpu",
        )
        matching_gpu_flag = _colmap_gpu_option(
            ctx.config.colmap_bin,
            "sequential_matcher",
            "--FeatureMatching.use_gpu",
            "--SiftMatching.use_gpu",
        )

        run_cmd(
            [
                ctx.config.colmap_bin,
                "feature_extractor",
                "--database_path",
                str(working_database_path),
                "--image_path",
                str(cube_img_dir),
                "--ImageReader.mask_path",
                str(mask_dir),
                "--ImageReader.camera_model",
                "SIMPLE_PINHOLE",
                "--ImageReader.camera_params",
                cam_params,
                "--ImageReader.single_camera_per_folder",
                "1",
                feature_gpu_flag,
                "0",
            ]
        )
        run_cmd(
            [
                ctx.config.colmap_bin,
                "rig_configurator",
                "--database_path",
                str(working_database_path),
                "--rig_config_path",
                str(rig_config_path),
            ]
        )
        run_cmd(
            [
                ctx.config.colmap_bin,
                "sequential_matcher",
                "--database_path",
                str(working_database_path),
                "--SequentialMatching.overlap",
                str(ctx.config.sequential_overlap),
                "--SequentialMatching.loop_detection",
                "1",
                "--FeatureMatching.rig_verification",
                "1",
                "--FeatureMatching.skip_image_pairs_in_same_frame",
                "1",
                matching_gpu_flag,
                "0",
            ]
        )
        run_cmd(
            [
                ctx.config.colmap_bin,
                mapper_command,
                "--database_path",
                str(working_database_path),
                "--image_path",
                str(cube_img_dir),
                "--output_path",
                str(sparse_root),
                "--Mapper.ba_refine_sensor_from_rig",
                "0",
                "--Mapper.ba_refine_focal_length",
                "0",
                "--Mapper.ba_refine_principal_point",
                "0",
                "--Mapper.ba_refine_extra_params",
                "0",
                *(
                    ["--overwrite_priors_covariance", "1"]
                    if ctx.config.experimental_use_pose_prior_mapper
                    else []
                ),
            ]
        )

        if working_database_path.exists():
            database_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(working_database_path, database_path)

        model_dir, model_metrics = _best_sparse_model_dir(ctx.config.colmap_bin, sparse_root)
        sparse_txt.mkdir(parents=True, exist_ok=True)
        run_cmd(
            [
                ctx.config.colmap_bin,
                "model_converter",
                "--input_path",
                str(model_dir),
                "--output_path",
                str(sparse_txt),
                "--output_type",
                "TXT",
            ]
        )

        images_txt = sparse_txt / "images.txt"
        points_txt = sparse_txt / "points3D.txt"
        colmap_images = read_images_txt(images_txt)

        frame_order = {str(fid): int(idx) for idx, fid in enumerate(manifest["frame_id"].tolist())}
        poses_df = _aggregate_panorama_poses(colmap_images=colmap_images, frame_order=frame_order)
        if poses_df.empty:
            raise RuntimeError("No panorama poses could be aggregated from COLMAP outputs")

        poses_path = out / "poses_sfm.csv"
        poses_df.to_csv(poses_path, index=False)

        recovered_frame_ids = poses_df["frame_id"].tolist()
        recovered_frame_set = set(recovered_frame_ids)
        missing_frame_ids = [frame_id for frame_id in manifest["frame_id"].tolist() if frame_id not in recovered_frame_set]
        recovery_ratio = float(len(recovered_frame_ids) / len(manifest)) if len(manifest) else 0.0
        if recovery_ratio < ctx.config.sfm_min_pose_recovery_ratio:
            raise RuntimeError(
                f"Recovered poses for {len(recovered_frame_ids)}/{len(manifest)} frames "
                f"({recovery_ratio:.3f}), below required threshold {ctx.config.sfm_min_pose_recovery_ratio:.3f}"
            )

        pts = read_points3d_txt(points_txt) if points_txt.exists() else []
        if pts:
            xyz = np.stack([p.xyz for p in pts], axis=0)
            rgb = np.stack([p.rgb for p in pts], axis=0)
            np.save(out / "sparse_points_xyz.npy", xyz.astype(np.float32))
            np.save(out / "sparse_points_rgb.npy", rgb.astype(np.uint8))
            sparse_count = int(xyz.shape[0])
        else:
            sparse_count = 0

        sfm_meta = {
            "sparse_model_dir": str(model_dir),
            "sparse_txt_dir": str(sparse_txt),
            "cubemap_image_dir": str(cube_img_dir),
            "cubemap_mask_dir": str(mask_dir),
            "rig_config_json": str(rig_config_path),
            "database_path": str(database_path),
            "working_database_path": str(working_database_path),
            "matching_strategy": "sequential",
            "virtual_view_layout": "rigged_cubemap",
            "mapper_command": "pose_prior_mapper" if ctx.config.experimental_use_pose_prior_mapper else "mapper",
            "experimental_use_pose_prior_mapper": bool(ctx.config.experimental_use_pose_prior_mapper),
            "virtual_camera_model": "SIMPLE_PINHOLE",
            "virtual_view_type": "cubemap",
            "valid_frame_count": int(len(manifest)),
            "num_panorama_poses": int(len(poses_df)),
            "pose_recovery_ratio": recovery_ratio,
            "min_pose_recovery_ratio": float(ctx.config.sfm_min_pose_recovery_ratio),
            "missing_frame_ids": missing_frame_ids,
            "num_sparse_points": sparse_count,
            "selected_model_metrics": model_metrics,
        }
        (out / "sfm_meta.json").write_text(json.dumps(sfm_meta, indent=2), encoding="utf-8")

        return {
            "poses_sfm_csv": str(poses_path),
            "face_mapping_csv": str(mapping_path),
            "sfm_meta_json": str(out / "sfm_meta.json"),
            "pose_recovery_ratio": recovery_ratio,
            "num_panorama_poses": int(len(poses_df)),
            "num_sparse_points": sparse_count,
        }
