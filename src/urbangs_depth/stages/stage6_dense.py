from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from urbangs_depth.colmap_io import read_images_txt, read_images_with_points_txt, read_points3d_txt
from urbangs_depth.config import PipelineConfig
from urbangs_depth.linalg import rotate_points
from urbangs_depth.pointcloud import read_ply, read_ply_vertices, write_ply, write_ply_mesh
from urbangs_depth.rotations import qvec_to_rotmat
from urbangs_depth.stages.base import Stage, StageContext
from urbangs_depth.utils import read_json, run_cmd

DENSE_FACE_PREFIX = "pano_"


def _normalize_confidence(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape[0], dtype=np.float32)
    lo = float(np.percentile(arr[finite], 5.0))
    hi = float(np.percentile(arr[finite], 95.0))
    if hi <= lo:
        out = np.zeros(arr.shape[0], dtype=np.float32)
        out[finite] = 1.0
        return out
    out = np.zeros(arr.shape[0], dtype=np.float32)
    out[finite] = np.clip((arr[finite] - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return out


def _working_dense_workspace(config: PipelineConfig, sequence_id: str) -> Path:
    work_dir = config.colmap_workspace_root_dir / sequence_id / '06_dense'
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir / 'workspace'


def _copy_file_without_metadata(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _candidate_support_paths(out_dir: Path, dense_dir: Path, fused_path: Path) -> list[Path]:
    return [
        out_dir / "fused_support.npy",
        out_dir / "fused_visibility.npy",
        dense_dir / "fused_support.npy",
        dense_dir / "fused_visibility.npy",
        fused_path.with_suffix(".support.npy"),
        fused_path.with_suffix(".visibility.npy"),
    ]


def _derive_point_confidence(vertices: np.ndarray) -> np.ndarray:
    if vertices.shape[0] <= 1:
        return np.ones(vertices.shape[0], dtype=np.float32)
    k = min(8, vertices.shape[0])
    tree = cKDTree(vertices)
    dist, _ = tree.query(vertices, k=k)
    if dist.ndim == 1:
        mean_nn = dist.astype(np.float64)
    else:
        mean_nn = dist[:, 1:].mean(axis=1)
    finite = np.isfinite(mean_nn)
    if not np.any(finite):
        return np.zeros(vertices.shape[0], dtype=np.float32)
    lo = float(np.percentile(mean_nn[finite], 5.0))
    hi = float(np.percentile(mean_nn[finite], 95.0))
    if hi <= lo:
        return np.ones(vertices.shape[0], dtype=np.float32)
    conf = 1.0 - np.clip((mean_nn - lo) / (hi - lo), 0.0, 1.0)
    return conf.astype(np.float32)


def _trajectory_coverage_ratio(
    points_xyz: np.ndarray,
    centers_xyz: np.ndarray,
    min_points: int,
    radius_m: float,
) -> float:
    if points_xyz.shape[0] == 0 or centers_xyz.shape[0] == 0:
        return 0.0
    tree = cKDTree(points_xyz)
    counts = tree.query_ball_point(centers_xyz, r=radius_m, return_length=True)
    return float(np.mean(np.asarray(counts, dtype=np.int64) >= int(min_points)))


def _load_direct_support(
    out_dir: Path,
    dense_dir: Path,
    fused_path: Path,
    cloud_support: np.ndarray | None,
    cloud_confidence: np.ndarray | None,
    num_points: int,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    if cloud_support is not None and cloud_support.shape[0] == num_points:
        support = np.asarray(cloud_support, dtype=np.float32)
        return _normalize_confidence(support), support, "native_support"
    if cloud_confidence is not None and cloud_confidence.shape[0] == num_points:
        return _normalize_confidence(cloud_confidence), None, "native_confidence"
    for path in _candidate_support_paths(out_dir, dense_dir, fused_path):
        if not path.exists():
            continue
        arr = np.load(path).reshape(-1)
        if arr.shape[0] != num_points:
            continue
        return _normalize_confidence(arr), np.asarray(arr, dtype=np.float32), "native_support"
    return np.empty((0,), dtype=np.float32), None, "density_proxy"


def _metric_bbox(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if points_xyz.shape[0] == 0:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero, zero
    bbox_min = points_xyz.min(axis=0)
    bbox_max = points_xyz.max(axis=0)
    return bbox_min, bbox_max, bbox_max - bbox_min


def _map_mesh_vertex_confidence(mesh_vertices: np.ndarray, points_xyz: np.ndarray, point_confidence: np.ndarray) -> np.ndarray:
    if mesh_vertices.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    if points_xyz.shape[0] == 0 or point_confidence.shape[0] != points_xyz.shape[0]:
        return np.zeros(mesh_vertices.shape[0], dtype=np.float32)
    tree = cKDTree(points_xyz)
    _, idx = tree.query(mesh_vertices, k=1)
    return point_confidence[np.asarray(idx, dtype=np.int64)].astype(np.float32)


def _mesh_backend_record(
    name: str,
    mesh_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray | None,
    coverage_ratio: float,
    min_points: int,
    min_faces: int,
    min_coverage_ratio: float,
) -> dict[str, object]:
    num_vertices = int(vertices.shape[0])
    num_faces = int(0 if faces is None else faces.shape[0])
    usable = bool(
        num_vertices >= min_points
        and num_faces >= min_faces
        and coverage_ratio >= min_coverage_ratio
    )
    return {
        "name": name,
        "mesh_path": str(mesh_path),
        "num_vertices": num_vertices,
        "num_faces": num_faces,
        "trajectory_coverage_ratio": float(coverage_ratio),
        "usable": usable,
    }


def _crop_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertex_keep = np.all((vertices >= bbox_min[None, :]) & (vertices <= bbox_max[None, :]), axis=1)
    face_keep = np.all(vertex_keep[faces], axis=1)
    if not np.any(face_keep):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), np.zeros((0,), dtype=bool)
    used = np.unique(faces[face_keep].reshape(-1))
    remap = np.full(vertices.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    cropped_vertices = vertices[used]
    cropped_faces = remap[faces[face_keep]]
    return cropped_vertices, cropped_faces, face_keep


def _parse_dense_image_name(image_name: str) -> tuple[str, str] | None:
    image_path = Path(image_name)
    folder_name = image_path.parent.name
    if folder_name.startswith(DENSE_FACE_PREFIX):
        return image_path.stem, folder_name[len(DENSE_FACE_PREFIX) :]
    stem = image_path.stem
    if "__" in stem:
        frame_id, face = stem.rsplit("__", 1)
        return frame_id, face
    return None


def _relative_dense_images(image_root: Path, allowed_faces: tuple[str, ...]) -> list[str]:
    selected: list[str] = []
    allowed = set(allowed_faces)
    for path in sorted(image_root.rglob("*")):
        if not path.is_file():
            continue
        parsed = _parse_dense_image_name(path.relative_to(image_root).as_posix())
        if parsed is None:
            continue
        _, face = parsed
        if face in allowed:
            selected.append(path.relative_to(image_root).as_posix())
    return selected


def _ensure_sparse_txt_dir(
    *,
    sfm_meta: dict[str, object],
    sparse_model_dir: Path,
    out_dir: Path,
    colmap_bin: str,
) -> Path:
    sparse_txt_dir_val = sfm_meta.get("sparse_txt_dir")
    if sparse_txt_dir_val:
        sparse_txt_dir = Path(str(sparse_txt_dir_val))
        if (sparse_txt_dir / "images.txt").exists() and (sparse_txt_dir / "points3D.txt").exists():
            return sparse_txt_dir

    sparse_txt_dir = out_dir / "_dense_sparse_txt"
    if sparse_txt_dir.exists():
        shutil.rmtree(sparse_txt_dir)
    sparse_txt_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            colmap_bin,
            "model_converter",
            "--input_path",
            str(sparse_model_dir),
            "--output_path",
            str(sparse_txt_dir),
            "--output_type",
            "TXT",
        ]
    )
    return sparse_txt_dir


def _registered_sparse_image_names(
    *,
    sfm_meta: dict[str, object],
    sparse_model_dir: Path,
    out_dir: Path,
    colmap_bin: str,
) -> list[str]:
    sparse_txt_dir = _ensure_sparse_txt_dir(
        sfm_meta=sfm_meta,
        sparse_model_dir=sparse_model_dir,
        out_dir=out_dir,
        colmap_bin=colmap_bin,
    )
    return [img.name for img in read_images_txt(sparse_txt_dir / "images.txt")]


def _filter_registered_dense_images(
    image_names: list[str],
    registered_image_names: list[str],
) -> list[str]:
    registered = set(registered_image_names)
    return [image_name for image_name in image_names if image_name in registered]


def _dense_image_sparse_depth_stats(
    *,
    image_names: list[str],
    sparse_txt_dir: Path,
    min_sparse_points: int,
    depth_quantile_low: float,
    depth_quantile_high: float,
) -> dict[str, dict[str, float | int | bool]]:
    image_name_set = set(image_names)
    sparse_images = read_images_with_points_txt(sparse_txt_dir / "images.txt")
    points_xyz_by_id = {pt.point_id: pt.xyz for pt in read_points3d_txt(sparse_txt_dir / "points3D.txt")}

    stats: dict[str, dict[str, float | int | bool]] = {}
    for sparse_image in sparse_images:
        if sparse_image.name not in image_name_set:
            continue

        point_ids = np.unique(sparse_image.point3d_ids[sparse_image.point3d_ids > 0])
        if point_ids.size == 0:
            stats[sparse_image.name] = {
                "sparse_point_count": 0,
                "positive_depth_count": 0,
                "depth_min": 0.0,
                "depth_max": 0.0,
                "valid_depth_range": False,
            }
            continue

        xyz_rows = [points_xyz_by_id[int(pid)] for pid in point_ids if int(pid) in points_xyz_by_id]
        if not xyz_rows:
            stats[sparse_image.name] = {
                "sparse_point_count": 0,
                "positive_depth_count": 0,
                "depth_min": 0.0,
                "depth_max": 0.0,
                "valid_depth_range": False,
            }
            continue
        xyz = np.stack(xyz_rows, axis=0)

        rot = qvec_to_rotmat(sparse_image.qvec)
        cam_xyz = xyz @ rot.T + sparse_image.tvec[None, :]
        depths = cam_xyz[:, 2]
        positive_depths = depths[np.isfinite(depths) & (depths > 0.0)]
        positive_depth_count = int(positive_depths.shape[0])
        valid = positive_depth_count >= min_sparse_points

        depth_min = 0.0
        depth_max = 0.0
        if valid:
            depth_min = float(np.quantile(positive_depths, depth_quantile_low))
            depth_max = float(np.quantile(positive_depths, depth_quantile_high))
            valid = np.isfinite(depth_min) and np.isfinite(depth_max) and depth_min > 0.0 and depth_max > depth_min

        stats[sparse_image.name] = {
            "sparse_point_count": int(xyz.shape[0]),
            "positive_depth_count": positive_depth_count,
            "depth_min": float(depth_min),
            "depth_max": float(depth_max),
            "valid_depth_range": bool(valid),
        }

    for image_name in image_names:
        stats.setdefault(
            image_name,
            {
                "sparse_point_count": 0,
                "positive_depth_count": 0,
                "depth_min": 0.0,
                "depth_max": 0.0,
                "valid_depth_range": False,
            },
        )

    return stats


def _filter_depth_supported_dense_images(
    image_names: list[str],
    depth_stats: dict[str, dict[str, float | int | bool]],
) -> list[str]:
    return [image_name for image_name in image_names if bool(depth_stats.get(image_name, {}).get("valid_depth_range", False))]


def _global_depth_bounds(
    depth_stats: dict[str, dict[str, float | int | bool]],
    depth_min_floor_m: float,
) -> tuple[float, float] | None:
    depth_mins = [float(stats["depth_min"]) for stats in depth_stats.values() if bool(stats["valid_depth_range"])]
    depth_maxs = [float(stats["depth_max"]) for stats in depth_stats.values() if bool(stats["valid_depth_range"])]
    if not depth_mins or not depth_maxs:
        return None
    depth_min = max(min(depth_mins), float(depth_min_floor_m))
    depth_max = max(depth_maxs)
    if not np.isfinite(depth_min) or not np.isfinite(depth_max) or depth_min <= 0.0 or depth_max <= depth_min:
        return None
    return float(depth_min), float(depth_max)


def _write_dense_image_list(path: Path, image_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(image_names) + "\n", encoding="utf-8")


def _build_temporal_source_lists(image_names: list[str], temporal_window: int) -> dict[str, list[str]]:
    if temporal_window < 1:
        raise ValueError("temporal_window must be >= 1")
    per_face: dict[str, list[tuple[int, str]]] = {}
    fallback_order: dict[str, int] = {}
    for order_idx, image_name in enumerate(image_names):
        parsed = _parse_dense_image_name(image_name)
        if parsed is None:
            continue
        frame_id, face = parsed
        digits = "".join(ch for ch in frame_id if ch.isdigit())
        frame_order = int(digits) if digits else order_idx
        per_face.setdefault(face, []).append((frame_order, image_name))
        fallback_order[image_name] = order_idx

    source_map: dict[str, list[str]] = {}
    for face_entries in per_face.values():
        face_entries.sort(key=lambda item: (item[0], fallback_order[item[1]]))
        names = [name for _, name in face_entries]
        for idx, ref_name in enumerate(names):
            src_names: list[str] = []
            for offset in range(1, temporal_window + 1):
                if idx - offset >= 0:
                    src_names.append(names[idx - offset])
                if idx + offset < len(names):
                    src_names.append(names[idx + offset])
            if src_names:
                source_map[ref_name] = src_names
    return source_map


def _write_patch_match_config(path: Path, source_map: dict[str, list[str]]) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    refs = sorted(source_map)
    for ref_name in refs:
        src_names = source_map[ref_name]
        if not src_names:
            continue
        lines.append(ref_name)
        lines.append(", ".join(src_names))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return refs


def _write_fusion_config(path: Path, ref_image_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ref_image_names) + ("\n" if ref_image_names else ""), encoding="utf-8")


class DenseStage(Stage):
    stage_id = 6
    name = "dense"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        if shutil.which(ctx.config.colmap_bin) is None:
            raise RuntimeError(
                f"COLMAP binary '{ctx.config.colmap_bin}' is not available in PATH. "
                "Install COLMAP or set --colmap-bin."
            )

        sfm_meta_path = ctx.stage_output_dir(4) / "sfm_meta.json"
        sim3_path = ctx.stage_output_dir(5) / "sim3.json"
        poses_metric_path = ctx.stage_output_dir(5) / "poses_metric.csv"
        if not sfm_meta_path.exists() or not sim3_path.exists() or not poses_metric_path.exists():
            raise FileNotFoundError("Required inputs missing; run stages 4 and 5 first")

        sfm_meta = read_json(sfm_meta_path)
        sim3 = read_json(sim3_path)
        poses_metric = pd.read_csv(poses_metric_path)

        sparse_model_dir = Path(sfm_meta["sparse_model_dir"])
        image_dir = Path(sfm_meta["cubemap_image_dir"])
        if (image_dir / "images").exists():
            image_dir = image_dir / "images"

        out = self.output_dir(ctx)
        dense_dir = out / "workspace"
        work_dense_dir = _working_dense_workspace(ctx.config, ctx.config.sequence_id)
        fused = dense_dir / "fused.ply"
        meshed = dense_dir / "meshed-poisson.ply"
        work_fused = work_dense_dir / "fused.ply"
        work_meshed = work_dense_dir / "meshed-poisson.ply"
        image_list_path = out / "dense_image_list.txt"
        patch_match_cfg_path = dense_dir / "stereo" / "patch-match.cfg"
        fusion_cfg_path = dense_dir / "stereo" / "fusion.cfg"
        work_patch_match_cfg_path = work_dense_dir / "stereo" / "patch-match.cfg"
        work_fusion_cfg_path = work_dense_dir / "stereo" / "fusion.cfg"
        sparse_depth_stats_path = out / "dense_sparse_depth_stats.json"

        dense_dir.mkdir(parents=True, exist_ok=True)

        sparse_txt_dir = _ensure_sparse_txt_dir(
            sfm_meta=sfm_meta,
            sparse_model_dir=sparse_model_dir,
            out_dir=out,
            colmap_bin=ctx.config.colmap_bin,
        )
        sparse_depth_stats: dict[str, dict[str, float | int | bool]] = {}
        patch_match_depth_bounds: tuple[float, float] | None = None

        if not fused.exists():
            if dense_dir.exists():
                shutil.rmtree(dense_dir)
            if work_dense_dir.exists():
                shutil.rmtree(work_dense_dir)
            dense_dir.mkdir(parents=True, exist_ok=True)
            work_dense_dir.mkdir(parents=True, exist_ok=True)
            selected_images = _relative_dense_images(image_dir, ctx.config.dense_mvs_faces)
            registered_images = [img.name for img in read_images_txt(sparse_txt_dir / "images.txt")]
            selected_images = _filter_registered_dense_images(selected_images, registered_images)
            sparse_depth_stats = _dense_image_sparse_depth_stats(
                image_names=selected_images,
                sparse_txt_dir=sparse_txt_dir,
                min_sparse_points=ctx.config.dense_patch_match_min_sparse_points,
                depth_quantile_low=ctx.config.dense_patch_match_depth_quantile_low,
                depth_quantile_high=ctx.config.dense_patch_match_depth_quantile_high,
            )
            selected_images = _filter_depth_supported_dense_images(selected_images, sparse_depth_stats)
            if not selected_images:
                raise RuntimeError(
                    "No dense MVS images have a usable sparse depth range after filtering "
                    f"faces {ctx.config.dense_mvs_faces}. Reduce dense_patch_match_min_sparse_points "
                    "or inspect the Stage 4 sparse reconstruction."
                )
            patch_match_depth_bounds = _global_depth_bounds(
                sparse_depth_stats,
                depth_min_floor_m=ctx.config.dense_patch_match_depth_min_floor_m,
            )
            if patch_match_depth_bounds is None:
                raise RuntimeError("Failed to derive positive sparse depth bounds for PatchMatch")
            sparse_depth_stats_path.write_text(json.dumps(sparse_depth_stats, indent=2), encoding="utf-8")
            _write_dense_image_list(image_list_path, selected_images)
            run_cmd(
                [
                    ctx.config.colmap_bin,
                    "image_undistorter",
                    "--image_path",
                    str(image_dir),
                    "--input_path",
                    str(sparse_model_dir),
                    "--output_path",
                    str(work_dense_dir),
                    "--image_list_path",
                    str(image_list_path),
                    "--output_type",
                    "COLMAP",
                    "--max_image_size",
                    str(ctx.config.cube_face_size),
                ]
            )
            source_map = _build_temporal_source_lists(selected_images, ctx.config.dense_patch_match_temporal_window)
            ref_images = _write_patch_match_config(work_patch_match_cfg_path, source_map)
            if not ref_images:
                raise RuntimeError(
                    "Dense patch-match configuration is empty; increase dense_patch_match_temporal_window "
                    "or include more dense_mvs_faces"
                )
            _write_fusion_config(work_fusion_cfg_path, ref_images)
            patch_match_cmd = [
                ctx.config.colmap_bin,
                "patch_match_stereo",
                "--workspace_path",
                str(work_dense_dir),
                "--workspace_format",
                "COLMAP",
                "--config_path",
                str(work_patch_match_cfg_path),
                "--PatchMatchStereo.geom_consistency",
                "true",
            ]
            if patch_match_depth_bounds is not None:
                patch_match_cmd.extend(
                    [
                        "--PatchMatchStereo.depth_min",
                        f"{patch_match_depth_bounds[0]:.6f}",
                        "--PatchMatchStereo.depth_max",
                        f"{patch_match_depth_bounds[1]:.6f}",
                    ]
                )
            run_cmd(patch_match_cmd)
            run_cmd(
                [
                    ctx.config.colmap_bin,
                    "stereo_fusion",
                    "--workspace_path",
                    str(work_dense_dir),
                    "--workspace_format",
                    "COLMAP",
                    "--input_type",
                    "geometric",
                    "--output_path",
                    str(work_fused),
                ]
            )
            run_cmd(
                [
                    ctx.config.colmap_bin,
                    "poisson_mesher",
                    "--input_path",
                    str(work_fused),
                    "--output_path",
                    str(work_meshed),
                ]
            )
            dense_dir.mkdir(parents=True, exist_ok=True)
            (dense_dir / "stereo").mkdir(parents=True, exist_ok=True)
            _copy_file_without_metadata(work_patch_match_cfg_path, patch_match_cfg_path)
            _copy_file_without_metadata(work_fusion_cfg_path, fusion_cfg_path)
            _copy_file_without_metadata(work_fused, fused)
            if work_meshed.exists():
                _copy_file_without_metadata(work_meshed, meshed)
        elif sparse_depth_stats_path.exists():
            sparse_depth_stats = json.loads(sparse_depth_stats_path.read_text(encoding="utf-8"))
            patch_match_depth_bounds = _global_depth_bounds(
                sparse_depth_stats,
                depth_min_floor_m=ctx.config.dense_patch_match_depth_min_floor_m,
            )

        cloud = read_ply_vertices(fused)
        scale = float(sim3["scale"])
        rot = np.asarray(sim3["rotation"], dtype=np.float64)
        trans = np.asarray(sim3["translation"], dtype=np.float64)

        metric_xyz = scale * rotate_points(cloud.vertices, rot) + trans[None, :]
        point_confidence, point_support, confidence_source = _load_direct_support(
            out_dir=out,
            dense_dir=dense_dir,
            fused_path=fused,
            cloud_support=cloud.vertex_support,
            cloud_confidence=cloud.vertex_confidence,
            num_points=metric_xyz.shape[0],
        )
        if point_confidence.size == 0:
            point_confidence = _derive_point_confidence(metric_xyz)

        fused_metric = out / "fused_metric.ply"
        write_ply(
            fused_metric,
            metric_xyz,
            colors=cloud.colors,
            vertex_confidence=point_confidence,
            vertex_support=point_support,
        )

        point_confidence_path = out / "fused_metric.point_confidence.npy"
        np.save(point_confidence_path, point_confidence.astype(np.float32))
        point_support_path = None
        if point_support is not None:
            point_support_path = out / "fused_metric.point_support.npy"
            np.save(point_support_path, np.asarray(point_support, dtype=np.float32))

        centers_xyz = poses_metric[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
        coverage_ratio = _trajectory_coverage_ratio(
            points_xyz=metric_xyz,
            centers_xyz=centers_xyz,
            min_points=ctx.config.dense_coverage_min_points,
            radius_m=ctx.config.dense_coverage_radius_m,
        )
        bbox_min, bbox_max, bbox_span = _metric_bbox(metric_xyz)

        mesh_backends: list[dict[str, object]] = []
        preferred_mesh: dict[str, object] | None = None
        mesh_metric_path = None
        face_confidence_path = None

        if meshed.exists():
            mesh_raw = read_ply(meshed)
            if mesh_raw.faces is not None and mesh_raw.faces.shape[0] > 0:
                mesh_metric_vertices = scale * rotate_points(mesh_raw.vertices, rot) + trans[None, :]
                mesh_vertex_conf = _map_mesh_vertex_confidence(mesh_metric_vertices, metric_xyz, point_confidence)
                mesh_face_conf = None
                if mesh_raw.faces is not None and mesh_raw.faces.shape[0] > 0:
                    mesh_face_conf = mesh_vertex_conf[mesh_raw.faces].mean(axis=1).astype(np.float32)

                mesh_metric_path = out / "mesh_metric.ply"
                write_ply_mesh(
                    mesh_metric_path,
                    mesh_metric_vertices,
                    mesh_raw.faces,
                    colors=mesh_raw.colors,
                    vertex_confidence=mesh_vertex_conf,
                    face_confidence=mesh_face_conf,
                )
                if mesh_face_conf is not None:
                    face_confidence_path = out / "mesh_metric.face_confidence.npy"
                    np.save(face_confidence_path, mesh_face_conf.astype(np.float32))

                global_backend = _mesh_backend_record(
                    name="global",
                    mesh_path=mesh_metric_path,
                    vertices=mesh_metric_vertices,
                    faces=mesh_raw.faces,
                    coverage_ratio=coverage_ratio,
                    min_points=ctx.config.dense_mesh_min_points,
                    min_faces=ctx.config.dense_mesh_min_faces,
                    min_coverage_ratio=ctx.config.dense_mesh_min_coverage_ratio,
                )
                mesh_backends.append(global_backend)
                if bool(global_backend["usable"]):
                    preferred_mesh = dict(global_backend)
                    preferred_mesh["face_confidence_path"] = str(face_confidence_path) if face_confidence_path else None
                else:
                    subseq_dir = out / "subsequence_meshes"
                    subseq_dir.mkdir(parents=True, exist_ok=True)
                    order = poses_metric.reset_index(drop=True)
                    best_backend = None
                    best_face_conf_path = None
                    for start_idx in range(0, len(order), ctx.config.dense_mesh_subsequence_stride):
                        window = order.iloc[start_idx : start_idx + ctx.config.dense_mesh_subsequence_window]
                        if window.empty:
                            continue
                        window_centers = window[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
                        pad = float(ctx.config.dense_coverage_radius_m)
                        crop_min = window_centers.min(axis=0) - pad
                        crop_max = window_centers.max(axis=0) + pad
                        cropped_vertices, cropped_faces, face_keep = _crop_mesh(
                            mesh_metric_vertices,
                            mesh_raw.faces,
                            crop_min,
                            crop_max,
                        )
                        if cropped_faces.shape[0] == 0:
                            continue
                        local_coverage = _trajectory_coverage_ratio(
                            points_xyz=cropped_vertices,
                            centers_xyz=window_centers,
                            min_points=ctx.config.dense_coverage_min_points,
                            radius_m=ctx.config.dense_coverage_radius_m,
                        )
                        subseq_name = f"subseq_{start_idx:04d}_{start_idx + len(window) - 1:04d}"
                        subseq_path = subseq_dir / f"{subseq_name}.ply"
                        subseq_face_conf = None
                        subseq_face_conf_out = None
                        if face_confidence_path is not None:
                            raw_face_conf = np.load(face_confidence_path)
                            subseq_face_conf = raw_face_conf[face_keep]
                            subseq_face_conf_out = subseq_dir / f"{subseq_name}.face_confidence.npy"
                            np.save(subseq_face_conf_out, subseq_face_conf.astype(np.float32))
                        write_ply_mesh(
                            subseq_path,
                            cropped_vertices,
                            cropped_faces,
                            face_confidence=subseq_face_conf,
                        )
                        backend = _mesh_backend_record(
                            name=subseq_name,
                            mesh_path=subseq_path,
                            vertices=cropped_vertices,
                            faces=cropped_faces,
                            coverage_ratio=local_coverage,
                            min_points=ctx.config.dense_mesh_min_points,
                            min_faces=ctx.config.dense_mesh_min_faces,
                            min_coverage_ratio=ctx.config.dense_mesh_min_coverage_ratio,
                        )
                        backend["face_confidence_path"] = (
                            str(subseq_face_conf_out) if subseq_face_conf_out is not None else None
                        )
                        mesh_backends.append(backend)
                        if bool(backend["usable"]) and (
                            best_backend is None or int(backend["num_faces"]) > int(best_backend["num_faces"])
                        ):
                            best_backend = backend
                            best_face_conf_path = subseq_face_conf_out
                    if best_backend is not None:
                        preferred_mesh = dict(best_backend)
                        preferred_mesh["face_confidence_path"] = (
                            str(best_face_conf_path) if best_face_conf_path is not None else None
                        )

        preferred_mesh_path = None if preferred_mesh is None else str(preferred_mesh["mesh_path"])
        preferred_mesh_face_count = 0 if preferred_mesh is None else int(preferred_mesh["num_faces"])

        geometry_stats = {
            "num_points": int(metric_xyz.shape[0]),
            "num_mesh_faces": int(preferred_mesh_face_count),
            "bbox_min_xyz": bbox_min.tolist(),
            "bbox_max_xyz": bbox_max.tolist(),
            "bbox_span_xyz": bbox_span.tolist(),
            "trajectory_coverage_ratio": float(coverage_ratio),
            "mesh_backend_available": bool(preferred_mesh is not None),
            "confidence_source": confidence_source,
        }
        geometry_stats_path = out / "geometry_stats.json"
        geometry_stats_path.write_text(json.dumps(geometry_stats, indent=2), encoding="utf-8")

        dense_meta = {
            "workspace": str(dense_dir),
            "workspace_local": str(work_dense_dir),
            "dense_sparse_depth_stats_json": str(sparse_depth_stats_path) if sparse_depth_stats_path.exists() else "",
            "fused_ply": str(fused),
            "fused_metric_ply": str(fused_metric),
            "fused_metric_point_confidence_npy": str(point_confidence_path),
            "fused_metric_point_support_npy": str(point_support_path) if point_support_path else "",
            "meshed_poisson_ply": str(meshed),
            "mesh_metric_ply": str(mesh_metric_path) if mesh_metric_path else "",
            "preferred_mesh_ply": preferred_mesh_path or "",
            "preferred_mesh_name": "" if preferred_mesh is None else str(preferred_mesh["name"]),
            "preferred_mesh_face_confidence_npy": ""
            if preferred_mesh is None
            else str(preferred_mesh.get("face_confidence_path") or ""),
            "mesh_backends": mesh_backends,
            "geometry_stats_json": str(geometry_stats_path),
            "num_fused_points": int(metric_xyz.shape[0]),
            "confidence_source": confidence_source,
            "patch_match_depth_min": 0.0 if patch_match_depth_bounds is None else float(patch_match_depth_bounds[0]),
            "patch_match_depth_max": 0.0 if patch_match_depth_bounds is None else float(patch_match_depth_bounds[1]),
            "num_dense_sparse_depth_valid_images": int(
                sum(1 for stats in sparse_depth_stats.values() if bool(stats.get("valid_depth_range")))
            ),
        }
        (out / "dense_meta.json").write_text(json.dumps(dense_meta, indent=2), encoding="utf-8")

        return dense_meta
