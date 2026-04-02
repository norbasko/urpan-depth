from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_OUTPUT_ROOT_DIRNAME = "urpan_depth_outputs"
DEFAULT_COLMAP_WORKSPACE_ROOT = Path("/tmp") / "urpan_depth_colmap_workspace"


@dataclass(slots=True)
class PipelineConfig:
    dataset_root: Path
    sequence_id: str
    output_root: Path | None = None
    output_root_dirname: str = DEFAULT_OUTPUT_ROOT_DIRNAME
    colmap_workspace_root: Path | None = None
    image_subdirs: tuple[str, ...] = ("fixed", "panorama")
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    gps_csv_name: str = "gps-fixed.csv"
    buildings_geojson_name: str = "buildings.geojson"
    colmap_bin: str = "colmap"
    cube_face_size: int = 1024
    cube_face_fov_deg: float = 90.0
    max_quicklook_frames: int = 8
    sequential_overlap: int = 10
    raycast_depth_min_m: float = 0.2
    raycast_depth_max_m: float = 250.0
    enu_origin_mode: str = "first"
    gps_smoothing_window: int = 1
    experimental_use_pose_prior_mapper: bool = False
    sfm_min_pose_recovery_ratio: float = 0.8
    sim3_drop_stationary_frames: bool = True
    sim3_stationary_speed_threshold_mps: float = 0.5
    sim3_min_baseline_m: float = 5.0
    sim3_ransac_inlier_threshold_m: float = 5.0
    sim3_ransac_trials: int = 256
    sim3_huber_delta_m: float = 5.0
    dense_coverage_min_points: int = 1000
    dense_coverage_radius_m: float = 20.0
    dense_mesh_min_points: int = 50000
    dense_mesh_min_faces: int = 25000
    dense_mesh_min_coverage_ratio: float = 0.2
    dense_mesh_subsequence_window: int = 40
    dense_mesh_subsequence_stride: int = 20
    dense_mvs_faces: tuple[str, ...] = ("front", "right", "back", "left")
    dense_patch_match_temporal_window: int = 4
    dense_patch_match_min_sparse_points: int = 8
    dense_patch_match_depth_quantile_low: float = 0.02
    dense_patch_match_depth_quantile_high: float = 0.98
    dense_patch_match_depth_min_floor_m: float = 0.2
    raycast_backend: str = "trimesh"
    raycast_chunk_rows: int = 64
    raycast_write_depth_exr: bool = False
    raycast_write_confidence_exr: bool = False
    raycast_write_mask_png: bool = False
    confidence_support_count_scale: float = 8.0
    confidence_reproj_err_px_scale: float = 1.5
    confidence_depth_dispersion_rel_scale: float = 0.05
    confidence_mesh_backend_weight: float = 1.0
    confidence_fallback_backend_weight: float = 0.7
    qc_min_mean_confidence: float = 0.25
    qc_min_valid_ratio: float = 0.15
    qc_max_seam_median_abs_diff_m: float = 2.0
    qc_max_reprojection_median_abs_rel: float = 0.25
    qc_reprojection_confidence_threshold: float = 0.35
    qc_max_fallback_hit_ratio: float = 0.50
    qc_max_no_hit_ratio: float = 0.75
    qc_gis_warn_abs_err_m: float = 15.0
    qc_min_frames_for_metrics: int = 2
    qc_fail_sequence_mean_valid_ratio: float = 0.01
    pilot_sequence_only: bool = True
    log_level: str = "INFO"

    @property
    def sequence_dir(self) -> Path:
        return self.dataset_root / self.sequence_id

    @property
    def sequence_output_dir(self) -> Path:
        root = self.output_root or (self.dataset_root / self.output_root_dirname)
        return root / self.sequence_id

    @property
    def colmap_workspace_root_dir(self) -> Path:
        return self.colmap_workspace_root or DEFAULT_COLMAP_WORKSPACE_ROOT

    @property
    def sequence_log_dir(self) -> Path:
        return self.sequence_output_dir / "logs"


def _load_config_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return dict(raw)


def _normalize_config_mapping(raw: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(raw)
    if normalized.get("dataset_root") is not None:
        normalized["dataset_root"] = Path(normalized["dataset_root"])
    if normalized.get("output_root") is not None:
        normalized["output_root"] = Path(normalized["output_root"])
    if normalized.get("output_root_dirname") is not None:
        normalized["output_root_dirname"] = str(normalized["output_root_dirname"]).strip()
    if normalized.get("colmap_workspace_root") is not None:
        normalized["colmap_workspace_root"] = Path(normalized["colmap_workspace_root"])
    if normalized.get("image_subdirs") is not None:
        normalized["image_subdirs"] = tuple(normalized["image_subdirs"])
    if normalized.get("image_extensions") is not None:
        normalized["image_extensions"] = tuple(normalized["image_extensions"])
    if normalized.get("log_level") is not None:
        normalized["log_level"] = str(normalized["log_level"]).upper()
    if normalized.get("enu_origin_mode") is not None:
        normalized["enu_origin_mode"] = str(normalized["enu_origin_mode"]).lower()
    if normalized.get("gps_smoothing_window") is not None:
        normalized["gps_smoothing_window"] = int(normalized["gps_smoothing_window"])
    if normalized.get("experimental_use_pose_prior_mapper") is not None:
        normalized["experimental_use_pose_prior_mapper"] = bool(normalized["experimental_use_pose_prior_mapper"])
    if normalized.get("sfm_min_pose_recovery_ratio") is not None:
        normalized["sfm_min_pose_recovery_ratio"] = float(normalized["sfm_min_pose_recovery_ratio"])
    if normalized.get("sim3_stationary_speed_threshold_mps") is not None:
        normalized["sim3_stationary_speed_threshold_mps"] = float(normalized["sim3_stationary_speed_threshold_mps"])
    if normalized.get("sim3_min_baseline_m") is not None:
        normalized["sim3_min_baseline_m"] = float(normalized["sim3_min_baseline_m"])
    if normalized.get("sim3_ransac_inlier_threshold_m") is not None:
        normalized["sim3_ransac_inlier_threshold_m"] = float(normalized["sim3_ransac_inlier_threshold_m"])
    if normalized.get("sim3_ransac_trials") is not None:
        normalized["sim3_ransac_trials"] = int(normalized["sim3_ransac_trials"])
    if normalized.get("sim3_huber_delta_m") is not None:
        normalized["sim3_huber_delta_m"] = float(normalized["sim3_huber_delta_m"])
    if normalized.get("dense_coverage_min_points") is not None:
        normalized["dense_coverage_min_points"] = int(normalized["dense_coverage_min_points"])
    if normalized.get("dense_coverage_radius_m") is not None:
        normalized["dense_coverage_radius_m"] = float(normalized["dense_coverage_radius_m"])
    if normalized.get("dense_mesh_min_points") is not None:
        normalized["dense_mesh_min_points"] = int(normalized["dense_mesh_min_points"])
    if normalized.get("dense_mesh_min_faces") is not None:
        normalized["dense_mesh_min_faces"] = int(normalized["dense_mesh_min_faces"])
    if normalized.get("dense_mesh_min_coverage_ratio") is not None:
        normalized["dense_mesh_min_coverage_ratio"] = float(normalized["dense_mesh_min_coverage_ratio"])
    if normalized.get("dense_mesh_subsequence_window") is not None:
        normalized["dense_mesh_subsequence_window"] = int(normalized["dense_mesh_subsequence_window"])
    if normalized.get("dense_mesh_subsequence_stride") is not None:
        normalized["dense_mesh_subsequence_stride"] = int(normalized["dense_mesh_subsequence_stride"])
    if normalized.get("dense_mvs_faces") is not None:
        normalized["dense_mvs_faces"] = tuple(str(face).lower() for face in normalized["dense_mvs_faces"])
    if normalized.get("dense_patch_match_temporal_window") is not None:
        normalized["dense_patch_match_temporal_window"] = int(normalized["dense_patch_match_temporal_window"])
    if normalized.get("dense_patch_match_min_sparse_points") is not None:
        normalized["dense_patch_match_min_sparse_points"] = int(normalized["dense_patch_match_min_sparse_points"])
    if normalized.get("dense_patch_match_depth_quantile_low") is not None:
        normalized["dense_patch_match_depth_quantile_low"] = float(normalized["dense_patch_match_depth_quantile_low"])
    if normalized.get("dense_patch_match_depth_quantile_high") is not None:
        normalized["dense_patch_match_depth_quantile_high"] = float(normalized["dense_patch_match_depth_quantile_high"])
    if normalized.get("dense_patch_match_depth_min_floor_m") is not None:
        normalized["dense_patch_match_depth_min_floor_m"] = float(normalized["dense_patch_match_depth_min_floor_m"])
    if normalized.get("raycast_backend") is not None:
        normalized["raycast_backend"] = str(normalized["raycast_backend"]).lower()
    if normalized.get("raycast_chunk_rows") is not None:
        normalized["raycast_chunk_rows"] = int(normalized["raycast_chunk_rows"])
    if normalized.get("raycast_write_depth_exr") is not None:
        normalized["raycast_write_depth_exr"] = bool(normalized["raycast_write_depth_exr"])
    if normalized.get("raycast_write_confidence_exr") is not None:
        normalized["raycast_write_confidence_exr"] = bool(normalized["raycast_write_confidence_exr"])
    if normalized.get("raycast_write_mask_png") is not None:
        normalized["raycast_write_mask_png"] = bool(normalized["raycast_write_mask_png"])
    if normalized.get("confidence_support_count_scale") is not None:
        normalized["confidence_support_count_scale"] = float(normalized["confidence_support_count_scale"])
    if normalized.get("confidence_reproj_err_px_scale") is not None:
        normalized["confidence_reproj_err_px_scale"] = float(normalized["confidence_reproj_err_px_scale"])
    if normalized.get("confidence_depth_dispersion_rel_scale") is not None:
        normalized["confidence_depth_dispersion_rel_scale"] = float(normalized["confidence_depth_dispersion_rel_scale"])
    if normalized.get("confidence_mesh_backend_weight") is not None:
        normalized["confidence_mesh_backend_weight"] = float(normalized["confidence_mesh_backend_weight"])
    if normalized.get("confidence_fallback_backend_weight") is not None:
        normalized["confidence_fallback_backend_weight"] = float(normalized["confidence_fallback_backend_weight"])
    if normalized.get("qc_min_mean_confidence") is not None:
        normalized["qc_min_mean_confidence"] = float(normalized["qc_min_mean_confidence"])
    if normalized.get("qc_min_valid_ratio") is not None:
        normalized["qc_min_valid_ratio"] = float(normalized["qc_min_valid_ratio"])
    if normalized.get("qc_max_seam_median_abs_diff_m") is not None:
        normalized["qc_max_seam_median_abs_diff_m"] = float(normalized["qc_max_seam_median_abs_diff_m"])
    if normalized.get("qc_max_reprojection_median_abs_rel") is not None:
        normalized["qc_max_reprojection_median_abs_rel"] = float(normalized["qc_max_reprojection_median_abs_rel"])
    if normalized.get("qc_reprojection_confidence_threshold") is not None:
        normalized["qc_reprojection_confidence_threshold"] = float(normalized["qc_reprojection_confidence_threshold"])
    if normalized.get("qc_max_fallback_hit_ratio") is not None:
        normalized["qc_max_fallback_hit_ratio"] = float(normalized["qc_max_fallback_hit_ratio"])
    if normalized.get("qc_max_no_hit_ratio") is not None:
        normalized["qc_max_no_hit_ratio"] = float(normalized["qc_max_no_hit_ratio"])
    if normalized.get("qc_gis_warn_abs_err_m") is not None:
        normalized["qc_gis_warn_abs_err_m"] = float(normalized["qc_gis_warn_abs_err_m"])
    if normalized.get("qc_min_frames_for_metrics") is not None:
        normalized["qc_min_frames_for_metrics"] = int(normalized["qc_min_frames_for_metrics"])
    if normalized.get("qc_fail_sequence_mean_valid_ratio") is not None:
        normalized["qc_fail_sequence_mean_valid_ratio"] = float(normalized["qc_fail_sequence_mean_valid_ratio"])
    return normalized


def config_to_dict(config: PipelineConfig) -> dict[str, Any]:
    return {
        "dataset_root": str(config.dataset_root),
        "sequence_id": config.sequence_id,
        "output_root": str(config.output_root) if config.output_root else None,
        "output_root_dirname": config.output_root_dirname,
        "colmap_workspace_root": str(config.colmap_workspace_root) if config.colmap_workspace_root else None,
        "image_subdirs": list(config.image_subdirs),
        "image_extensions": list(config.image_extensions),
        "gps_csv_name": config.gps_csv_name,
        "buildings_geojson_name": config.buildings_geojson_name,
        "colmap_bin": config.colmap_bin,
        "cube_face_size": config.cube_face_size,
        "cube_face_fov_deg": config.cube_face_fov_deg,
        "max_quicklook_frames": config.max_quicklook_frames,
        "sequential_overlap": config.sequential_overlap,
        "raycast_depth_min_m": config.raycast_depth_min_m,
        "raycast_depth_max_m": config.raycast_depth_max_m,
        "enu_origin_mode": config.enu_origin_mode,
        "gps_smoothing_window": config.gps_smoothing_window,
        "experimental_use_pose_prior_mapper": config.experimental_use_pose_prior_mapper,
        "sfm_min_pose_recovery_ratio": config.sfm_min_pose_recovery_ratio,
        "sim3_drop_stationary_frames": config.sim3_drop_stationary_frames,
        "sim3_stationary_speed_threshold_mps": config.sim3_stationary_speed_threshold_mps,
        "sim3_min_baseline_m": config.sim3_min_baseline_m,
        "sim3_ransac_inlier_threshold_m": config.sim3_ransac_inlier_threshold_m,
        "sim3_ransac_trials": config.sim3_ransac_trials,
        "sim3_huber_delta_m": config.sim3_huber_delta_m,
        "dense_coverage_min_points": config.dense_coverage_min_points,
        "dense_coverage_radius_m": config.dense_coverage_radius_m,
        "dense_mesh_min_points": config.dense_mesh_min_points,
        "dense_mesh_min_faces": config.dense_mesh_min_faces,
        "dense_mesh_min_coverage_ratio": config.dense_mesh_min_coverage_ratio,
        "dense_mesh_subsequence_window": config.dense_mesh_subsequence_window,
        "dense_mesh_subsequence_stride": config.dense_mesh_subsequence_stride,
        "dense_mvs_faces": list(config.dense_mvs_faces),
        "dense_patch_match_temporal_window": config.dense_patch_match_temporal_window,
        "dense_patch_match_min_sparse_points": config.dense_patch_match_min_sparse_points,
        "dense_patch_match_depth_quantile_low": config.dense_patch_match_depth_quantile_low,
        "dense_patch_match_depth_quantile_high": config.dense_patch_match_depth_quantile_high,
        "dense_patch_match_depth_min_floor_m": config.dense_patch_match_depth_min_floor_m,
        "raycast_backend": config.raycast_backend,
        "raycast_chunk_rows": config.raycast_chunk_rows,
        "raycast_write_depth_exr": config.raycast_write_depth_exr,
        "raycast_write_confidence_exr": config.raycast_write_confidence_exr,
        "raycast_write_mask_png": config.raycast_write_mask_png,
        "confidence_support_count_scale": config.confidence_support_count_scale,
        "confidence_reproj_err_px_scale": config.confidence_reproj_err_px_scale,
        "confidence_depth_dispersion_rel_scale": config.confidence_depth_dispersion_rel_scale,
        "confidence_mesh_backend_weight": config.confidence_mesh_backend_weight,
        "confidence_fallback_backend_weight": config.confidence_fallback_backend_weight,
        "qc_min_mean_confidence": config.qc_min_mean_confidence,
        "qc_min_valid_ratio": config.qc_min_valid_ratio,
        "qc_max_seam_median_abs_diff_m": config.qc_max_seam_median_abs_diff_m,
        "qc_max_reprojection_median_abs_rel": config.qc_max_reprojection_median_abs_rel,
        "qc_reprojection_confidence_threshold": config.qc_reprojection_confidence_threshold,
        "qc_max_fallback_hit_ratio": config.qc_max_fallback_hit_ratio,
        "qc_max_no_hit_ratio": config.qc_max_no_hit_ratio,
        "qc_gis_warn_abs_err_m": config.qc_gis_warn_abs_err_m,
        "qc_min_frames_for_metrics": config.qc_min_frames_for_metrics,
        "qc_fail_sequence_mean_valid_ratio": config.qc_fail_sequence_mean_valid_ratio,
        "pilot_sequence_only": config.pilot_sequence_only,
        "log_level": config.log_level,
    }


def build_config(
    config_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> PipelineConfig:
    payload: dict[str, Any] = {}
    if config_path is not None:
        payload.update(_load_config_mapping(config_path))
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                payload[key] = value

    missing = [key for key in ("dataset_root", "sequence_id") if payload.get(key) in (None, "")]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required config values: {joined}")

    config = PipelineConfig(**_normalize_config_mapping(payload))
    if not config.output_root_dirname:
        raise ValueError("output_root_dirname must not be empty")
    if config.enu_origin_mode not in {"first", "centroid"}:
        raise ValueError("enu_origin_mode must be either 'first' or 'centroid'")
    if config.gps_smoothing_window < 1:
        raise ValueError("gps_smoothing_window must be >= 1")
    if not (0.0 <= config.sfm_min_pose_recovery_ratio <= 1.0):
        raise ValueError("sfm_min_pose_recovery_ratio must be between 0 and 1")
    if config.sim3_stationary_speed_threshold_mps < 0.0:
        raise ValueError("sim3_stationary_speed_threshold_mps must be >= 0")
    if config.sim3_min_baseline_m <= 0.0:
        raise ValueError("sim3_min_baseline_m must be > 0")
    if config.sim3_ransac_inlier_threshold_m <= 0.0:
        raise ValueError("sim3_ransac_inlier_threshold_m must be > 0")
    if config.sim3_ransac_trials < 0:
        raise ValueError("sim3_ransac_trials must be >= 0")
    if config.sim3_huber_delta_m <= 0.0:
        raise ValueError("sim3_huber_delta_m must be > 0")
    if config.dense_coverage_min_points <= 0:
        raise ValueError("dense_coverage_min_points must be > 0")
    if config.dense_coverage_radius_m <= 0.0:
        raise ValueError("dense_coverage_radius_m must be > 0")
    if config.dense_mesh_min_points <= 0:
        raise ValueError("dense_mesh_min_points must be > 0")
    if config.dense_mesh_min_faces <= 0:
        raise ValueError("dense_mesh_min_faces must be > 0")
    if not (0.0 <= config.dense_mesh_min_coverage_ratio <= 1.0):
        raise ValueError("dense_mesh_min_coverage_ratio must be between 0 and 1")
    if config.dense_mesh_subsequence_window < 1:
        raise ValueError("dense_mesh_subsequence_window must be >= 1")
    if config.dense_mesh_subsequence_stride < 1:
        raise ValueError("dense_mesh_subsequence_stride must be >= 1")
    valid_dense_faces = {"front", "right", "back", "left", "up", "down"}
    if not config.dense_mvs_faces:
        raise ValueError("dense_mvs_faces must contain at least one face")
    if any(face not in valid_dense_faces for face in config.dense_mvs_faces):
        raise ValueError("dense_mvs_faces entries must be one of front/right/back/left/up/down")
    if config.dense_patch_match_temporal_window < 1:
        raise ValueError("dense_patch_match_temporal_window must be >= 1")
    if config.dense_patch_match_min_sparse_points < 1:
        raise ValueError("dense_patch_match_min_sparse_points must be >= 1")
    if not (0.0 <= config.dense_patch_match_depth_quantile_low < config.dense_patch_match_depth_quantile_high <= 1.0):
        raise ValueError(
            "dense_patch_match_depth_quantile_low/high must satisfy 0 <= low < high <= 1"
        )
    if config.dense_patch_match_depth_min_floor_m <= 0.0:
        raise ValueError("dense_patch_match_depth_min_floor_m must be > 0")
    if config.raycast_backend not in {"trimesh", "numpy"}:
        raise ValueError("raycast_backend must be either 'trimesh' or 'numpy'")
    if config.raycast_chunk_rows < 1:
        raise ValueError("raycast_chunk_rows must be >= 1")
    if config.confidence_support_count_scale <= 0.0:
        raise ValueError("confidence_support_count_scale must be > 0")
    if config.confidence_reproj_err_px_scale <= 0.0:
        raise ValueError("confidence_reproj_err_px_scale must be > 0")
    if config.confidence_depth_dispersion_rel_scale <= 0.0:
        raise ValueError("confidence_depth_dispersion_rel_scale must be > 0")
    if not (0.0 <= config.confidence_mesh_backend_weight <= 1.0):
        raise ValueError("confidence_mesh_backend_weight must be between 0 and 1")
    if not (0.0 <= config.confidence_fallback_backend_weight <= 1.0):
        raise ValueError("confidence_fallback_backend_weight must be between 0 and 1")
    if not (0.0 <= config.qc_min_mean_confidence <= 1.0):
        raise ValueError("qc_min_mean_confidence must be between 0 and 1")
    if not (0.0 <= config.qc_min_valid_ratio <= 1.0):
        raise ValueError("qc_min_valid_ratio must be between 0 and 1")
    if config.qc_max_seam_median_abs_diff_m < 0.0:
        raise ValueError("qc_max_seam_median_abs_diff_m must be >= 0")
    if config.qc_max_reprojection_median_abs_rel < 0.0:
        raise ValueError("qc_max_reprojection_median_abs_rel must be >= 0")
    if not (0.0 <= config.qc_reprojection_confidence_threshold <= 1.0):
        raise ValueError("qc_reprojection_confidence_threshold must be between 0 and 1")
    if not (0.0 <= config.qc_max_fallback_hit_ratio <= 1.0):
        raise ValueError("qc_max_fallback_hit_ratio must be between 0 and 1")
    if not (0.0 <= config.qc_max_no_hit_ratio <= 1.0):
        raise ValueError("qc_max_no_hit_ratio must be between 0 and 1")
    if config.qc_gis_warn_abs_err_m < 0.0:
        raise ValueError("qc_gis_warn_abs_err_m must be >= 0")
    if config.qc_min_frames_for_metrics < 2:
        raise ValueError("qc_min_frames_for_metrics must be >= 2")
    if not (0.0 <= config.qc_fail_sequence_mean_valid_ratio <= 1.0):
        raise ValueError("qc_fail_sequence_mean_valid_ratio must be between 0 and 1")
    return config


def load_config(path: Path) -> PipelineConfig:
    return build_config(config_path=path)


def save_config(config: PipelineConfig, path: Path) -> None:
    payload = config_to_dict(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
