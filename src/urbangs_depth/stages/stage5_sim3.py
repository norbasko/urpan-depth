from __future__ import annotations

import json

import numpy as np
import pandas as pd

from urbangs_depth.linalg import left_multiply, matmul33
from urbangs_depth.rotations import qvec_to_rotmat, rotmat_to_qvec
from urbangs_depth.sim3 import estimate_sim3_robust
from urbangs_depth.stages.base import Stage, StageContext


def _trajectory_baseline_m(points_xyz: np.ndarray) -> float:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3 or len(points_xyz) == 0:
        return 0.0
    return float(np.linalg.norm(points_xyz.max(axis=0) - points_xyz.min(axis=0)))


def _filter_stationary_frames(
    merged: pd.DataFrame,
    speed_threshold_mps: float,
) -> tuple[pd.DataFrame, int, bool]:
    speed_series = None
    if "speed3d" in merged.columns:
        speed_series = merged["speed3d"].abs()
    elif "speed" in merged.columns:
        speed_series = merged["speed"].abs()

    if speed_series is None:
        return merged.copy(), 0, False

    keep_mask = speed_series >= speed_threshold_mps
    filtered = merged.loc[keep_mask].copy()
    if len(filtered) < 3:
        return merged.copy(), 0, False
    return filtered, int((~keep_mask).sum()), True


class Sim3Stage(Stage):
    stage_id = 5
    name = "sim3"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest_path = ctx.stage_output_dir(2) / "manifest_enu.csv"
        poses_path = ctx.stage_output_dir(4) / "poses_sfm.csv"
        if not manifest_path.exists() or not poses_path.exists():
            raise FileNotFoundError("Required inputs missing; run stages 2 and 4 first")

        manifest = pd.read_csv(manifest_path)
        poses = pd.read_csv(poses_path)

        merged = poses.merge(
            manifest[["frame_id", "enu_x_m", "enu_y_m", "enu_z_m", "speed", "speed3d", "timestamp_s"]],
            on="frame_id",
            how="inner",
        )
        if len(merged) < 3:
            raise RuntimeError("Need at least 3 matched frames for Sim(3) alignment")

        initial_correspondence_count = int(len(merged))
        stationary_dropped = 0
        stationary_filter_used = False
        if ctx.config.sim3_drop_stationary_frames:
            filtered, stationary_dropped, stationary_filter_used = _filter_stationary_frames(
                merged,
                speed_threshold_mps=ctx.config.sim3_stationary_speed_threshold_mps,
            )
            baseline_filtered = _trajectory_baseline_m(
                filtered[["enu_x_m", "enu_y_m", "enu_z_m"]].to_numpy(dtype=np.float64)
            )
            if len(filtered) >= 3 and baseline_filtered >= ctx.config.sim3_min_baseline_m:
                merged = filtered
            else:
                stationary_dropped = 0
                stationary_filter_used = False

        observed_baseline_m = _trajectory_baseline_m(
            merged[["enu_x_m", "enu_y_m", "enu_z_m"]].to_numpy(dtype=np.float64)
        )
        if observed_baseline_m < ctx.config.sim3_min_baseline_m:
            raise RuntimeError(
                f"GPS baseline {observed_baseline_m:.3f} m is below required minimum "
                f"{ctx.config.sim3_min_baseline_m:.3f} m"
            )

        src = merged[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
        dst = merged[["enu_x_m", "enu_y_m", "enu_z_m"]].to_numpy(dtype=np.float64)

        robust = estimate_sim3_robust(
            src,
            dst,
            ransac_inlier_threshold_m=ctx.config.sim3_ransac_inlier_threshold_m,
            ransac_trials=ctx.config.sim3_ransac_trials,
            huber_delta_m=ctx.config.sim3_huber_delta_m,
        )
        sim3 = robust.sim3
        residual = robust.residuals
        inlier_mask = robust.inlier_mask
        inlier_count = int(inlier_mask.sum())
        if inlier_count < 3:
            raise RuntimeError("Robust Sim(3) fit produced fewer than 3 inlier correspondences")

        sim3_json = {
            "alignment_method": "posthoc_umeyama_ransac_huber",
            "experimental_use_pose_prior_mapper": bool(ctx.config.experimental_use_pose_prior_mapper),
            "scale": float(sim3.scale),
            "rotation": sim3.rotation.tolist(),
            "translation": sim3.translation.tolist(),
            "rmse_m": float(np.sqrt(np.mean(residual**2))),
            "median_residual_m": float(np.median(residual)),
            "num_correspondences_initial": initial_correspondence_count,
            "num_correspondences_used": int(len(merged)),
            "num_inliers": inlier_count,
            "inlier_ratio": float(inlier_count / len(merged)),
            "drop_stationary_frames": bool(ctx.config.sim3_drop_stationary_frames),
            "stationary_filter_used": stationary_filter_used,
            "stationary_frames_dropped": stationary_dropped,
            "stationary_speed_threshold_mps": float(ctx.config.sim3_stationary_speed_threshold_mps),
            "minimum_baseline_m": float(ctx.config.sim3_min_baseline_m),
            "observed_baseline_m": observed_baseline_m,
            "ransac_inlier_threshold_m": float(ctx.config.sim3_ransac_inlier_threshold_m),
            "ransac_trials": int(ctx.config.sim3_ransac_trials),
            "huber_delta_m": float(ctx.config.sim3_huber_delta_m),
        }

        out = self.output_dir(ctx)
        sim3_path = out / "sim3.json"
        sim3_path.write_text(json.dumps(sim3_json, indent=2), encoding="utf-8")
        correspondences_path = out / "correspondences_used.csv"

        correspondences_df = merged.copy()
        correspondences_df["sim3_residual_m"] = residual
        correspondences_df["sim3_inlier"] = inlier_mask
        correspondences_df.to_csv(correspondences_path, index=False)

        r_s = sim3.rotation
        metric_rows: list[dict[str, object]] = []

        for row in poses.itertuples(index=False):
            c_s = np.array([row.cx, row.cy, row.cz], dtype=np.float64)
            c_m = sim3.apply(c_s[None, :])[0]

            q_s = np.array([row.qw, row.qx, row.qy, row.qz], dtype=np.float64)
            r_ws = qvec_to_rotmat(q_s)

            # World frame rotation update under world transform x_m = s*R*x_s + t
            r_wm = matmul33(r_ws, r_s.T)
            t_wm = -left_multiply(r_wm, c_m)
            q_m = rotmat_to_qvec(r_wm)

            metric_rows.append(
                {
                    "frame_id": row.frame_id,
                    "qw": float(q_m[0]),
                    "qx": float(q_m[1]),
                    "qy": float(q_m[2]),
                    "qz": float(q_m[3]),
                    "tx": float(t_wm[0]),
                    "ty": float(t_wm[1]),
                    "tz": float(t_wm[2]),
                    "cx": float(c_m[0]),
                    "cy": float(c_m[1]),
                    "cz": float(c_m[2]),
                }
            )

        metric_df = pd.DataFrame.from_records(metric_rows)
        metric_df = metric_df.merge(
            manifest[["frame_id", "enu_x_m", "enu_y_m", "enu_z_m"]],
            on="frame_id",
            how="left",
        )

        d = metric_df[["cx", "cy", "cz"]].to_numpy(dtype=np.float64) - metric_df[
            ["enu_x_m", "enu_y_m", "enu_z_m"]
        ].to_numpy(dtype=np.float64)
        metric_df["gps_residual_m"] = np.linalg.norm(d, axis=1)

        metric_poses_path = out / "poses_metric.csv"
        metric_df.to_csv(metric_poses_path, index=False)

        return {
            "sim3_json": str(sim3_path),
            "correspondences_csv": str(correspondences_path),
            "poses_metric_csv": str(metric_poses_path),
            "rmse_m": sim3_json["rmse_m"],
            "median_residual_m": sim3_json["median_residual_m"],
            "num_correspondences": sim3_json["num_correspondences_used"],
        }
