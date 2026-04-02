from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from urbangs_depth.depth_bundle import load_depth_bundle
from urbangs_depth.geo import geodetic_to_enu
from urbangs_depth.linalg import rotate_points
from urbangs_depth.rotations import qvec_to_rotmat
from urbangs_depth.spherical import equirect_pixel_to_ray
from urbangs_depth.stages.base import Stage, StageContext
from urbangs_depth.utils import read_json


def _sample_depth_nearest(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    confidence: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = depth.shape
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    inb = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out_depth = np.full(u.shape[0], np.nan, dtype=np.float64)
    out_conf = np.zeros(u.shape[0], dtype=np.float32)
    ok = np.zeros(u.shape[0], dtype=bool)
    if np.any(inb):
        d = depth[vi[inb], ui[inb]].astype(np.float64)
        m = valid_mask[vi[inb], ui[inb]] > 0
        c = confidence[vi[inb], ui[inb]].astype(np.float32)
        valid = np.isfinite(d) & m
        out_idx = np.where(inb)[0]
        out_depth[out_idx] = d
        out_conf[out_idx] = c
        ok[out_idx] = valid
    return out_depth, out_conf, ok


def _compute_reprojection_consistency(
    rows: pd.DataFrame,
    bundle_cache: dict[str, dict[str, np.ndarray]],
    confidence_threshold: float,
    max_pairs: int = 20,
    sample_per_pair: int = 5000,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    if len(rows) < 2:
        empty = {
            "num_pairs": 0,
            "reproj_abs_err_m_median": float("nan"),
            "reproj_abs_err_m_p90": float("nan"),
            "reproj_rel_err_median": float("nan"),
            "reproj_rel_err_p90": float("nan"),
            "reproj_valid_sample_count": 0,
        }
        return empty, {}

    abs_err_all: list[np.ndarray] = []
    rel_err_all: list[np.ndarray] = []
    per_frame: dict[str, dict[str, float]] = {}
    pair_count = min(max_pairs, len(rows) - 1)
    rng = np.random.default_rng(42)

    for i in range(pair_count):
        a = rows.iloc[i]
        b = rows.iloc[i + 1]
        bundle_a = bundle_cache[str(a["bundle_path"])]
        bundle_b = bundle_cache[str(b["bundle_path"])]

        d_a = bundle_a["depth_range_m"].astype(np.float64)
        m_a = bundle_a["valid_mask"].astype(np.uint8) > 0
        c_a = bundle_a["confidence"].astype(np.float32)
        d_b = bundle_b["depth_range_m"].astype(np.float64)
        m_b = bundle_b["valid_mask"].astype(np.uint8) > 0
        c_b = bundle_b["confidence"].astype(np.float32)

        valid_ya, valid_xa = np.where(m_a & np.isfinite(d_a) & (c_a >= confidence_threshold))
        if valid_xa.size == 0:
            per_frame[str(a["frame_id"])] = {
                "reproj_valid_sample_count": 0,
                "reproj_abs_err_m_median": float("nan"),
                "reproj_rel_err_median": float("nan"),
            }
            continue

        sel = rng.choice(valid_xa.size, size=min(sample_per_pair, valid_xa.size), replace=False)
        u = valid_xa[sel].astype(np.float64)
        v = valid_ya[sel].astype(np.float64)
        depth = d_a[valid_ya[sel], valid_xa[sel]]

        rays = equirect_pixel_to_ray(u, v, int(a["width"]), int(a["height"]))
        pts_cam_a = rays * depth[:, None]

        q_a = np.array([a["qw"], a["qx"], a["qy"], a["qz"]], dtype=np.float64)
        q_b = np.array([b["qw"], b["qx"], b["qy"], b["qz"]], dtype=np.float64)
        r_a = qvec_to_rotmat(q_a)
        r_b = qvec_to_rotmat(q_b)
        c_a_w = np.array([a["cx"], a["cy"], a["cz"]], dtype=np.float64)
        c_b_w = np.array([b["cx"], b["cy"], b["cz"]], dtype=np.float64)

        pts_world = rotate_points(pts_cam_a, r_a.T) + c_a_w[None, :]
        vec_b_w = pts_world - c_b_w[None, :]
        pts_cam_b = rotate_points(vec_b_w, r_b)
        dist_b = np.linalg.norm(pts_cam_b, axis=1)
        rays_b = pts_cam_b / np.maximum(dist_b[:, None], 1e-9)

        lon = np.arctan2(rays_b[:, 0], rays_b[:, 2])
        lat = np.arcsin(np.clip(rays_b[:, 1], -1.0, 1.0))
        u_b = np.mod(((lon + np.pi) / (2.0 * np.pi)) * float(int(b["width"])), float(int(b["width"])))
        v_b = (0.5 - (lat / np.pi)) * float(int(b["height"]) - 1)
        d_b_sample, c_b_sample, ok = _sample_depth_nearest(d_b, m_b.astype(np.uint8), c_b, u_b, v_b)

        good = ok & np.isfinite(dist_b) & (dist_b > 1e-3) & (c_b_sample >= confidence_threshold)
        if np.any(good):
            abs_err = np.abs(d_b_sample[good] - dist_b[good])
            rel_err = abs_err / np.maximum(dist_b[good], 1e-6)
            abs_err_all.append(abs_err)
            rel_err_all.append(rel_err)
            per_frame[str(a["frame_id"])] = {
                "reproj_valid_sample_count": int(abs_err.shape[0]),
                "reproj_abs_err_m_median": float(np.median(abs_err)),
                "reproj_rel_err_median": float(np.median(rel_err)),
            }
        else:
            per_frame[str(a["frame_id"])] = {
                "reproj_valid_sample_count": 0,
                "reproj_abs_err_m_median": float("nan"),
                "reproj_rel_err_median": float("nan"),
            }

    if not abs_err_all:
        return (
            {
                "num_pairs": pair_count,
                "reproj_abs_err_m_median": float("nan"),
                "reproj_abs_err_m_p90": float("nan"),
                "reproj_rel_err_median": float("nan"),
                "reproj_rel_err_p90": float("nan"),
                "reproj_valid_sample_count": 0,
            },
            per_frame,
        )

    err_arr = np.concatenate(abs_err_all)
    rel_arr = np.concatenate(rel_err_all)
    return (
        {
            "num_pairs": pair_count,
            "reproj_abs_err_m_median": float(np.median(err_arr)),
            "reproj_abs_err_m_p90": float(np.percentile(err_arr, 90.0)),
            "reproj_rel_err_median": float(np.median(rel_arr)),
            "reproj_rel_err_p90": float(np.percentile(rel_arr, 90.0)),
            "reproj_valid_sample_count": int(err_arr.shape[0]),
        },
        per_frame,
    )


def _load_building_polygons_enu(buildings_path: Path, anchor: dict[str, float]) -> list[np.ndarray]:
    raw = json.loads(buildings_path.read_text(encoding="utf-8"))
    features = raw.get("features", [])
    polys: list[np.ndarray] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        rings: list[list[list[float]]] = []
        if gtype == "Polygon":
            rings = [coords[0]] if coords else []
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    rings.append(poly[0])
        else:
            continue

        for ring in rings:
            arr = np.asarray(ring, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            lon = arr[:, 0]
            lat = arr[:, 1]
            alt = np.full_like(lat, anchor["alt"])
            enu, _ = geodetic_to_enu(lat, lon, alt, anchor["lat"], anchor["lon"], anchor["alt"])
            polys.append(enu[:, :2])
    return polys


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _ray_polygon_distance_xy(origin_xy: np.ndarray, direction_xy: np.ndarray, polygon_xy: np.ndarray) -> float:
    nearest = np.inf
    if polygon_xy.shape[0] < 2:
        return nearest
    for idx in range(polygon_xy.shape[0] - 1):
        a = polygon_xy[idx]
        b = polygon_xy[idx + 1]
        edge = b - a
        denom = _cross2d(direction_xy, edge)
        if abs(denom) < 1e-9:
            continue
        ao = a - origin_xy
        t = _cross2d(ao, edge) / denom
        u = _cross2d(ao, direction_xy) / denom
        if t >= 0.0 and 0.0 <= u <= 1.0:
            nearest = min(nearest, float(t))
    return nearest


def _compute_gis_sanity(
    rows: pd.DataFrame,
    bundle_cache: dict[str, dict[str, np.ndarray]],
    buildings_path: Path,
    anchor: dict[str, float],
    confidence_threshold: float,
    max_frames: int,
    warn_threshold_m: float,
) -> dict[str, float | int | str]:
    if not buildings_path.exists():
        return {"gis_check_status": "SKIP", "reason": "buildings_geojson_missing"}

    polys = _load_building_polygons_enu(buildings_path, anchor)
    if not polys:
        return {"gis_check_status": "SKIP", "reason": "no_polygon_features"}

    errors: list[float] = []
    if len(rows) <= max_frames:
        sample_rows = rows
    else:
        idx = np.linspace(0, len(rows) - 1, num=max_frames, dtype=np.int64)
        sample_rows = rows.iloc[idx]

    for row in sample_rows.itertuples(index=False):
        bundle = bundle_cache[str(row.bundle_path)]
        depth = bundle["depth_range_m"].astype(np.float64)
        valid_mask = bundle["valid_mask"].astype(np.uint8) > 0
        confidence = bundle["confidence"].astype(np.float32)
        width = int(row.width)
        height = int(row.height)
        v = np.full(min(width, 128), height // 2, dtype=np.float64)
        u = np.linspace(0.0, width - 1.0, num=min(width, 128), dtype=np.float64)
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)

        valid = valid_mask[vi, ui] & np.isfinite(depth[vi, ui]) & (confidence[vi, ui] >= confidence_threshold)
        if not np.any(valid):
            continue

        rays_cam = equirect_pixel_to_ray(u[valid], v[valid], width=width, height=height)
        r_wc = qvec_to_rotmat(np.array([row.qw, row.qx, row.qy, row.qz], dtype=np.float64))
        rays_world = rotate_points(rays_cam, r_wc.T)
        horiz = np.linalg.norm(rays_world[:, :2], axis=1)
        near_horizon = np.abs(rays_world[:, 2]) <= 0.15
        good = near_horizon & (horiz > 1e-6)
        if not np.any(good):
            continue

        origin_xy = np.array([row.cx, row.cy], dtype=np.float64)
        rendered = depth[vi[valid][good], ui[valid][good]]
        dirs_xy = rays_world[good, :2]
        dirs_xy = dirs_xy / np.maximum(np.linalg.norm(dirs_xy, axis=1, keepdims=True), 1e-9)
        for depth_value, dxy in zip(rendered, dirs_xy, strict=True):
            nearest = np.inf
            for poly in polys:
                nearest = min(nearest, _ray_polygon_distance_xy(origin_xy, dxy, poly))
            if np.isfinite(nearest):
                errors.append(float(abs(depth_value - nearest)))

    if not errors:
        return {"gis_check_status": "SKIP", "reason": "no_intersections"}

    arr = np.asarray(errors, dtype=np.float64)
    median = float(np.median(arr))
    p90 = float(np.percentile(arr, 90.0))
    status = "PASS" if median <= warn_threshold_m else "WARN"
    return {
        "gis_check_status": status,
        "gis_sample_count": int(arr.shape[0]),
        "gis_abs_err_m_median": median,
        "gis_abs_err_m_p90": p90,
    }


def _write_trajectory_quicklook(rows: pd.DataFrame, out_path: Path) -> None:
    canvas_w = 900
    canvas_h = 900
    margin = 80
    image = Image.new("RGB", (canvas_w, canvas_h), color="white")
    draw = ImageDraw.Draw(image)

    xy = np.vstack(
        [
            rows[["enu_x_m", "enu_y_m"]].to_numpy(dtype=np.float64),
            rows[["cx", "cy"]].to_numpy(dtype=np.float64),
        ]
    )
    mins = xy.min(axis=0)
    maxs = xy.max(axis=0)
    span = np.maximum(maxs - mins, 1.0)
    scale = min((canvas_w - 2 * margin) / span[0], (canvas_h - 2 * margin) / span[1])

    def _map(points_xy: np.ndarray) -> list[tuple[float, float]]:
        mapped: list[tuple[float, float]] = []
        for east, north in points_xy:
            px = margin + (east - mins[0]) * scale
            py = canvas_h - margin - (north - mins[1]) * scale
            mapped.append((float(px), float(py)))
        return mapped

    draw.rectangle([(margin, margin), (canvas_w - margin, canvas_h - margin)], outline=(210, 210, 210), width=2)
    gps_pts = _map(rows[["enu_x_m", "enu_y_m"]].to_numpy(dtype=np.float64))
    vis_pts = _map(rows[["cx", "cy"]].to_numpy(dtype=np.float64))
    if len(gps_pts) >= 2:
        draw.line(gps_pts, fill=(31, 119, 180), width=4)
    if len(vis_pts) >= 2:
        draw.line(vis_pts, fill=(214, 39, 40), width=4)
    draw.text((margin, 24), "Trajectory: GPS ENU vs aligned visual trajectory", fill=(0, 0, 0))
    image.save(out_path)


def _write_text_quicklook(lines: list[str], out_path: Path) -> None:
    image = Image.new("RGB", (960, 320), color="white")
    draw = ImageDraw.Draw(image)
    y = 20
    for line in lines:
        draw.text((20, y), line, fill=(0, 0, 0))
        y += 24
    image.save(out_path)


class ValidationStage(Stage):
    stage_id = 8
    name = "validation"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest_path = ctx.stage_output_dir(2) / "manifest_enu.csv"
        poses_path = ctx.stage_output_dir(5) / "poses_metric.csv"
        depth_index_path = ctx.sequence_output_dir / "depth_index.csv"
        anchor_path = ctx.stage_output_dir(2) / "enu_anchor.json"
        dense_meta_path = ctx.stage_output_dir(6) / "dense_meta.json"

        required = [manifest_path, poses_path, depth_index_path, anchor_path, dense_meta_path]
        if not all(p.exists() for p in required):
            raise FileNotFoundError("Required Stage 7/8 inputs are missing; run stages 2, 5, 6, 7 first")

        manifest = pd.read_csv(manifest_path)
        poses = pd.read_csv(poses_path)
        index_df = pd.read_csv(depth_index_path)
        anchor = read_json(anchor_path)
        dense_meta = read_json(dense_meta_path)

        pose_cols = ["frame_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "cx", "cy", "cz"]
        rows = (
            manifest[["frame_id", "frame_idx", "timestamp_s", "width", "height", "enu_x_m", "enu_y_m", "enu_z_m"]]
            .merge(poses[pose_cols], on="frame_id", how="inner")
            .merge(index_df, on=["frame_id", "width", "height"], how="inner")
            .sort_values("frame_idx")
            .reset_index(drop=True)
        )
        if len(rows) < ctx.config.qc_min_frames_for_metrics:
            raise RuntimeError(
                f"Need at least {ctx.config.qc_min_frames_for_metrics} valid frames for Stage 8 metrics; "
                f"found {len(rows)}"
            )

        bundle_cache: dict[str, dict[str, np.ndarray]] = {}
        for bundle_path_str in rows["bundle_path"].tolist():
            bundle_path = Path(str(bundle_path_str))
            if not bundle_path.exists():
                raise FileNotFoundError(f"Stage 7 depth bundle is missing: {bundle_path}")
            try:
                bundle_cache[str(bundle_path)] = load_depth_bundle(bundle_path)
            except Exception as exc:
                raise RuntimeError(f"Stage 7 depth bundle is unreadable: {bundle_path}") from exc

        mean_valid_ratio = float(rows["valid_ratio"].mean())
        if mean_valid_ratio < ctx.config.qc_fail_sequence_mean_valid_ratio:
            raise RuntimeError(
                f"Mean valid depth coverage {mean_valid_ratio:.4f} is below structural minimum "
                f"{ctx.config.qc_fail_sequence_mean_valid_ratio:.4f}"
            )

        reproj, reproj_per_frame = _compute_reprojection_consistency(
            rows=rows,
            bundle_cache=bundle_cache,
            confidence_threshold=ctx.config.qc_reprojection_confidence_threshold,
        )

        traj_res = np.linalg.norm(
            rows[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
            - rows[["enu_x_m", "enu_y_m", "enu_z_m"]].to_numpy(dtype=np.float64),
            axis=1,
        )
        visual_path = float(
            np.linalg.norm(np.diff(rows[["cx", "cy", "cz"]].to_numpy(dtype=np.float64), axis=0), axis=1).sum()
        )
        gps_path = float(
            np.linalg.norm(np.diff(rows[["enu_x_m", "enu_y_m", "enu_z_m"]].to_numpy(dtype=np.float64), axis=0), axis=1).sum()
        )
        gps_summary = {
            "visual_path_length_m": visual_path,
            "gps_path_length_m": gps_path,
            "path_length_ratio": float(visual_path / gps_path) if gps_path > 1e-9 else float("nan"),
            "path_length_delta_m": float(visual_path - gps_path),
            "gps_center_residual_m_median": float(np.median(traj_res)),
            "gps_center_residual_m_p90": float(np.percentile(traj_res, 90.0)),
        }

        geometry_stats_path = Path(str(dense_meta.get("geometry_stats_json", "")))
        geometry_stats = read_json(geometry_stats_path) if geometry_stats_path.exists() else {}

        buildings_path = ctx.sequence_dir / ctx.config.buildings_geojson_name
        gis = _compute_gis_sanity(
            rows=rows,
            bundle_cache=bundle_cache,
            buildings_path=buildings_path,
            anchor=anchor,
            confidence_threshold=ctx.config.qc_reprojection_confidence_threshold,
            max_frames=ctx.config.max_quicklook_frames,
            warn_threshold_m=ctx.config.qc_gis_warn_abs_err_m,
        )

        per_frame_reproj_rows = [{"frame_id": frame_id, **metrics} for frame_id, metrics in reproj_per_frame.items()]
        reproj_df = pd.DataFrame.from_records(per_frame_reproj_rows)
        flagged = rows.merge(reproj_df, on="frame_id", how="left")
        flagged["LOW_VALID_COVERAGE"] = flagged["valid_ratio"] < ctx.config.qc_min_valid_ratio
        flagged["LOW_CONFIDENCE"] = flagged["mean_confidence"] < ctx.config.qc_min_mean_confidence
        flagged["HIGH_SEAM_MISMATCH"] = (
            flagged["seam_median_abs_diff_m"].fillna(0.0) > ctx.config.qc_max_seam_median_abs_diff_m
        )
        flagged["POOR_REPROJECTION"] = (
            flagged["reproj_rel_err_median"].fillna(0.0) > ctx.config.qc_max_reprojection_median_abs_rel
        )
        flagged["HIGH_FALLBACK_RATIO"] = flagged["fallback_hit_ratio"] > ctx.config.qc_max_fallback_hit_ratio
        flagged["HIGH_NO_HIT_RATIO"] = flagged["no_hit_ratio"] > ctx.config.qc_max_no_hit_ratio
        flagged["any_flag"] = flagged[
            [
                "LOW_VALID_COVERAGE",
                "LOW_CONFIDENCE",
                "HIGH_SEAM_MISMATCH",
                "POOR_REPROJECTION",
                "HIGH_FALLBACK_RATIO",
                "HIGH_NO_HIT_RATIO",
            ]
        ].any(axis=1)

        def _flag_reasons(row: pd.Series) -> str:
            reasons = [
                name
                for name in [
                    "LOW_VALID_COVERAGE",
                    "LOW_CONFIDENCE",
                    "HIGH_SEAM_MISMATCH",
                    "POOR_REPROJECTION",
                    "HIGH_FALLBACK_RATIO",
                    "HIGH_NO_HIT_RATIO",
                ]
                if bool(row[name])
            ]
            return ",".join(reasons)

        flagged["flag_reasons"] = flagged.apply(_flag_reasons, axis=1)
        flagged_path = ctx.sequence_output_dir / "flagged_frames.csv"
        flagged.to_csv(flagged_path, index=False)

        quicklook = ctx.sequence_output_dir / "quicklooks" / "stage8"
        quicklook.mkdir(parents=True, exist_ok=True)

        traj_png = quicklook / "trajectory_xy.png"
        _write_trajectory_quicklook(rows, traj_png)

        stage7_quicklook_dir = ctx.sequence_output_dir / "quicklooks" / "stage7"
        copied = 0
        if stage7_quicklook_dir.exists():
            for path in sorted(stage7_quicklook_dir.glob("*.png")):
                shutil.copyfile(path, quicklook / path.name)
                copied += 1
                if copied >= ctx.config.max_quicklook_frames * 4:
                    break

        top_flagged = (
            flagged.loc[flagged["any_flag"]]
            .copy()
            .assign(flag_count=lambda df: df[
                [
                    "LOW_VALID_COVERAGE",
                    "LOW_CONFIDENCE",
                    "HIGH_SEAM_MISMATCH",
                    "POOR_REPROJECTION",
                    "HIGH_FALLBACK_RATIO",
                    "HIGH_NO_HIT_RATIO",
                ]
            ].sum(axis=1))
            .sort_values(["flag_count", "frame_idx"], ascending=[False, True])
        )

        flagged_summary = quicklook / "flagged_frames.png"
        example_ids = top_flagged["frame_id"].tolist()[:8]
        _write_text_quicklook(
            [
                f"Flagged frames: {int(flagged['any_flag'].sum())}",
                f"Mean confidence threshold: {ctx.config.qc_min_mean_confidence:.2f}",
                f"Valid ratio threshold: {ctx.config.qc_min_valid_ratio:.2f}",
                f"Seam threshold: {ctx.config.qc_max_seam_median_abs_diff_m:.2f} m",
                f"Fallback ratio threshold: {ctx.config.qc_max_fallback_hit_ratio:.2f}",
                f"Reprojection threshold: {ctx.config.qc_max_reprojection_median_abs_rel:.2f}",
                "Examples: " + (", ".join(example_ids) if example_ids else "none"),
            ],
            flagged_summary,
        )

        gis_diag = quicklook / "gis_diagnostic.png"
        gis_lines = [
            f"GIS status: {gis.get('gis_check_status', 'SKIP')}",
            f"Samples: {gis.get('gis_sample_count', 0)}",
        ]
        if "gis_abs_err_m_median" in gis:
            gis_lines.append(f"Median abs error: {float(gis['gis_abs_err_m_median']):.3f} m")
            gis_lines.append(f"P90 abs error: {float(gis['gis_abs_err_m_p90']):.3f} m")
        if "reason" in gis:
            gis_lines.append(f"Reason: {gis['reason']}")
        _write_text_quicklook(gis_lines, gis_diag)

        mesh_hit_pixels = int(np.round((rows["mesh_hit_ratio"] * rows["width"] * rows["height"]).sum()))
        fallback_hit_pixels = int(np.round((rows["fallback_hit_ratio"] * rows["width"] * rows["height"]).sum()))
        no_hit_pixels = int(np.round((rows["no_hit_ratio"] * rows["width"] * rows["height"]).sum()))
        coverage_summary = {
            "num_frames": int(len(rows)),
            "mean_valid_ratio": mean_valid_ratio,
            "mean_confidence": float(rows["mean_confidence"].mean()),
            "mesh_hit_pixels": mesh_hit_pixels,
            "fallback_hit_pixels": fallback_hit_pixels,
            "no_hit_pixels": no_hit_pixels,
        }
        seam_summary = {
            "seam_median_abs_diff_m_median": float(rows["seam_median_abs_diff_m"].median()),
            "seam_p90_abs_diff_m_p90": float(rows["seam_p90_abs_diff_m"].quantile(0.90)),
            "seam_valid_disagreement_ratio_mean": float(rows["seam_valid_disagreement_ratio"].mean()),
        }

        qc_reasons: list[str] = []
        notes_on_skipped_checks: list[str] = []
        if int(flagged["any_flag"].sum()) > 0:
            qc_reasons.append("frame_level_flags_present")
        if float(rows["mean_confidence"].mean()) < ctx.config.qc_min_mean_confidence:
            qc_reasons.append("sequence_mean_confidence_below_threshold")
        if mean_valid_ratio < ctx.config.qc_min_valid_ratio:
            qc_reasons.append("sequence_valid_ratio_below_threshold")
        if float(rows["seam_median_abs_diff_m"].fillna(0.0).median()) > ctx.config.qc_max_seam_median_abs_diff_m:
            qc_reasons.append("sequence_seam_mismatch_above_threshold")
        if (
            reproj["reproj_valid_sample_count"] > 0
            and reproj["reproj_rel_err_median"] > ctx.config.qc_max_reprojection_median_abs_rel
        ):
            qc_reasons.append("reprojection_consistency_above_threshold")
        if float(rows["fallback_hit_ratio"].mean()) > ctx.config.qc_max_fallback_hit_ratio:
            qc_reasons.append("sequence_fallback_ratio_above_threshold")
        if gis.get("gis_check_status") == "WARN":
            qc_reasons.append("gis_scale_warning")
        if reproj["reproj_valid_sample_count"] == 0:
            notes_on_skipped_checks.append("reprojection had no valid high-confidence samples")
        if gis.get("gis_check_status") == "SKIP":
            notes_on_skipped_checks.append(f"GIS check skipped: {gis.get('reason', 'unknown')}")

        qc_status = "PASS" if not qc_reasons else "WARN"
        qc = {
            "sequence_id": ctx.config.sequence_id,
            "qc_status": qc_status,
            "qc_reasons": qc_reasons,
            "reprojection_summary": reproj,
            "gps_summary": gps_summary,
            "gis_summary": gis,
            "coverage_summary": coverage_summary,
            "seam_summary": seam_summary,
            "top_flagged_frames": [
                {
                    "frame_id": str(row.frame_id),
                    "flag_reasons": str(row.flag_reasons),
                    "valid_ratio": float(row.valid_ratio),
                    "mean_confidence": float(row.mean_confidence),
                }
                for row in top_flagged.head(10).itertuples(index=False)
            ],
            "notes_on_skipped_checks": notes_on_skipped_checks,
            "geometry_summary": geometry_stats,
            "artifacts": {
                "depth_index_csv": str(depth_index_path),
                "flagged_frames_csv": str(flagged_path),
                "quicklook_dir": str(quicklook),
            },
        }

        qc_json = ctx.sequence_output_dir / "qc_report.json"
        qc_json.write_text(json.dumps(qc, indent=2), encoding="utf-8")

        md_lines = [
            f"# QC Report: {ctx.config.sequence_id}",
            "",
            f"- QC status: {qc_status}",
            f"- QC reasons: {', '.join(qc_reasons) if qc_reasons else 'none'}",
            "",
            "## Reprojection Summary",
            f"- pairs: {reproj['num_pairs']}",
            f"- valid samples: {reproj['reproj_valid_sample_count']}",
            f"- median abs error: {reproj['reproj_abs_err_m_median']:.4f} m",
            f"- p90 abs error: {reproj['reproj_abs_err_m_p90']:.4f} m",
            f"- median rel error: {reproj['reproj_rel_err_median']:.4f}",
            f"- p90 rel error: {reproj['reproj_rel_err_p90']:.4f}",
            "",
            "## GPS Summary",
            f"- visual path length: {gps_summary['visual_path_length_m']:.3f} m",
            f"- GPS path length: {gps_summary['gps_path_length_m']:.3f} m",
            f"- path length ratio: {gps_summary['path_length_ratio']:.4f}",
            f"- path length delta: {gps_summary['path_length_delta_m']:.3f} m",
            f"- center residual median: {gps_summary['gps_center_residual_m_median']:.3f} m",
            f"- center residual p90: {gps_summary['gps_center_residual_m_p90']:.3f} m",
            "",
            "## GIS Summary",
            f"- status: {gis.get('gis_check_status', 'SKIP')}",
        ]
        if "gis_abs_err_m_median" in gis:
            md_lines.extend(
                [
                    f"- sample count: {gis['gis_sample_count']}",
                    f"- median abs error: {gis['gis_abs_err_m_median']:.3f} m",
                    f"- p90 abs error: {gis['gis_abs_err_m_p90']:.3f} m",
                ]
            )
        elif "reason" in gis:
            md_lines.append(f"- reason: {gis['reason']}")
        md_lines.extend(
            [
                "",
                "## Coverage Summary",
                f"- mean valid ratio: {coverage_summary['mean_valid_ratio']:.4f}",
                f"- mean confidence: {coverage_summary['mean_confidence']:.4f}",
                f"- mesh-hit pixels: {coverage_summary['mesh_hit_pixels']}",
                f"- fallback-hit pixels: {coverage_summary['fallback_hit_pixels']}",
                f"- no-hit pixels: {coverage_summary['no_hit_pixels']}",
                "",
                "## Seam Summary",
                f"- median seam diff median: {seam_summary['seam_median_abs_diff_m_median']:.4f} m",
                f"- seam p90 p90: {seam_summary['seam_p90_abs_diff_m_p90']:.4f} m",
                f"- seam valid disagreement mean: {seam_summary['seam_valid_disagreement_ratio_mean']:.4f}",
                "",
                "## Top Flagged Frames",
            ]
        )
        if qc["top_flagged_frames"]:
            for item in qc["top_flagged_frames"]:
                md_lines.append(f"- {item['frame_id']}: {item['flag_reasons']}")
        else:
            md_lines.append("- none")
        if notes_on_skipped_checks:
            md_lines.extend(["", "## Skipped Checks"])
            for item in notes_on_skipped_checks:
                md_lines.append(f"- {item}")

        md_path = ctx.sequence_output_dir / "qc_report.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return {
            "qc_status": qc_status,
            "qc_report_json": str(qc_json),
            "qc_report_md": str(md_path),
            "flagged_frames_csv": str(flagged_path),
            "quicklook_dir": str(quicklook),
            "num_frames_validated": int(len(rows)),
        }
