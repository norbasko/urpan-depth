from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from urbangs_depth.depth_bundle import load_depth_bundle, save_depth_bundle
from urbangs_depth.linalg import rotate_points
from urbangs_depth.pointcloud import read_ply, read_ply_vertices
from urbangs_depth.raycast_backend import (
    NumpyTriangleRaycastBackend,
    RaycastBackend,
    build_raycast_backend,
)
from urbangs_depth.rotations import qvec_to_rotmat
from urbangs_depth.spherical import equirect_pixel_to_ray
from urbangs_depth.stages.base import Stage, StageContext
from urbangs_depth.utils import read_json


RENDER_VERSION = "stage7.depth_bundle.v1"


@dataclass(slots=True)
class PointCloudRender:
    depth_range_m: np.ndarray
    valid_mask: np.ndarray
    support_count: np.ndarray
    depth_dispersion_rel: np.ndarray
    incidence_score: np.ndarray


def _colorize_scalar(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros((*values.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return out
    vv = np.asarray(values, dtype=np.float32)
    finite = valid & np.isfinite(vv)
    lo = float(np.percentile(vv[finite], 5.0))
    hi = float(np.percentile(vv[finite], 95.0))
    hi = max(hi, lo + 1e-6)
    x = np.zeros_like(vv, dtype=np.float32)
    x[finite] = np.clip((vv[finite] - lo) / (hi - lo), 0.0, 1.0)
    out[..., 0] = np.round(255.0 * np.clip(1.5 * x - 0.5, 0.0, 1.0)).astype(np.uint8)
    out[..., 1] = np.round(255.0 * np.clip(1.0 - np.abs(2.0 * x - 1.0), 0.0, 1.0)).astype(np.uint8)
    out[..., 2] = np.round(255.0 * np.clip(1.5 * (1.0 - x) - 0.5, 0.0, 1.0)).astype(np.uint8)
    out[~valid] = 0
    return out


def _write_overlay_quicklook(
    image_path: Path,
    depth: np.ndarray,
    valid_mask: np.ndarray,
    confidence: np.ndarray,
    hit_type: np.ndarray,
    out_prefix: Path,
) -> None:
    rgb = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    valid = (valid_mask > 0) & np.isfinite(depth)
    depth_color = _colorize_scalar(depth, valid)
    overlay = rgb.copy()
    overlay[valid] = np.round(0.45 * rgb[valid] + 0.55 * depth_color[valid]).astype(np.uint8)
    Image.fromarray(overlay).save(out_prefix.with_name(out_prefix.name + "_rgb_depth.png"))

    conf_color = _colorize_scalar(confidence, valid)
    Image.fromarray(conf_color).save(out_prefix.with_name(out_prefix.name + "_confidence.png"))

    seam_arr = np.zeros((depth.shape[0], 80, 3), dtype=np.uint8)
    left = _colorize_scalar(depth[:, :1], (valid_mask[:, :1] > 0) & np.isfinite(depth[:, :1]))
    right = _colorize_scalar(depth[:, -1:], (valid_mask[:, -1:] > 0) & np.isfinite(depth[:, -1:]))
    seam_arr[:, :40] = np.repeat(left, 40, axis=1)
    seam_arr[:, 40:] = np.repeat(right, 40, axis=1)
    seam_img = Image.fromarray(seam_arr)
    draw = ImageDraw.Draw(seam_img)
    draw.line([(40, 0), (40, depth.shape[0] - 1)], fill=(255, 255, 255), width=1)
    seam_img.save(out_prefix.with_name(out_prefix.name + "_seam.png"))

    hit_vis = np.zeros((*hit_type.shape, 3), dtype=np.uint8)
    hit_vis[hit_type == 1] = np.array([46, 204, 113], dtype=np.uint8)
    hit_vis[hit_type == 2] = np.array([241, 196, 15], dtype=np.uint8)
    Image.fromarray(hit_vis).save(out_prefix.with_name(out_prefix.name + "_hit_type.png"))


def _seam_metrics(depth: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float, float]:
    left_valid = (valid_mask[:, 0] > 0) & np.isfinite(depth[:, 0])
    right_valid = (valid_mask[:, -1] > 0) & np.isfinite(depth[:, -1])
    both = left_valid & right_valid
    if np.any(both):
        diffs = np.abs(depth[both, 0] - depth[both, -1])
        seam_median_abs_diff = float(np.median(diffs))
        seam_p90_abs_diff = float(np.percentile(diffs, 90.0))
    else:
        seam_median_abs_diff = float("nan")
        seam_p90_abs_diff = float("nan")
    seam_valid_disagreement = float(np.mean(left_valid != right_valid))
    return seam_median_abs_diff, seam_p90_abs_diff, seam_valid_disagreement


def _row_chunk_rays(width: int, height: int, row_start: int, row_end: int) -> np.ndarray:
    uu, vv = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(row_start, row_end, dtype=np.float64),
    )
    return equirect_pixel_to_ray(uu.reshape(-1), vv.reshape(-1), width=width, height=height)


def _mesh_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if faces.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    good = norm[:, 0] > 1e-9
    out = np.zeros_like(normal)
    out[good] = normal[good] / norm[good]
    return out


def _write_exr(path: Path, array: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.asarray(array, dtype=np.float32)
    ok = bool(cv2.imwrite(str(path), payload))
    if not ok:
        raise RuntimeError(f"Failed to write EXR file: {path}")


def _load_point_scalar(path_str: str | None) -> np.ndarray | None:
    if not path_str:
        return None
    path = Path(str(path_str))
    if not path.exists():
        return None
    return np.load(path).astype(np.float32).reshape(-1)


def _pointcloud_render(
    points_world: np.ndarray,
    center_world: np.ndarray,
    r_world_to_cam: np.ndarray,
    width: int,
    height: int,
    dmin: float,
    dmax: float,
    point_support: np.ndarray | None = None,
) -> PointCloudRender:
    vec_w = points_world - center_world[None, :]
    dist = np.linalg.norm(vec_w, axis=1)
    keep = np.isfinite(dist) & (dist >= dmin) & (dist <= dmax)

    vec_w = vec_w[keep]
    dist = dist[keep]
    if point_support is not None:
        support = np.asarray(point_support, dtype=np.float32).reshape(-1)[keep]
    else:
        support = None

    if vec_w.size == 0:
        empty = np.full((height, width), np.nan, dtype=np.float32)
        zeros = np.zeros((height, width), dtype=np.float32)
        return PointCloudRender(
            depth_range_m=empty,
            valid_mask=np.zeros((height, width), dtype=np.uint8),
            support_count=zeros,
            depth_dispersion_rel=zeros,
            incidence_score=zeros,
        )

    vec_c = rotate_points(vec_w, r_world_to_cam)
    rays_c = vec_c / np.maximum(np.linalg.norm(vec_c, axis=1, keepdims=True), 1e-9)

    lon = np.arctan2(rays_c[:, 0], rays_c[:, 2])
    lat = np.arcsin(np.clip(rays_c[:, 1], -1.0, 1.0))
    u = np.mod(((lon + np.pi) / (2.0 * np.pi)) * float(width), float(width))
    v = (0.5 - (lat / np.pi)) * float(height - 1)
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)

    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui = ui[inside]
    vi = vi[inside]
    dist = dist[inside]
    support = support[inside] if support is not None else None

    if dist.size == 0:
        empty = np.full((height, width), np.nan, dtype=np.float32)
        zeros = np.zeros((height, width), dtype=np.float32)
        return PointCloudRender(
            depth_range_m=empty,
            valid_mask=np.zeros((height, width), dtype=np.uint8),
            support_count=zeros,
            depth_dispersion_rel=zeros,
            incidence_score=zeros,
        )

    idx = vi * width + ui
    order = np.lexsort((dist, idx))
    idx_sorted = idx[order]
    dist_sorted = dist[order]
    unique_idx, first_pos = np.unique(idx_sorted, return_index=True)

    depth_flat = np.full(height * width, np.nan, dtype=np.float32)
    support_flat = np.zeros(height * width, dtype=np.float32)
    dispersion_flat = np.zeros(height * width, dtype=np.float32)
    incidence_flat = np.zeros(height * width, dtype=np.float32)

    nearest_depth = dist_sorted[first_pos].astype(np.float32)
    depth_flat[unique_idx] = nearest_depth

    counts = np.bincount(idx, minlength=height * width).astype(np.float32)
    sum_depth = np.bincount(idx, weights=dist, minlength=height * width).astype(np.float32)
    sum_sq_depth = np.bincount(idx, weights=dist * dist, minlength=height * width).astype(np.float32)
    mean_depth = np.divide(sum_depth, np.maximum(counts, 1.0))
    var_depth = np.maximum(sum_sq_depth / np.maximum(counts, 1.0) - mean_depth * mean_depth, 0.0)
    dispersion = np.sqrt(var_depth) / np.maximum(mean_depth, 1e-6)
    dispersion_flat[unique_idx] = dispersion[unique_idx].astype(np.float32)

    if support is not None:
        support_sorted = support[order]
        support_flat[unique_idx] = support_sorted[first_pos]
    else:
        support_flat[unique_idx] = counts[unique_idx]
    incidence_flat[unique_idx] = 0.7

    valid = np.isfinite(depth_flat)
    return PointCloudRender(
        depth_range_m=depth_flat.reshape(height, width),
        valid_mask=valid.reshape(height, width).astype(np.uint8),
        support_count=support_flat.reshape(height, width),
        depth_dispersion_rel=dispersion_flat.reshape(height, width),
        incidence_score=incidence_flat.reshape(height, width),
    )


def _raycast_pointcloud(
    points_world: np.ndarray,
    center_world: np.ndarray,
    r_world_to_cam: np.ndarray,
    width: int,
    height: int,
    dmin: float,
    dmax: float,
    point_confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    render = _pointcloud_render(
        points_world=points_world,
        center_world=center_world,
        r_world_to_cam=r_world_to_cam,
        width=width,
        height=height,
        dmin=dmin,
        dmax=dmax,
        point_support=point_confidence,
    )
    conf = np.clip(render.support_count / np.maximum(np.nanmax(render.support_count), 1.0), 0.0, 1.0).astype(np.float32)
    return render.depth_range_m, (render.valid_mask * 255).astype(np.uint8), conf


def _raycast_mesh_numpy(
    vertices: np.ndarray,
    faces: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    dmin: float,
    dmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    backend = NumpyTriangleRaycastBackend(vertices=vertices, faces=faces)
    result = backend.intersect_rays(origins=origins, directions=directions, dmin=dmin, dmax=dmax)
    return result.depth_m, result.face_index


class RaycastStage(Stage):
    stage_id = 7
    name = "raycast"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest_path = ctx.stage_output_dir(2) / "manifest_enu.csv"
        poses_path = ctx.stage_output_dir(5) / "poses_metric.csv"
        dense_meta_path = ctx.stage_output_dir(6) / "dense_meta.json"
        if not (manifest_path.exists() and poses_path.exists() and dense_meta_path.exists()):
            raise FileNotFoundError("Required inputs missing; run stages 2, 5, 6 first")

        manifest = pd.read_csv(manifest_path)
        poses = pd.read_csv(poses_path)
        dense_meta = read_json(dense_meta_path)

        cloud = read_ply_vertices(Path(str(dense_meta["fused_metric_ply"])))
        points = cloud.vertices.astype(np.float64)
        point_support = _load_point_scalar(dense_meta.get("fused_metric_point_support_npy"))
        point_confidence = _load_point_scalar(dense_meta.get("fused_metric_point_confidence_npy"))
        if point_support is None and point_confidence is not None:
            point_support = point_confidence * float(ctx.config.confidence_support_count_scale)

        mesh_vertices = np.zeros((0, 3), dtype=np.float64)
        mesh_faces = np.zeros((0, 3), dtype=np.int64)
        mesh_face_conf = None
        mesh_face_support = None
        mesh_backend: RaycastBackend | None = None
        mesh_face_normals = np.zeros((0, 3), dtype=np.float64)

        mesh_path_str = str(dense_meta.get("preferred_mesh_ply") or "")
        if mesh_path_str:
            mesh_path = Path(mesh_path_str)
            if mesh_path.exists():
                mesh = read_ply(mesh_path)
                if mesh.faces is not None and mesh.faces.shape[0] > 0:
                    mesh_vertices = mesh.vertices.astype(np.float64)
                    mesh_faces = mesh.faces.astype(np.int64)
                    mesh_backend = build_raycast_backend(
                        vertices=mesh_vertices,
                        faces=mesh_faces,
                        preferred=ctx.config.raycast_backend,
                    )
                    mesh_face_normals = _mesh_face_normals(mesh_vertices, mesh_faces)
                    face_conf_path = str(dense_meta.get("preferred_mesh_face_confidence_npy") or "")
                    if face_conf_path and Path(face_conf_path).exists():
                        mesh_face_conf = np.load(face_conf_path).astype(np.float32).reshape(-1)
                    elif mesh.face_confidence is not None:
                        mesh_face_conf = mesh.face_confidence.astype(np.float32).reshape(-1)
                    if mesh.vertex_support is not None and mesh_faces.shape[0] > 0:
                        mesh_face_support = mesh.vertex_support[mesh_faces].mean(axis=1).astype(np.float32)
                    elif mesh_face_conf is not None:
                        mesh_face_support = (
                            np.clip(mesh_face_conf, 0.0, 1.0) * float(ctx.config.confidence_support_count_scale)
                        ).astype(np.float32)

        if points.shape[0] == 0 and mesh_backend is None:
            raise RuntimeError("No readable mesh and no readable point cloud are available for Stage 7")

        merged = manifest.merge(poses, on="frame_id", how="inner")
        if merged.empty:
            raise RuntimeError("No frames have both manifest entries and metric poses")

        sequence_root = ctx.sequence_output_dir
        bundle_dir = sequence_root / "depth_bundle"
        quicklook_dir = sequence_root / "quicklooks" / "stage7"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        quicklook_dir.mkdir(parents=True, exist_ok=True)
        depth_exr_dir = sequence_root / "depth_exr"
        conf_exr_dir = sequence_root / "confidence_exr"
        mask_png_dir = sequence_root / "mask_png"
        if ctx.config.raycast_write_depth_exr:
            depth_exr_dir.mkdir(parents=True, exist_ok=True)
        if ctx.config.raycast_write_confidence_exr:
            conf_exr_dir.mkdir(parents=True, exist_ok=True)
        if ctx.config.raycast_write_mask_png:
            mask_png_dir.mkdir(parents=True, exist_ok=True)

        index_path = sequence_root / "depth_index.csv"

        rows: list[dict[str, object]] = []
        rendered = 0
        skipped = 0

        for idx, row in enumerate(tqdm(list(merged.itertuples(index=False)), desc="Raycasting")):
            frame_id = str(row.frame_id)
            width = int(row.width)
            height = int(row.height)
            timestamp = float(getattr(row, "timestamp_s", getattr(row, "frame_timestamp_s", float("nan"))))
            image_path = ctx.sequence_dir / str(row.image_path)

            bundle_path = bundle_dir / f"{frame_id}.depth_bundle.npz"
            if bundle_path.exists():
                arrays = load_depth_bundle(bundle_path)
                depth = arrays["depth_range_m"].astype(np.float32)
                valid_mask = arrays["valid_mask"].astype(np.uint8)
                confidence = arrays["confidence"].astype(np.float32)
                hit_type = arrays["hit_type"].astype(np.uint8)
                support_count = arrays.get("support_count", np.zeros((height, width), dtype=np.float32)).astype(np.float32)
                reproj_err_px = arrays.get("reproj_err_px", np.zeros((height, width), dtype=np.float32)).astype(np.float32)
                depth_dispersion_rel = arrays.get(
                    "depth_dispersion_rel",
                    np.zeros((height, width), dtype=np.float32),
                ).astype(np.float32)
                incidence_score = arrays.get(
                    "incidence_score",
                    np.zeros((height, width), dtype=np.float32),
                ).astype(np.float32)
                skipped += 1
            else:
                if not image_path.exists():
                    raise FileNotFoundError(f"Input panorama is missing: {image_path}")
                try:
                    with Image.open(image_path) as probe:
                        probe_width, probe_height = probe.size
                except Exception as exc:  # pragma: no cover - PIL failure is environment/data specific
                    raise RuntimeError(f"Input panorama is unreadable: {image_path}") from exc
                if probe_width != width or probe_height != height:
                    raise RuntimeError(
                        f"Manifest dimensions {width}x{height} do not match input image {probe_width}x{probe_height} "
                        f"for frame {frame_id}"
                    )

                q = np.array([row.qw, row.qx, row.qy, row.qz], dtype=np.float64)
                r_wc = qvec_to_rotmat(q)
                r_cw = r_wc.T
                c_w = np.array([row.cx, row.cy, row.cz], dtype=np.float64)

                depth = np.full((height, width), np.nan, dtype=np.float32)
                valid_mask = np.zeros((height, width), dtype=np.uint8)
                confidence = np.zeros((height, width), dtype=np.float32)
                hit_type = np.zeros((height, width), dtype=np.uint8)
                support_count = np.zeros((height, width), dtype=np.float32)
                reproj_err_px = np.zeros((height, width), dtype=np.float32)
                depth_dispersion_rel = np.zeros((height, width), dtype=np.float32)
                incidence_score = np.zeros((height, width), dtype=np.float32)

                if mesh_backend is not None:
                    for row_start in range(0, height, ctx.config.raycast_chunk_rows):
                        row_end = min(height, row_start + ctx.config.raycast_chunk_rows)
                        rays_cam = _row_chunk_rays(width=width, height=height, row_start=row_start, row_end=row_end)
                        rays_world = rotate_points(rays_cam, r_cw)
                        rays_world = rays_world / np.maximum(np.linalg.norm(rays_world, axis=1, keepdims=True), 1e-9)
                        origins = np.repeat(c_w[None, :], rays_world.shape[0], axis=0)

                        mesh_result = mesh_backend.intersect_rays(
                            origins=origins,
                            directions=rays_world,
                            dmin=ctx.config.raycast_depth_min_m,
                            dmax=ctx.config.raycast_depth_max_m,
                        )
                        valid_chunk = np.isfinite(mesh_result.depth_m) & (mesh_result.face_index >= 0)
                        h_chunk = row_end - row_start
                        valid_view = valid_chunk.reshape(h_chunk, width)
                        depth_view = mesh_result.depth_m.reshape(h_chunk, width).astype(np.float32)
                        tri_view = mesh_result.face_index.reshape(h_chunk, width)

                        depth_slice = depth[row_start:row_end].copy()
                        depth_slice[valid_view] = depth_view[valid_view]
                        depth[row_start:row_end] = depth_slice

                        hit_slice = hit_type[row_start:row_end].copy()
                        hit_slice[valid_view] = 1
                        hit_type[row_start:row_end] = hit_slice

                        support_slice = support_count[row_start:row_end].copy()
                        if mesh_face_support is not None and mesh_face_support.shape[0] > 0:
                            tri_support = np.zeros(tri_view.shape, dtype=np.float32)
                            good_tri = tri_view >= 0
                            tri_support[good_tri] = mesh_face_support[
                                np.clip(tri_view[good_tri], 0, mesh_face_support.shape[0] - 1)
                            ]
                            support_slice[valid_view] = tri_support[valid_view]
                        else:
                            support_slice[valid_view] = float(ctx.config.confidence_support_count_scale)
                        support_count[row_start:row_end] = support_slice

                        incidence_slice = incidence_score[row_start:row_end].copy()
                        if mesh_face_normals.shape[0] > 0:
                            tri_incidence = np.zeros(tri_view.shape, dtype=np.float32)
                            good_tri = tri_view >= 0
                            if np.any(good_tri):
                                normals = mesh_face_normals[np.clip(tri_view[good_tri], 0, mesh_face_normals.shape[0] - 1)]
                                dirs = rays_world[good_tri.reshape(-1)].reshape(-1, 3)
                                tri_incidence[good_tri] = np.clip(np.abs(np.sum(normals * (-dirs), axis=1)), 0.0, 1.0)
                            incidence_slice[valid_view] = tri_incidence[valid_view]
                        else:
                            incidence_slice[valid_view] = 1.0
                        incidence_score[row_start:row_end] = incidence_slice

                pc_render = _pointcloud_render(
                    points_world=points,
                    center_world=c_w,
                    r_world_to_cam=r_wc,
                    width=width,
                    height=height,
                    dmin=ctx.config.raycast_depth_min_m,
                    dmax=ctx.config.raycast_depth_max_m,
                    point_support=point_support,
                )
                fallback = (hit_type == 0) & (pc_render.valid_mask > 0) & np.isfinite(pc_render.depth_range_m)
                depth[fallback] = pc_render.depth_range_m[fallback]
                hit_type[fallback] = 2
                support_count[fallback] = pc_render.support_count[fallback]
                depth_dispersion_rel[fallback] = pc_render.depth_dispersion_rel[fallback]
                incidence_score[fallback] = pc_render.incidence_score[fallback]

                valid_mask = (hit_type > 0).astype(np.uint8)
                support_term = np.clip(
                    support_count / float(ctx.config.confidence_support_count_scale),
                    0.0,
                    1.0,
                )
                reproj_term = np.exp(
                    -reproj_err_px / float(ctx.config.confidence_reproj_err_px_scale)
                ).astype(np.float32)
                dispersion_term = np.exp(
                    -depth_dispersion_rel / float(ctx.config.confidence_depth_dispersion_rel_scale)
                ).astype(np.float32)
                backend_weight = np.zeros((height, width), dtype=np.float32)
                backend_weight[hit_type == 1] = float(ctx.config.confidence_mesh_backend_weight)
                backend_weight[hit_type == 2] = float(ctx.config.confidence_fallback_backend_weight)
                confidence = (
                    valid_mask.astype(np.float32)
                    * support_term.astype(np.float32)
                    * reproj_term
                    * dispersion_term
                    * backend_weight
                ).astype(np.float32)
                confidence = np.clip(confidence, 0.0, 1.0)

                save_depth_bundle(
                    bundle_path,
                    depth_range_m=depth,
                    valid_mask=valid_mask,
                    confidence=confidence,
                    hit_type=hit_type,
                    support_count=support_count,
                    reproj_err_px=reproj_err_px,
                    depth_dispersion_rel=depth_dispersion_rel,
                    incidence_score=incidence_score,
                )
                rendered += 1

            if depth.shape != (height, width):
                raise RuntimeError(
                    f"Rendered output dimensions {depth.shape[1]}x{depth.shape[0]} do not match "
                    f"input panorama dimensions {width}x{height} for frame {frame_id}"
                )

            if ctx.config.raycast_write_depth_exr:
                _write_exr(depth_exr_dir / f"{frame_id}.depth_range_m.exr", depth)
            if ctx.config.raycast_write_confidence_exr:
                _write_exr(conf_exr_dir / f"{frame_id}.confidence.exr", confidence)
            if ctx.config.raycast_write_mask_png:
                Image.fromarray((valid_mask * 255).astype(np.uint8)).save(mask_png_dir / f"{frame_id}.valid_mask.png")

            valid = (valid_mask > 0) & np.isfinite(depth)
            mean_conf = float(np.mean(confidence[valid])) if np.any(valid) else 0.0
            seam_median_abs_diff, seam_p90_abs_diff, seam_valid_disagreement = _seam_metrics(depth, valid_mask)
            mesh_hit_ratio = float(np.mean(hit_type == 1))
            fallback_hit_ratio = float(np.mean(hit_type == 2))
            no_hit_ratio = float(np.mean(hit_type == 0))
            render_backend = mesh_backend.name if mesh_hit_ratio > 0.0 and mesh_backend is not None else "pointcloud_zbuffer"

            if idx < ctx.config.max_quicklook_frames and image_path.exists():
                _write_overlay_quicklook(
                    image_path=image_path,
                    depth=depth,
                    valid_mask=valid_mask,
                    confidence=confidence,
                    hit_type=hit_type,
                    out_prefix=quicklook_dir / frame_id,
                )

            rows.append(
                {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "pose_id": frame_id,
                    "height": height,
                    "width": width,
                    "bundle_path": str(bundle_path),
                    "valid_ratio": float(np.mean(valid)),
                    "mean_confidence": mean_conf,
                    "mesh_hit_ratio": mesh_hit_ratio,
                    "fallback_hit_ratio": fallback_hit_ratio,
                    "no_hit_ratio": no_hit_ratio,
                    "seam_median_abs_diff_m": seam_median_abs_diff,
                    "seam_p90_abs_diff_m": seam_p90_abs_diff,
                    "seam_valid_disagreement_ratio": seam_valid_disagreement,
                    "render_backend": render_backend,
                    "render_version": RENDER_VERSION,
                }
            )

        index_df = pd.DataFrame.from_records(rows)
        index_df.to_csv(index_path, index=False)

        meta_path = self.output_dir(ctx) / "render_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "render_version": RENDER_VERSION,
                    "bundle_dir": str(bundle_dir),
                    "depth_index_csv": str(index_path),
                    "quicklook_dir": str(quicklook_dir),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return {
            "depth_index_csv": str(index_path),
            "depth_bundle_dir": str(bundle_dir),
            "quicklook_dir": str(quicklook_dir),
            "render_meta_json": str(meta_path),
            "num_frames_total": int(len(rows)),
            "num_frames_rendered": int(rendered),
            "num_frames_skipped": int(skipped),
        }
