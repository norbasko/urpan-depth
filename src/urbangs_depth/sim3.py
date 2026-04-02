from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from urbangs_depth.linalg import left_multiply, matmul33, rotate_points


@dataclass(slots=True)
class Sim3:
    scale: float
    rotation: np.ndarray  # 3x3
    translation: np.ndarray  # 3

    def apply(self, points: np.ndarray) -> np.ndarray:
        return (self.scale * rotate_points(points, self.rotation)) + self.translation[None, :]


@dataclass(slots=True)
class RobustSim3Result:
    sim3: Sim3
    inlier_mask: np.ndarray
    residuals: np.ndarray


def sim3_residuals(sim3: Sim3, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    pred = sim3.apply(src)
    return np.linalg.norm(pred - dst, axis=1)


def estimate_sim3_umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> Sim3:
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must be Nx3 arrays with equal shape")
    n = src.shape[0]
    if n < 3:
        raise ValueError("At least 3 correspondences are required")

    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_arr.shape[0] != n:
            raise ValueError("weights must have one entry per correspondence")
        if np.any(w_arr < 0.0):
            raise ValueError("weights must be non-negative")
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = w_arr / w_sum

    mu_src = np.einsum("n,ni->i", w, src)
    mu_dst = np.einsum("n,ni->i", w, dst)

    src_centered = src - mu_src[None, :]
    dst_centered = dst - mu_dst[None, :]

    cov = np.einsum("n,ni,nj->ij", w, dst_centered, src_centered)
    u, d, vt = np.linalg.svd(cov)

    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[-1, -1] = -1.0

    rot = matmul33(matmul33(u, s), vt)

    src_var = float(np.einsum("n,ni,ni->", w, src_centered, src_centered))
    if src_var <= 0:
        raise ValueError("Degenerate source configuration")

    scale = float(np.sum(d * np.diag(s)) / src_var)
    trans = mu_dst - scale * left_multiply(rot, mu_src)

    return Sim3(scale=scale, rotation=rot, translation=trans)


def estimate_sim3_robust(
    src: np.ndarray,
    dst: np.ndarray,
    ransac_inlier_threshold_m: float = 5.0,
    ransac_trials: int = 256,
    huber_delta_m: float = 5.0,
    refine_iters: int = 5,
    rng_seed: int = 0,
) -> RobustSim3Result:
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must be Nx3 arrays with equal shape")
    if src.shape[0] < 3:
        raise ValueError("At least 3 correspondences are required")
    if ransac_inlier_threshold_m <= 0.0:
        raise ValueError("ransac_inlier_threshold_m must be > 0")
    if huber_delta_m <= 0.0:
        raise ValueError("huber_delta_m must be > 0")

    n = src.shape[0]
    rng = np.random.default_rng(rng_seed)
    best_inliers: np.ndarray | None = None
    best_count = -1
    best_median = np.inf

    if n == 3 or ransac_trials == 0:
        best_inliers = np.ones(n, dtype=bool)
    else:
        for _ in range(ransac_trials):
            sample_idx = rng.choice(n, size=3, replace=False)
            try:
                candidate = estimate_sim3_umeyama(src[sample_idx], dst[sample_idx])
            except ValueError:
                continue
            residuals = sim3_residuals(candidate, src, dst)
            inliers = residuals <= ransac_inlier_threshold_m
            count = int(inliers.sum())
            if count < 3:
                continue
            median = float(np.median(residuals[inliers]))
            if count > best_count or (count == best_count and median < best_median):
                best_inliers = inliers
                best_count = count
                best_median = median

    if best_inliers is None or int(best_inliers.sum()) < 3:
        best_inliers = np.ones(n, dtype=bool)

    sim3 = estimate_sim3_umeyama(src[best_inliers], dst[best_inliers])
    for _ in range(refine_iters):
        residuals_in = sim3_residuals(sim3, src[best_inliers], dst[best_inliers])
        weights = np.where(
            residuals_in <= huber_delta_m,
            1.0,
            huber_delta_m / np.maximum(residuals_in, 1e-9),
        )
        sim3 = estimate_sim3_umeyama(src[best_inliers], dst[best_inliers], weights=weights)

    residuals = sim3_residuals(sim3, src, dst)
    inlier_mask = residuals <= ransac_inlier_threshold_m
    if int(inlier_mask.sum()) >= 3 and not np.array_equal(inlier_mask, best_inliers):
        sim3 = estimate_sim3_umeyama(src[inlier_mask], dst[inlier_mask])
        for _ in range(refine_iters):
            residuals_in = sim3_residuals(sim3, src[inlier_mask], dst[inlier_mask])
            weights = np.where(
                residuals_in <= huber_delta_m,
                1.0,
                huber_delta_m / np.maximum(residuals_in, 1e-9),
            )
            sim3 = estimate_sim3_umeyama(src[inlier_mask], dst[inlier_mask], weights=weights)
        residuals = sim3_residuals(sim3, src, dst)
        inlier_mask = residuals <= ransac_inlier_threshold_m

    return RobustSim3Result(sim3=sim3, inlier_mask=inlier_mask, residuals=residuals)


def compose_world_to_cam(center_world: np.ndarray, rot_cam_world: np.ndarray) -> np.ndarray:
    """Return world->camera extrinsic matrix [R|t] with x_cam = R x_world + t."""
    t = -left_multiply(rot_cam_world, center_world)
    return np.hstack([rot_cam_world, t.reshape(3, 1)])
