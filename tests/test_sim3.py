from __future__ import annotations

import numpy as np

from urbangs_depth.linalg import rotate_points
from urbangs_depth.rotations import qvec_to_rotmat, rotmat_to_qvec
from urbangs_depth.sim3 import estimate_sim3_robust, estimate_sim3_umeyama


def test_sim3_umeyama_recovers_known_transform() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(200, 3))

    q = np.array([0.9659258, 0.0, 0.2588190, 0.0], dtype=np.float64)
    r = qvec_to_rotmat(q)
    s = 3.2
    t = np.array([10.0, -5.0, 2.0], dtype=np.float64)
    dst = s * rotate_points(src, r) + t[None, :]

    sim3 = estimate_sim3_umeyama(src, dst)
    pred = sim3.apply(src)

    assert abs(sim3.scale - s) < 1e-6
    assert np.allclose(sim3.rotation, r, atol=1e-6)
    assert np.allclose(sim3.translation, t, atol=1e-6)
    assert np.allclose(pred, dst, atol=1e-6)


def test_rotation_roundtrip_qvec_rotmat() -> None:
    q = np.array([0.8660254, 0.2886751, 0.2886751, 0.2886751], dtype=np.float64)
    r = qvec_to_rotmat(q)
    q2 = rotmat_to_qvec(r)
    assert np.allclose(np.abs(np.dot(q / np.linalg.norm(q), q2)), 1.0, atol=1e-6)


def test_sim3_robust_rejects_outlier_correspondences() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(size=(120, 3))

    q = np.array([0.9659258, 0.0, 0.2588190, 0.0], dtype=np.float64)
    r = qvec_to_rotmat(q)
    s = 2.5
    t = np.array([4.0, -3.0, 1.0], dtype=np.float64)
    dst = s * rotate_points(src, r) + t[None, :]
    dst[:8] += np.array([50.0, -40.0, 30.0], dtype=np.float64)

    robust = estimate_sim3_robust(
        src,
        dst,
        ransac_inlier_threshold_m=2.0,
        ransac_trials=512,
        huber_delta_m=2.0,
    )

    assert abs(robust.sim3.scale - s) < 1e-2
    assert np.allclose(robust.sim3.rotation, r, atol=1e-2)
    assert np.allclose(robust.sim3.translation, t, atol=1e-2)
    assert int(robust.inlier_mask.sum()) >= 110
