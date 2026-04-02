from __future__ import annotations

import numpy as np

from urbangs_depth.stages.stage7_raycast import _raycast_pointcloud


def test_raycast_selects_nearest_point_for_pixel() -> None:
    points = np.array(
        [
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float64,
    )
    center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    r_wc = np.eye(3, dtype=np.float64)

    depth, mask, conf = _raycast_pointcloud(
        points_world=points,
        center_world=center,
        r_world_to_cam=r_wc,
        width=8,
        height=4,
        dmin=0.1,
        dmax=100.0,
    )

    valid = np.where(mask > 0)
    assert valid[0].size >= 1

    center_v, center_u = 2, 4
    assert np.isfinite(depth[center_v, center_u])
    assert abs(float(depth[center_v, center_u]) - 5.0) < 1e-6
    assert conf[center_v, center_u] > 0.0


def test_raycast_handles_empty_visibility() -> None:
    points = np.array([[0.0, 0.0, 0.1]], dtype=np.float64)
    center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    r_wc = np.eye(3, dtype=np.float64)

    depth, mask, conf = _raycast_pointcloud(
        points_world=points,
        center_world=center,
        r_world_to_cam=r_wc,
        width=8,
        height=4,
        dmin=1.0,
        dmax=100.0,
    )

    assert not np.any(mask > 0)
    assert np.all(~np.isfinite(depth))
    assert np.all(conf == 0.0)
