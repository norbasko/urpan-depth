from __future__ import annotations

import numpy as np


def rotate_points(points: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Apply column-vector rotation equivalent to rot @ p for (..., 3) points."""
    p = np.asarray(points, dtype=np.float64)
    r = np.asarray(rot, dtype=np.float64)
    x = p[..., 0]
    y = p[..., 1]
    z = p[..., 2]
    return np.stack(
        [
            r[0, 0] * x + r[0, 1] * y + r[0, 2] * z,
            r[1, 0] * x + r[1, 1] * y + r[1, 2] * z,
            r[2, 0] * x + r[2, 1] * y + r[2, 2] * z,
        ],
        axis=-1,
    )


def left_multiply(rot: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Apply rot @ vec for vec shape (3,) without BLAS matmul."""
    r = np.asarray(rot, dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    return np.array(
        [
            r[0, 0] * v[0] + r[0, 1] * v[1] + r[0, 2] * v[2],
            r[1, 0] * v[0] + r[1, 1] * v[1] + r[1, 2] * v[2],
            r[2, 0] * v[0] + r[2, 1] * v[1] + r[2, 2] * v[2],
        ],
        dtype=np.float64,
    )


def matmul33(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ik,kj->ij", np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
