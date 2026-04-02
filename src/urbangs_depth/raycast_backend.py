from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RaycastResult:
    depth_m: np.ndarray
    face_index: np.ndarray


class RaycastBackend(ABC):
    name: str

    @abstractmethod
    def intersect_rays(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        dmin: float,
        dmax: float,
    ) -> RaycastResult:
        raise NotImplementedError


class TrimeshRaycastBackend(RaycastBackend):
    name = "trimesh"

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        import trimesh

        self._mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    def intersect_rays(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        dmin: float,
        dmax: float,
    ) -> RaycastResult:
        locations, idx_ray, idx_tri = self._mesh.ray.intersects_location(
            ray_origins=origins,
            ray_directions=directions,
            multiple_hits=True,
        )
        best_depth = np.full(origins.shape[0], np.inf, dtype=np.float64)
        best_tri = np.full(origins.shape[0], -1, dtype=np.int64)
        if locations.shape[0] == 0:
            return RaycastResult(depth_m=best_depth, face_index=best_tri)

        dist = np.linalg.norm(locations - origins[idx_ray], axis=1)
        valid = np.isfinite(dist) & (dist >= dmin) & (dist <= dmax)
        for ray_idx, tri_idx, depth in zip(idx_ray[valid], idx_tri[valid], dist[valid], strict=True):
            if depth < best_depth[ray_idx]:
                best_depth[ray_idx] = depth
                best_tri[ray_idx] = int(tri_idx)
        return RaycastResult(depth_m=best_depth, face_index=best_tri)


class NumpyTriangleRaycastBackend(RaycastBackend):
    name = "numpy_triangle"

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, face_chunk_size: int = 128) -> None:
        self._vertices = np.asarray(vertices, dtype=np.float64)
        self._faces = np.asarray(faces, dtype=np.int64)
        self._face_chunk_size = int(face_chunk_size)

    def intersect_rays(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        dmin: float,
        dmax: float,
    ) -> RaycastResult:
        face_count = self._faces.shape[0]
        ray_count = directions.shape[0]
        if face_count == 0 or ray_count == 0:
            return RaycastResult(
                depth_m=np.full(ray_count, np.inf, dtype=np.float64),
                face_index=np.full(ray_count, -1, dtype=np.int64),
            )
        if face_count * ray_count > 2_000_000:
            return RaycastResult(
                depth_m=np.full(ray_count, np.inf, dtype=np.float64),
                face_index=np.full(ray_count, -1, dtype=np.int64),
            )

        best_depth = np.full(ray_count, np.inf, dtype=np.float64)
        best_face = np.full(ray_count, -1, dtype=np.int64)
        eps = 1e-9
        dir_arr = np.asarray(directions, dtype=np.float64)
        org_arr = np.asarray(origins, dtype=np.float64)

        for start in range(0, face_count, self._face_chunk_size):
            chunk_faces = self._faces[start : start + self._face_chunk_size]
            v0 = self._vertices[chunk_faces[:, 0]]
            v1 = self._vertices[chunk_faces[:, 1]]
            v2 = self._vertices[chunk_faces[:, 2]]
            e1 = v1 - v0
            e2 = v2 - v0

            pvec = np.cross(dir_arr[:, None, :], e2[None, :, :])
            det = np.einsum("fij,fij->fi", np.broadcast_to(e1[None, :, :], pvec.shape), pvec)
            valid_det = np.abs(det) > eps
            inv_det = np.zeros_like(det)
            inv_det[valid_det] = 1.0 / det[valid_det]

            tvec = org_arr[:, None, :] - v0[None, :, :]
            u = np.einsum("fij,fij->fi", tvec, pvec) * inv_det
            valid_u = (u >= 0.0) & (u <= 1.0)

            qvec = np.cross(tvec, e1[None, :, :])
            v = np.einsum("fij,fij->fi", np.broadcast_to(dir_arr[:, None, :], qvec.shape), qvec) * inv_det
            valid_v = (v >= 0.0) & ((u + v) <= 1.0)

            t = np.einsum("fij,fij->fi", np.broadcast_to(e2[None, :, :], qvec.shape), qvec) * inv_det
            valid_t = (t >= dmin) & (t <= dmax)

            valid = valid_det & valid_u & valid_v & valid_t
            t_valid = np.where(valid, t, np.inf)
            local_face = np.argmin(t_valid, axis=1)
            local_depth = t_valid[np.arange(ray_count), local_face]
            improve = local_depth < best_depth
            best_depth[improve] = local_depth[improve]
            best_face[improve] = start + local_face[improve]

        return RaycastResult(depth_m=best_depth, face_index=best_face)


def build_raycast_backend(
    vertices: np.ndarray,
    faces: np.ndarray,
    preferred: str = "trimesh",
) -> RaycastBackend:
    preferred_name = str(preferred).lower()
    if preferred_name == "trimesh":
        try:
            return TrimeshRaycastBackend(vertices=vertices, faces=faces)
        except Exception:
            return NumpyTriangleRaycastBackend(vertices=vertices, faces=faces)
    return NumpyTriangleRaycastBackend(vertices=vertices, faces=faces)
