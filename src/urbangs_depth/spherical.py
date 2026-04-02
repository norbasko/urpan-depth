from __future__ import annotations

from typing import Iterable

import numpy as np

from urbangs_depth.linalg import rotate_points

FACE_ORDER = ("front", "right", "back", "left", "up", "down")


def wrap_longitude_rad(lon: np.ndarray) -> np.ndarray:
    wrapped = (np.asarray(lon, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi
    return np.where(np.isclose(wrapped, np.pi), -np.pi, wrapped)


def equirect_pixel_to_lonlat(
    u: np.ndarray,
    v: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    uu = np.asarray(u, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    lon = wrap_longitude_rad((2.0 * np.pi * uu / float(width)) - np.pi)
    if height == 1:
        lat = np.zeros_like(vv, dtype=np.float64)
    else:
        lat = np.pi * (0.5 - (vv / float(height - 1)))
        lat = np.clip(lat, -0.5 * np.pi, 0.5 * np.pi)
    return lon, lat


def lonlat_to_unit_ray(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_arr = wrap_longitude_rad(np.asarray(lon, dtype=np.float64))
    lat_arr = np.clip(np.asarray(lat, dtype=np.float64), -0.5 * np.pi, 0.5 * np.pi)
    cos_lat = np.cos(lat_arr)
    x = cos_lat * np.sin(lon_arr)
    y = np.sin(lat_arr)
    z = cos_lat * np.cos(lon_arr)
    return np.stack([x, y, z], axis=-1)


def unit_ray_to_lonlat(ray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    lon = wrap_longitude_rad(np.arctan2(r[..., 0], r[..., 2]))
    lat = np.arcsin(np.clip(r[..., 1], -1.0, 1.0))
    return lon, lat


def lonlat_to_equirect_pixel(
    lon: np.ndarray,
    lat: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    lon_arr = wrap_longitude_rad(np.asarray(lon, dtype=np.float64))
    lat_arr = np.clip(np.asarray(lat, dtype=np.float64), -0.5 * np.pi, 0.5 * np.pi)
    u = np.mod(((lon_arr + np.pi) / (2.0 * np.pi)) * float(width), float(width))
    if height == 1:
        v = np.zeros_like(u, dtype=np.float64)
    else:
        v = (0.5 - (lat_arr / np.pi)) * float(height - 1)
    return u, v


def equirect_pixel_to_ray(u: np.ndarray, v: np.ndarray, width: int, height: int) -> np.ndarray:
    lon, lat = equirect_pixel_to_lonlat(u=u, v=v, width=width, height=height)
    return lonlat_to_unit_ray(lon=lon, lat=lat)


def ray_to_equirect_pixel(ray: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = unit_ray_to_lonlat(ray)
    u, v = lonlat_to_equirect_pixel(lon=lon, lat=lat, width=width, height=height)
    return u, v


def generate_equirect_rays(height: int, width: int) -> np.ndarray:
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    return equirect_pixel_to_ray(uu, vv, width, height)


def _face_basis(face: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if face == "front":
        right, up, forward = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])
    elif face == "right":
        right, up, forward = np.array([0, 0, -1]), np.array([0, 1, 0]), np.array([1, 0, 0])
    elif face == "back":
        right, up, forward = np.array([-1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, -1])
    elif face == "left":
        right, up, forward = np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([-1, 0, 0])
    elif face == "up":
        right, up, forward = np.array([1, 0, 0]), np.array([0, 0, -1]), np.array([0, 1, 0])
    elif face == "down":
        right, up, forward = np.array([1, 0, 0]), np.array([0, 0, 1]), np.array([0, -1, 0])
    else:
        raise ValueError(f"Unknown face: {face}")
    return right.astype(np.float64), up.astype(np.float64), forward.astype(np.float64)


def face_rotation_pano_to_face(face: str) -> np.ndarray:
    right, up, forward = _face_basis(face)
    return np.stack([right, up, forward], axis=0)


def face_rotation_face_to_pano(face: str) -> np.ndarray:
    return face_rotation_pano_to_face(face).T


def cubemap_face_rays(face: str, face_size: int) -> np.ndarray:
    uu, vv = np.meshgrid(np.arange(face_size, dtype=np.float64), np.arange(face_size, dtype=np.float64))
    x = (2.0 * (uu + 0.5) / face_size) - 1.0
    y = 1.0 - (2.0 * (vv + 0.5) / face_size)
    z = np.ones_like(x)
    rays_face = np.stack([x, y, z], axis=-1)
    rays_face = rays_face / np.linalg.norm(rays_face, axis=-1, keepdims=True)

    r_pf = face_rotation_face_to_pano(face)
    rays_pano = rotate_points(rays_face, r_pf)
    rays_pano = rays_pano / np.linalg.norm(rays_pano, axis=-1, keepdims=True)
    return rays_pano


def _sample_bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    u1 = u0 + 1
    v1 = v0 + 1

    # Equirect wraps horizontally, clamps vertically.
    u0w = np.mod(u0, w)
    u1w = np.mod(u1, w)
    v0c = np.clip(v0, 0, h - 1)
    v1c = np.clip(v1, 0, h - 1)

    du = (u - u0).astype(np.float64)
    dv = (v - v0).astype(np.float64)

    c00 = image[v0c, u0w]
    c10 = image[v0c, u1w]
    c01 = image[v1c, u0w]
    c11 = image[v1c, u1w]

    c0 = c00 * (1.0 - du)[..., None] + c10 * du[..., None]
    c1 = c01 * (1.0 - du)[..., None] + c11 * du[..., None]
    return c0 * (1.0 - dv)[..., None] + c1 * dv[..., None]


def equirect_to_cubemap(image: np.ndarray, face_size: int, faces: Iterable[str] = FACE_ORDER) -> dict[str, np.ndarray]:
    h, w = image.shape[:2]
    out: dict[str, np.ndarray] = {}
    for face in faces:
        rays = cubemap_face_rays(face, face_size)
        u, v = ray_to_equirect_pixel(rays, width=w, height=h)
        sampled = _sample_bilinear(image.astype(np.float32), u, v)
        out[face] = np.clip(sampled, 0, 255).astype(np.uint8)
    return out
