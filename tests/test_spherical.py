from __future__ import annotations

import numpy as np

from urbangs_depth.spherical import (
    cubemap_face_rays,
    equirect_pixel_to_lonlat,
    equirect_pixel_to_ray,
    face_rotation_face_to_pano,
    generate_equirect_rays,
    lonlat_to_equirect_pixel,
    lonlat_to_unit_ray,
    ray_to_equirect_pixel,
    unit_ray_to_lonlat,
)


def test_spherical_roundtrip_pixels() -> None:
    w, h = 1024, 512
    rng = np.random.default_rng(1)
    u = rng.uniform(0, w - 1, size=2000)
    v = rng.uniform(0, h - 1, size=2000)

    rays = equirect_pixel_to_ray(u, v, width=w, height=h)
    u2, v2 = ray_to_equirect_pixel(rays, width=w, height=h)

    du = np.abs(u2 - u)
    dv = np.abs(v2 - v)
    assert np.percentile(du, 99) < 1e-6
    assert np.percentile(dv, 99) < 1e-6


def test_generate_equirect_rays_are_unit_norm() -> None:
    rays = generate_equirect_rays(height=64, width=128)
    norms = np.linalg.norm(rays, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_center_row_rays_lie_on_horizontal_plane() -> None:
    w, h = 1024, 513
    u = np.linspace(0.0, w - 1.0, num=257, dtype=np.float64)
    v = np.full_like(u, (h - 1) / 2.0)

    rays = equirect_pixel_to_ray(u, v, width=w, height=h)

    assert np.allclose(rays[:, 1], 0.0, atol=1e-9)


def test_seam_wrap_is_correct() -> None:
    w, h = 1024, 512
    lon = np.array([-np.pi, np.pi, 3.0 * np.pi], dtype=np.float64)
    lat = np.zeros_like(lon)

    u, v = lonlat_to_equirect_pixel(lon, lat, width=w, height=h)
    lon2, lat2 = equirect_pixel_to_lonlat(u, v, width=w, height=h)

    assert np.allclose(u, 0.0, atol=1e-9)
    assert np.allclose(v, (h - 1) / 2.0, atol=1e-9)
    assert np.allclose(lon2, -np.pi, atol=1e-9)
    assert np.allclose(lat2, 0.0, atol=1e-9)


def test_zenith_and_nadir_map_correctly() -> None:
    w, h = 1024, 513
    u = np.array([0.0, w / 2.0], dtype=np.float64)
    v = np.array([0.0, h - 1.0], dtype=np.float64)

    lon, lat = equirect_pixel_to_lonlat(u, v, width=w, height=h)
    rays = lonlat_to_unit_ray(lon, lat)
    lon2, lat2 = unit_ray_to_lonlat(rays)
    u2, v2 = lonlat_to_equirect_pixel(lon2, lat2, width=w, height=h)

    assert np.allclose(lat, np.array([0.5 * np.pi, -0.5 * np.pi]), atol=1e-9)
    assert np.allclose(rays[0], np.array([0.0, 1.0, 0.0]), atol=1e-9)
    assert np.allclose(rays[1], np.array([0.0, -1.0, 0.0]), atol=1e-9)
    assert np.allclose(v2, v, atol=1e-9)


def test_cubemap_face_centers_match_world_axes() -> None:
    expected = {
        "front": np.array([0.0, 0.0, 1.0]),
        "right": np.array([1.0, 0.0, 0.0]),
        "back": np.array([0.0, 0.0, -1.0]),
        "left": np.array([-1.0, 0.0, 0.0]),
        "up": np.array([0.0, 1.0, 0.0]),
        "down": np.array([0.0, -1.0, 0.0]),
    }

    for face, axis in expected.items():
        center = cubemap_face_rays(face, 33)[16, 16]
        assert np.allclose(center, axis, atol=1e-9), face


def test_cubemap_face_orientation_matches_world_axis_convention() -> None:
    expected_right = {
        "front": np.array([1.0, 0.0, 0.0]),
        "right": np.array([0.0, 0.0, -1.0]),
        "back": np.array([-1.0, 0.0, 0.0]),
        "left": np.array([0.0, 0.0, 1.0]),
        "up": np.array([1.0, 0.0, 0.0]),
        "down": np.array([1.0, 0.0, 0.0]),
    }
    expected_up = {
        "front": np.array([0.0, 1.0, 0.0]),
        "right": np.array([0.0, 1.0, 0.0]),
        "back": np.array([0.0, 1.0, 0.0]),
        "left": np.array([0.0, 1.0, 0.0]),
        "up": np.array([0.0, 0.0, -1.0]),
        "down": np.array([0.0, 0.0, 1.0]),
    }

    face_size = 33
    c = face_size // 2
    for face in expected_right:
        rays = cubemap_face_rays(face, face_size)
        step_right = rays[c, c + 1] - rays[c, c - 1]
        step_up = rays[c - 1, c] - rays[c + 1, c]
        assert float(step_right @ expected_right[face]) > 0.0, face
        assert float(step_up @ expected_up[face]) > 0.0, face


def test_face_to_pano_rotation_is_inverse_of_pano_to_face() -> None:
    for face in ("front", "right", "back", "left", "up", "down"):
        r_pf = face_rotation_face_to_pano(face)
        center_world = r_pf @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        center_face = r_pf.T @ center_world
        assert np.allclose(center_face, np.array([0.0, 0.0, 1.0]), atol=1e-9), face
