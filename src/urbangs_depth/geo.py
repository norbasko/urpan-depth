from __future__ import annotations

import numpy as np

# WGS84 ellipsoid constants.
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * cos_lon
    y = (n + alt_m) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.stack([x, y, z], axis=-1)


def ecef_to_enu(
    ecef: np.ndarray,
    ref_lat_deg: float,
    ref_lon_deg: float,
    ref_ecef: np.ndarray,
) -> np.ndarray:
    lat0 = np.deg2rad(ref_lat_deg)
    lon0 = np.deg2rad(ref_lon_deg)

    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)
    sin_lon0 = np.sin(lon0)
    cos_lon0 = np.cos(lon0)

    delta = ecef - ref_ecef[None, :]
    dx = delta[:, 0]
    dy = delta[:, 1]
    dz = delta[:, 2]

    east = -sin_lon0 * dx + cos_lon0 * dy
    north = -sin_lat0 * cos_lon0 * dx - sin_lat0 * sin_lon0 * dy + cos_lat0 * dz
    up = cos_lat0 * cos_lon0 * dx + cos_lat0 * sin_lon0 * dy + sin_lat0 * dz
    return np.stack([east, north, up], axis=-1)


def geodetic_to_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    ref_lat_deg: float | None = None,
    ref_lon_deg: float | None = None,
    ref_alt_m: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    if lat_deg.ndim != 1 or lon_deg.ndim != 1 or alt_m.ndim != 1:
        raise ValueError("lat/lon/alt must be 1D arrays")
    if not (len(lat_deg) == len(lon_deg) == len(alt_m)):
        raise ValueError("lat/lon/alt arrays must have equal length")

    if ref_lat_deg is None:
        ref_lat_deg = float(lat_deg[0])
    if ref_lon_deg is None:
        ref_lon_deg = float(lon_deg[0])
    if ref_alt_m is None:
        ref_alt_m = float(alt_m[0])

    ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    ref = geodetic_to_ecef(
        np.array([ref_lat_deg], dtype=np.float64),
        np.array([ref_lon_deg], dtype=np.float64),
        np.array([ref_alt_m], dtype=np.float64),
    )[0]
    enu = ecef_to_enu(ecef, ref_lat_deg, ref_lon_deg, ref)
    ref_info = {"lat": ref_lat_deg, "lon": ref_lon_deg, "alt": ref_alt_m}
    return enu, ref_info


def select_enu_origin(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    mode: str = "first",
) -> dict[str, float | str]:
    if lat_deg.ndim != 1 or lon_deg.ndim != 1 or alt_m.ndim != 1:
        raise ValueError("lat/lon/alt must be 1D arrays")
    if not (len(lat_deg) == len(lon_deg) == len(alt_m)):
        raise ValueError("lat/lon/alt arrays must have equal length")
    if len(lat_deg) == 0:
        raise ValueError("Cannot select ENU origin from empty coordinate arrays")

    if mode == "first":
        idx = 0
        return {
            "lat": float(lat_deg[idx]),
            "lon": float(lon_deg[idx]),
            "alt": float(alt_m[idx]),
            "mode": mode,
            "source_index": float(idx),
        }
    if mode == "centroid":
        return {
            "lat": float(np.median(lat_deg)),
            "lon": float(np.median(lon_deg)),
            "alt": float(np.median(alt_m)),
            "mode": mode,
        }
    raise ValueError(f"Unsupported ENU origin mode: {mode}")


def smooth_track_positions(track_xyz: np.ndarray, window: int = 1) -> np.ndarray:
    if track_xyz.ndim != 2 or track_xyz.shape[1] != 3:
        raise ValueError("track_xyz must have shape (N, 3)")
    if window < 1:
        raise ValueError("Smoothing window must be >= 1")
    if len(track_xyz) == 0 or window == 1:
        return track_xyz.copy()

    half_left = (window - 1) // 2
    half_right = window // 2
    idx = np.arange(len(track_xyz))
    starts = np.maximum(idx - half_left, 0)
    ends = np.minimum(idx + half_right + 1, len(track_xyz))

    cumsum = np.vstack(
        [
            np.zeros((1, 3), dtype=np.float64),
            np.cumsum(track_xyz.astype(np.float64, copy=False), axis=0),
        ]
    )
    sums = cumsum[ends] - cumsum[starts]
    counts = (ends - starts)[:, None]
    return sums / counts
