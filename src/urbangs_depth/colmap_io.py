from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class ColmapImage:
    image_id: int
    qvec: np.ndarray  # qw,qx,qy,qz
    tvec: np.ndarray  # tx,ty,tz
    camera_id: int
    name: str


@dataclass(slots=True)
class ColmapPoint3D:
    point_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float


@dataclass(slots=True)
class ColmapImageObservations:
    image_id: int
    qvec: np.ndarray  # qw,qx,qy,qz
    tvec: np.ndarray  # tx,ty,tz
    camera_id: int
    name: str
    point3d_ids: np.ndarray


def _parse_images_txt(path: Path) -> list[ColmapImageObservations]:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    imgs: list[ColmapImageObservations] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        if len(parts) < 10:
            continue

        image_id = int(parts[0])
        q = np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float64)
        t = np.array([float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)
        camera_id = int(parts[8])
        name = parts[9]

        point3d_ids = np.zeros((0,), dtype=np.int64)
        if i < len(lines):
            points_line = lines[i].strip()
            i += 1
            if points_line:
                points_parts = points_line.split()
                ids: list[int] = []
                for idx in range(2, len(points_parts), 3):
                    try:
                        ids.append(int(points_parts[idx]))
                    except ValueError:
                        continue
                if ids:
                    point3d_ids = np.asarray(ids, dtype=np.int64)

        imgs.append(
            ColmapImageObservations(
                image_id=image_id,
                qvec=q,
                tvec=t,
                camera_id=camera_id,
                name=name,
                point3d_ids=point3d_ids,
            )
        )

    return imgs


def read_images_txt(path: Path) -> list[ColmapImage]:
    return [
        ColmapImage(
            image_id=img.image_id,
            qvec=img.qvec,
            tvec=img.tvec,
            camera_id=img.camera_id,
            name=img.name,
        )
        for img in _parse_images_txt(path)
    ]


def read_images_with_points_txt(path: Path) -> list[ColmapImageObservations]:
    return _parse_images_txt(path)


def read_points3d_txt(path: Path) -> list[ColmapPoint3D]:
    if not path.exists():
        raise FileNotFoundError(path)
    pts: list[ColmapPoint3D] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            pid = int(parts[0])
            xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            rgb = np.array([int(parts[4]), int(parts[5]), int(parts[6])], dtype=np.uint8)
            err = float(parts[7])
            pts.append(ColmapPoint3D(point_id=pid, xyz=xyz, rgb=rgb, error=err))
    return pts
