from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np


@dataclass(slots=True)
class PlyData:
    vertices: np.ndarray  # Nx3 float64
    colors: np.ndarray | None = None  # Nx3 uint8
    faces: np.ndarray | None = None  # Mx3 int64
    vertex_confidence: np.ndarray | None = None  # N float32
    vertex_support: np.ndarray | None = None  # N float32
    face_confidence: np.ndarray | None = None  # M float32


_PLY_DTYPE = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
}

_PLY_STRUCT = {
    "char": "b",
    "uchar": "B",
    "short": "h",
    "ushort": "H",
    "int": "i",
    "uint": "I",
    "float": "f",
    "double": "d",
}


def _parse_ply_header(lines: list[str]) -> list[dict[str, object]]:
    elements: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    for line in lines:
        if line.startswith("element "):
            parts = line.split()
            current = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(current)
        elif line.startswith("property ") and current is not None:
            parts = line.split()
            props = current["properties"]
            if parts[1] == "list":
                props.append(
                    {
                        "kind": "list",
                        "count_type": parts[2],
                        "item_type": parts[3],
                        "name": parts[4],
                    }
                )
            else:
                props.append({"kind": "scalar", "type": parts[1], "name": parts[2]})
    return elements


def _read_ascii_element(f, element: dict[str, object]) -> dict[str, list[object]]:
    props = element["properties"]
    records = {prop["name"]: [] for prop in props}
    for _ in range(int(element["count"])):
        line = f.readline()
        if not line:
            raise ValueError("Unexpected EOF while reading ASCII PLY")
        tokens = line.decode("ascii", errors="strict").strip().split()
        idx = 0
        for prop in props:
            if prop["kind"] == "scalar":
                records[prop["name"]].append(float(tokens[idx]))
                idx += 1
            else:
                count = int(tokens[idx])
                idx += 1
                values = [int(tokens[idx + off]) for off in range(count)]
                idx += count
                records[prop["name"]].append(values)
    return records


def _read_binary_element(f, element: dict[str, object]) -> dict[str, list[object]]:
    props = element["properties"]
    scalar_only = all(prop["kind"] == "scalar" for prop in props)
    records = {prop["name"]: [] for prop in props}
    if scalar_only:
        dtype = np.dtype([(prop["name"], "<" + _PLY_DTYPE[prop["type"]]) for prop in props])
        arr = np.fromfile(f, dtype=dtype, count=int(element["count"]))
        for prop in props:
            records[prop["name"]] = arr[prop["name"]].tolist()
        return records

    for _ in range(int(element["count"])):
        for prop in props:
            if prop["kind"] == "scalar":
                raw = f.read(struct.calcsize("<" + _PLY_STRUCT[prop["type"]]))
                if len(raw) == 0:
                    raise ValueError("Unexpected EOF while reading binary PLY")
                value = struct.unpack("<" + _PLY_STRUCT[prop["type"]], raw)[0]
                records[prop["name"]].append(value)
            else:
                raw = f.read(struct.calcsize("<" + _PLY_STRUCT[prop["count_type"]]))
                if len(raw) == 0:
                    raise ValueError("Unexpected EOF while reading binary PLY list count")
                count = int(struct.unpack("<" + _PLY_STRUCT[prop["count_type"]], raw)[0])
                if count == 0:
                    records[prop["name"]].append([])
                    continue
                raw = f.read(struct.calcsize("<" + _PLY_STRUCT[prop["item_type"]]) * count)
                if len(raw) == 0:
                    raise ValueError("Unexpected EOF while reading binary PLY list values")
                fmt = "<" + (_PLY_STRUCT[prop["item_type"]] * count)
                records[prop["name"]].append(list(struct.unpack(fmt, raw)))
    return records


def _triangulate_faces(face_lists: list[list[int]]) -> np.ndarray | None:
    triangles: list[list[int]] = []
    for face in face_lists:
        if len(face) < 3:
            continue
        if len(face) == 3:
            triangles.append([int(face[0]), int(face[1]), int(face[2])])
            continue
        base = int(face[0])
        for i in range(1, len(face) - 1):
            triangles.append([base, int(face[i]), int(face[i + 1])])
    if not triangles:
        return None
    return np.asarray(triangles, dtype=np.int64)


def _record_array(records: dict[str, list[object]], name: str, dtype, default=None) -> np.ndarray | None:
    if name not in records:
        return default
    return np.asarray(records[name], dtype=dtype)


def read_ply(path: Path) -> PlyData:
    with path.open("rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Invalid PLY: missing end_header")
            text = line.decode("ascii", errors="strict").strip()
            header_lines.append(text)
            if text == "end_header":
                break

        if header_lines[0] != "ply":
            raise ValueError("Invalid PLY signature")

        fmt = next((ln.split()[1] for ln in header_lines if ln.startswith("format ")), None)
        if fmt not in {"ascii", "binary_little_endian"}:
            raise ValueError(f"Unsupported PLY format: {fmt}")

        elements = _parse_ply_header(header_lines)
        records_by_name: dict[str, dict[str, list[object]]] = {}
        for element in elements:
            if fmt == "ascii":
                records_by_name[element["name"]] = _read_ascii_element(f, element)
            else:
                records_by_name[element["name"]] = _read_binary_element(f, element)

    vertex_records = records_by_name.get("vertex")
    if vertex_records is None:
        raise ValueError("PLY has no vertex element")
    if not {"x", "y", "z"}.issubset(set(vertex_records)):
        raise ValueError("PLY vertex properties must include x,y,z")

    vertices = np.stack(
        [
            _record_array(vertex_records, "x", np.float64),
            _record_array(vertex_records, "y", np.float64),
            _record_array(vertex_records, "z", np.float64),
        ],
        axis=1,
    )

    colors = None
    if {"red", "green", "blue"}.issubset(set(vertex_records)):
        colors = np.stack(
            [
                np.clip(_record_array(vertex_records, "red", np.float64), 0, 255).astype(np.uint8),
                np.clip(_record_array(vertex_records, "green", np.float64), 0, 255).astype(np.uint8),
                np.clip(_record_array(vertex_records, "blue", np.float64), 0, 255).astype(np.uint8),
            ],
            axis=1,
        )

    vertex_confidence = None
    for key in ("confidence", "conf", "vertex_confidence"):
        if key in vertex_records:
            vertex_confidence = _record_array(vertex_records, key, np.float32)
            break

    vertex_support = None
    for key in ("support", "support_count", "visibility", "visibility_count"):
        if key in vertex_records:
            vertex_support = _record_array(vertex_records, key, np.float32)
            break

    face_records = records_by_name.get("face")
    faces = None
    face_confidence = None
    if face_records is not None:
        face_key = next((key for key in ("vertex_indices", "vertex_index") if key in face_records), None)
        if face_key is not None:
            faces = _triangulate_faces(face_records[face_key])
            for key in ("confidence", "face_confidence"):
                if key in face_records:
                    raw = _record_array(face_records, key, np.float32)
                    if faces is not None and raw is not None and raw.shape[0] != faces.shape[0]:
                        expanded = []
                        for face, conf in zip(face_records[face_key], raw, strict=True):
                            if len(face) < 3:
                                continue
                            if len(face) == 3:
                                expanded.append(float(conf))
                            else:
                                expanded.extend([float(conf)] * (len(face) - 2))
                        face_confidence = np.asarray(expanded, dtype=np.float32)
                    else:
                        face_confidence = raw
                    break

    return PlyData(
        vertices=vertices.astype(np.float64),
        colors=colors,
        faces=faces,
        vertex_confidence=vertex_confidence,
        vertex_support=vertex_support,
        face_confidence=face_confidence,
    )


def read_ply_vertices(path: Path) -> PlyData:
    return read_ply(path)


def write_ply(
    path: Path,
    vertices: np.ndarray,
    colors: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    vertex_confidence: np.ndarray | None = None,
    vertex_support: np.ndarray | None = None,
    face_confidence: np.ndarray | None = None,
) -> None:
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices must be Nx3")

    c = None
    if colors is not None:
        c = np.asarray(colors)
        if c.shape != (v.shape[0], 3):
            raise ValueError("colors must be Nx3")
        c = np.clip(c, 0, 255).astype(np.uint8)

    vc = None
    if vertex_confidence is not None:
        vc = np.asarray(vertex_confidence, dtype=np.float32).reshape(-1)
        if vc.shape[0] != v.shape[0]:
            raise ValueError("vertex_confidence must have one entry per vertex")

    vs = None
    if vertex_support is not None:
        vs = np.asarray(vertex_support, dtype=np.float32).reshape(-1)
        if vs.shape[0] != v.shape[0]:
            raise ValueError("vertex_support must have one entry per vertex")

    f = None
    if faces is not None:
        f = np.asarray(faces, dtype=np.int64)
        if f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("faces must be Mx3 triangles")

    fc = None
    if face_confidence is not None:
        fc = np.asarray(face_confidence, dtype=np.float32).reshape(-1)
        if f is None or fc.shape[0] != f.shape[0]:
            raise ValueError("face_confidence must have one entry per face")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as fh:
        fh.write("ply\n")
        fh.write("format ascii 1.0\n")
        fh.write(f"element vertex {v.shape[0]}\n")
        fh.write("property float x\n")
        fh.write("property float y\n")
        fh.write("property float z\n")
        if c is not None:
            fh.write("property uchar red\n")
            fh.write("property uchar green\n")
            fh.write("property uchar blue\n")
        if vc is not None:
            fh.write("property float confidence\n")
        if vs is not None:
            fh.write("property float support\n")
        if f is not None:
            fh.write(f"element face {f.shape[0]}\n")
            fh.write("property list uchar int vertex_indices\n")
            if fc is not None:
                fh.write("property float confidence\n")
        fh.write("end_header\n")

        for idx, xyz in enumerate(v):
            parts = [f"{xyz[0]:.8f}", f"{xyz[1]:.8f}", f"{xyz[2]:.8f}"]
            if c is not None:
                rgb = c[idx]
                parts.extend([str(int(rgb[0])), str(int(rgb[1])), str(int(rgb[2]))])
            if vc is not None:
                parts.append(f"{float(vc[idx]):.6f}")
            if vs is not None:
                parts.append(f"{float(vs[idx]):.6f}")
            fh.write(" ".join(parts) + "\n")

        if f is not None:
            for idx, tri in enumerate(f):
                parts = ["3", str(int(tri[0])), str(int(tri[1])), str(int(tri[2]))]
                if fc is not None:
                    parts.append(f"{float(fc[idx]):.6f}")
                fh.write(" ".join(parts) + "\n")


def write_ply_vertices(path: Path, vertices: np.ndarray, colors: np.ndarray | None = None) -> None:
    write_ply(path=path, vertices=vertices, colors=colors)


def write_ply_mesh(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
    vertex_confidence: np.ndarray | None = None,
    vertex_support: np.ndarray | None = None,
    face_confidence: np.ndarray | None = None,
) -> None:
    write_ply(
        path=path,
        vertices=vertices,
        colors=colors,
        faces=faces,
        vertex_confidence=vertex_confidence,
        vertex_support=vertex_support,
        face_confidence=face_confidence,
    )
