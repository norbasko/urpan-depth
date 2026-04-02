from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

def parse_timestamp_value(value: object) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
    else:
        s = str(value).strip()
        if not s:
            return np.nan
        try:
            x = float(s)
        except ValueError:
            ts = pd.to_datetime(s, utc=True, errors="coerce")
            if pd.isna(ts):
                return np.nan
            return float(ts.timestamp())

    if x > 1e15:
        return x / 1e9
    if x > 1e12:
        return x / 1e6
    if x > 1e10:
        return x / 1e3
    return x


def _timestamp_column_name(columns: pd.Index) -> str:
    for name in ("ts", "timestamp"):
        if name in columns:
            return name
    raise ValueError("GPS CSV must contain either a 'ts' or 'timestamp' column")


def _ordered_image_subdirs(image_subdirs: tuple[str, ...]) -> tuple[str, ...]:
    ordered: list[str] = []
    for name in ("fixed", *image_subdirs):
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _candidate_relative_paths(
    sequence_dir: Path,
    raw_path: str,
    image_subdirs: tuple[str, ...],
) -> list[Path]:
    raw = raw_path.strip()
    basename = Path(raw).name if raw else ""
    candidates: list[Path] = []

    if basename:
        for subdir in _ordered_image_subdirs(image_subdirs):
            candidates.append(Path(subdir) / basename)

    if raw:
        raw_path_obj = Path(raw)
        if not raw_path_obj.is_absolute():
            candidates.append(raw_path_obj)
        else:
            parts = list(raw_path_obj.parts)
            if sequence_dir.name in parts:
                seq_index = parts.index(sequence_dir.name)
                tail = parts[seq_index + 1 :]
                if tail:
                    candidates.append(Path(*tail))

    seen: set[str] = set()
    unique_candidates: list[Path] = []
    for rel_path in candidates:
        key = rel_path.as_posix()
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(rel_path)
    return unique_candidates


def _resolve_image_path(
    sequence_dir: Path,
    raw_path: object,
    image_subdirs: tuple[str, ...],
    image_extensions: tuple[str, ...],
) -> tuple[str | None, str | None, bool]:
    raw = "" if pd.isna(raw_path) else str(raw_path).strip()
    valid_exts = {ext.lower() for ext in image_extensions}

    for rel_path in _candidate_relative_paths(sequence_dir, raw, image_subdirs):
        if rel_path.suffix.lower() not in valid_exts:
            continue
        abs_path = sequence_dir / rel_path
        if abs_path.exists():
            image_path = rel_path.as_posix()
            return image_path, Path(image_path).stem, rel_path.parts[0] == "fixed"

    basename = Path(raw).name if raw else ""
    frame_id = Path(basename).stem if basename else None
    return None, frame_id, False


def _validate_gps_rows(gps: pd.DataFrame) -> pd.Series:
    finite = gps[["timestamp_s", "lat", "lon", "alt", "speed", "speed3d"]].apply(
        lambda col: np.isfinite(col.to_numpy(dtype=np.float64))
    )
    gps_valid = finite.all(axis=1)
    gps_valid &= gps["lat"].between(-90.0, 90.0)
    gps_valid &= gps["lon"].between(-180.0, 180.0)
    return gps_valid


def _apply_timestamp_validation(gps: pd.DataFrame) -> None:
    seen_ts: set[int] = set()
    last_ts = -np.inf
    candidate = gps.index[gps["drop_reason"] == ""]
    for idx in candidate:
        ts = float(gps.at[idx, "timestamp_s"])
        ts_key = int(round(ts * 1_000_000.0))
        if ts_key in seen_ts:
            gps.at[idx, "drop_reason"] = "duplicate_timestamp"
            continue
        if ts < last_ts:
            gps.at[idx, "drop_reason"] = "non_monotonic_timestamp"
            continue
        seen_ts.add(ts_key)
        last_ts = ts


def _apply_frame_duplicate_validation(gps: pd.DataFrame) -> None:
    seen_frame_ids: set[str] = set()
    seen_image_paths: set[str] = set()
    candidate = gps.index[gps["drop_reason"] == ""]
    for idx in candidate:
        frame_id = str(gps.at[idx, "frame_id"])
        image_path = str(gps.at[idx, "image_path"])
        if frame_id in seen_frame_ids or image_path in seen_image_paths:
            gps.at[idx, "drop_reason"] = "duplicate_frame"
            continue
        seen_frame_ids.add(frame_id)
        seen_image_paths.add(image_path)


def _summary_from_manifest(
    manifest: pd.DataFrame,
    gps_normalized: pd.DataFrame,
    gps_all: pd.DataFrame,
    buildings_geojson_present: bool,
) -> dict[str, object]:
    dropped = gps_all.loc[gps_all["drop_reason"] != "", "drop_reason"].tolist()
    dropped_counts = dict(sorted(Counter(dropped).items()))
    gps_rows_total = int(len(gps_all))
    gps_rows_normalized = int(len(gps_normalized))
    frame_count = int(len(manifest))

    summary: dict[str, object] = {
        "frame_count": frame_count,
        "gps_rows_total": gps_rows_total,
        "gps_rows_normalized": gps_rows_normalized,
        "gps_coverage": {
            "manifest_vs_total_ratio": float(frame_count / gps_rows_total) if gps_rows_total else 0.0,
            "manifest_vs_normalized_ratio": (
                float(frame_count / gps_rows_normalized) if gps_rows_normalized else 0.0
            ),
            "rows_with_resolved_images": int(gps_all["image_exists"].sum()),
            "rows_resolved_to_fixed": int(gps_all["resolved_in_fixed"].sum()),
        },
        "dropped_rows": {
            "total": int(len(dropped)),
            "by_reason": dropped_counts,
        },
        "buildings_geojson_present": buildings_geojson_present,
    }

    if not manifest.empty:
        summary["timestamp_start_s"] = float(manifest["timestamp_s"].min())
        summary["timestamp_end_s"] = float(manifest["timestamp_s"].max())
        summary["image_resolution_modes"] = (
            manifest[["width", "height"]].value_counts().reset_index().to_dict(orient="records")
        )
    else:
        summary["timestamp_start_s"] = None
        summary["timestamp_end_s"] = None
        summary["image_resolution_modes"] = []

    return summary


def build_manifest(
    sequence_dir: Path,
    image_subdirs: tuple[str, ...],
    image_extensions: tuple[str, ...],
    gps_csv_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    gps_path = sequence_dir / gps_csv_name
    if not gps_path.exists():
        raise FileNotFoundError(f"Missing GPS CSV: {gps_path}")

    gps = pd.read_csv(gps_path)
    timestamp_col = _timestamp_column_name(gps.columns)
    required = {"path", "lat", "lon", "alt", "speed", "speed3d"}
    missing = required.difference(gps.columns)
    if missing:
        raise ValueError(f"GPS CSV missing required columns: {sorted(missing)}")

    gps = gps.copy()
    gps["source_row_idx"] = np.arange(len(gps), dtype=np.int64)
    gps["source_path"] = gps["path"].fillna("").astype(str)
    gps["timestamp_s"] = gps[timestamp_col].map(parse_timestamp_value)
    gps["lat"] = pd.to_numeric(gps["lat"], errors="coerce")
    gps["lon"] = pd.to_numeric(gps["lon"], errors="coerce")
    gps["alt"] = pd.to_numeric(gps["alt"], errors="coerce")
    gps["speed"] = pd.to_numeric(gps["speed"], errors="coerce")
    gps["speed3d"] = pd.to_numeric(gps["speed3d"], errors="coerce")
    gps["date_utc"] = gps["date"].fillna("").astype(str) if "date" in gps.columns else ""

    resolved = gps["source_path"].map(
        lambda raw: _resolve_image_path(
            sequence_dir=sequence_dir,
            raw_path=raw,
            image_subdirs=image_subdirs,
            image_extensions=image_extensions,
        )
    )
    gps[["image_path", "frame_id", "resolved_in_fixed"]] = pd.DataFrame(
        resolved.tolist(),
        index=gps.index,
    )
    gps["image_exists"] = gps["image_path"].notna()
    gps["gps_valid"] = _validate_gps_rows(gps)
    gps["drop_reason"] = ""
    gps.loc[~gps["gps_valid"], "drop_reason"] = "bad_gps_row"
    gps.loc[(gps["drop_reason"] == "") & ~gps["image_exists"], "drop_reason"] = "missing_frame"

    _apply_timestamp_validation(gps)
    _apply_frame_duplicate_validation(gps)

    gps_normalized = gps.loc[gps["gps_valid"]].copy()
    gps_normalized["keep_manifest_row"] = gps_normalized["drop_reason"] == ""

    manifest_rows = gps.loc[gps["drop_reason"] == ""].copy().reset_index(drop=True)
    if manifest_rows.empty:
        raise ValueError("No valid frame/GPS rows remain after manifest validation")

    records: list[dict[str, object]] = []
    for frame_idx, row in enumerate(manifest_rows.itertuples(index=False)):
        img_path = sequence_dir / str(row.image_path)
        with Image.open(img_path) as im:
            w, h = im.size
        records.append(
            {
                "frame_idx": frame_idx,
                "source_row_idx": int(row.source_row_idx),
                "frame_id": str(row.frame_id),
                "timestamp_s": float(row.timestamp_s),
                "frame_timestamp_s": float(row.timestamp_s),
                "image_path": str(row.image_path),
                "image_name": img_path.name,
                "width": int(w),
                "height": int(h),
                "lat": float(row.lat),
                "lon": float(row.lon),
                "alt": float(row.alt),
                "speed": float(row.speed),
                "speed3d": float(row.speed3d),
                "date_utc": str(row.date_utc),
            }
        )

    manifest = pd.DataFrame.from_records(records)
    summary = _summary_from_manifest(
        manifest=manifest,
        gps_normalized=gps_normalized,
        gps_all=gps,
        buildings_geojson_present=(sequence_dir / "buildings.geojson").exists(),
    )
    return manifest, gps_normalized, summary
