from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image

from urbangs_depth.config import PipelineConfig
from urbangs_depth.manifest import build_manifest
from urbangs_depth.pipeline import run_pipeline


def _write_image(path: Path, size: tuple[int, int] = (32, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(64, 128, 192)).save(path)


def _write_manifest_fixture(sequence_dir: Path) -> None:
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000001.jpg")
    _write_image(sequence_dir / "panorama" / "GS000001-frame-000001.jpg")
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000002.jpg")
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000003.jpg")

    (sequence_dir / "gps-fixed.csv").write_text(
        "\n".join(
            [
                "index,path,ts,lat,lon,alt,speed,speed3d,date",
                "0,/mnt/vision/data/kaust/GS000001/panorama/GS000001-frame-000001.jpg,0.0,39.1000,-84.5000,200.0,1.0,1.1,2020-01-01 00:00:00+00:00",
                "1,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000002.jpg,0.5,39.1001,-84.5001,200.5,1.2,1.3,2020-01-01 00:00:00.500000+00:00",
                "2,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000003.jpg,0.4,39.1002,-84.5002,201.0,1.4,1.5,2020-01-01 00:00:01+00:00",
                "3,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000002.jpg,1.0,39.1003,-84.5003,201.5,1.6,1.7,2020-01-01 00:00:01.500000+00:00",
                "4,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000005.jpg,1.5,not_a_number,-84.5004,202.0,1.8,1.9,2020-01-01 00:00:02+00:00",
                "5,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000006.jpg,2.0,39.1005,-84.5005,202.5,2.0,2.1,2020-01-01 00:00:02.500000+00:00",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_build_manifest_prefers_fixed_and_reports_drops(tmp_path: Path) -> None:
    sequence_dir = tmp_path / "GS000001"
    _write_manifest_fixture(sequence_dir)

    manifest, gps, summary = build_manifest(
        sequence_dir=sequence_dir,
        image_subdirs=("fixed", "panorama"),
        image_extensions=(".jpg", ".jpeg", ".png"),
        gps_csv_name="gps-fixed.csv",
    )

    assert manifest["frame_id"].tolist() == ["GS000001-frame-000001", "GS000001-frame-000002"]
    assert manifest["image_path"].tolist()[0] == "fixed/GS000001-frame-000001.jpg"
    assert summary["frame_count"] == 2
    assert summary["gps_rows_total"] == 6
    assert summary["gps_rows_normalized"] == 5
    assert summary["gps_coverage"]["rows_resolved_to_fixed"] == 4
    assert summary["dropped_rows"]["by_reason"] == {
        "bad_gps_row": 1,
        "duplicate_frame": 1,
        "missing_frame": 1,
        "non_monotonic_timestamp": 1,
    }
    assert gps["keep_manifest_row"].sum() == 2


def test_manifest_stage_writes_outputs_and_summary(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    sequence_dir = dataset_root / sequence_id
    _write_manifest_fixture(sequence_dir)

    cfg = PipelineConfig(dataset_root=dataset_root, sequence_id=sequence_id)
    run_pipeline(cfg, from_stage=0, to_stage=1, force=True)

    out_dir = cfg.sequence_output_dir / "01_manifest"
    manifest_path = out_dir / "manifest.csv"
    gps_path = out_dir / "gps_normalized.csv"
    summary_path = out_dir / "summary.json"

    assert manifest_path.is_file()
    assert gps_path.is_file()
    assert summary_path.is_file()

    manifest = pd.read_csv(manifest_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert len(manifest) == 2
    assert summary["frame_count"] == 2
    assert summary["dropped_rows"]["total"] == 4
