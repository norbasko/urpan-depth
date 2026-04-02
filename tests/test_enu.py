from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from urbangs_depth.config import PipelineConfig
from urbangs_depth.geo import geodetic_to_enu, select_enu_origin, smooth_track_positions
from urbangs_depth.pipeline import run_pipeline


def _write_image(path: Path, size: tuple[int, int] = (32, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(64, 128, 192)).save(path)


def _write_sequence(sequence_dir: Path) -> None:
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000001.jpg")
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000002.jpg")
    _write_image(sequence_dir / "fixed" / "GS000001-frame-000003.jpg")

    (sequence_dir / "gps-fixed.csv").write_text(
        "\n".join(
            [
                "index,path,ts,lat,lon,alt,speed,speed3d,date",
                "0,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000001.jpg,0.0,39.1000,-84.5000,200.0,1.0,1.1,2020-01-01 00:00:00+00:00",
                "1,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000002.jpg,0.5,39.1001,-84.4999,200.5,1.2,1.3,2020-01-01 00:00:00.500000+00:00",
                "2,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000003.jpg,1.0,39.1002,-84.4998,201.0,1.4,1.5,2020-01-01 00:00:01+00:00",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_geodetic_to_enu_reference_is_zero() -> None:
    lat = np.array([40.0, 40.0], dtype=np.float64)
    lon = np.array([-74.0, -74.0], dtype=np.float64)
    alt = np.array([10.0, 10.0], dtype=np.float64)

    enu, ref = geodetic_to_enu(lat, lon, alt)
    assert np.allclose(enu[0], np.array([0.0, 0.0, 0.0]), atol=1e-6)
    assert ref["lat"] == 40.0
    assert ref["lon"] == -74.0
    assert ref["alt"] == 10.0


def test_geodetic_to_enu_directionality() -> None:
    lat = np.array([0.0, 0.0, 0.0001], dtype=np.float64)
    lon = np.array([0.0, 0.0001, 0.0], dtype=np.float64)
    alt = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    enu, _ = geodetic_to_enu(lat, lon, alt)

    east_step = enu[1] - enu[0]
    north_step = enu[2] - enu[0]

    assert east_step[0] > 0.0
    assert abs(east_step[1]) < 1.0
    assert north_step[1] > 0.0
    assert abs(north_step[0]) < 1.0


def test_geodetic_to_enu_matches_known_small_offsets() -> None:
    lat = np.array([0.0, 0.0, 0.00001], dtype=np.float64)
    lon = np.array([0.0, 0.00001, 0.0], dtype=np.float64)
    alt = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    enu, _ = geodetic_to_enu(lat, lon, alt)

    expected_east_m = 6378137.0 * np.deg2rad(0.00001)
    expected_north_m = 6335439.3272928195 * np.deg2rad(0.00001)

    assert abs(float(enu[1, 0]) - expected_east_m) < 0.02
    assert abs(float(enu[2, 1]) - expected_north_m) < 0.02


def test_select_enu_origin_centroid_uses_median() -> None:
    lat = np.array([39.0, 39.001, 50.0], dtype=np.float64)
    lon = np.array([-84.0, -84.001, -120.0], dtype=np.float64)
    alt = np.array([200.0, 201.0, 1000.0], dtype=np.float64)

    origin = select_enu_origin(lat, lon, alt, mode="centroid")

    assert origin["mode"] == "centroid"
    assert origin["lat"] == 39.001
    assert origin["lon"] == -84.001
    assert origin["alt"] == 201.0


def test_smooth_track_positions_centered_average() -> None:
    track = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.0, 3.0, 3.0],
            [9.0, 9.0, 9.0],
        ],
        dtype=np.float64,
    )

    smooth = smooth_track_positions(track, window=3)

    assert np.allclose(smooth[0], np.array([1.5, 1.5, 1.5]))
    assert np.allclose(smooth[1], np.array([4.0, 4.0, 4.0]))
    assert np.allclose(smooth[2], np.array([6.0, 6.0, 6.0]))


def test_stage2_writes_gps_enu_and_diagnostic_plot(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    sequence_dir = dataset_root / sequence_id
    _write_sequence(sequence_dir)

    cfg = PipelineConfig(
        dataset_root=dataset_root,
        sequence_id=sequence_id,
        enu_origin_mode="centroid",
        gps_smoothing_window=3,
    )
    run_pipeline(cfg, from_stage=0, to_stage=2, force=True)

    out_dir = cfg.sequence_output_dir / "02_enu"
    gps_enu_path = out_dir / "gps_enu.csv"
    manifest_enu_path = out_dir / "manifest_enu.csv"
    anchor_path = out_dir / "enu_anchor.json"
    plot_path = out_dir / "gps_trajectory_xy.png"

    assert gps_enu_path.is_file()
    assert manifest_enu_path.is_file()
    assert anchor_path.is_file()
    assert plot_path.is_file()

    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    assert anchor["mode"] == "centroid"
    assert anchor["gps_smoothing_window"] == 3

    gps_enu = np.genfromtxt(gps_enu_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    assert "gps_enu_x" in gps_enu.dtype.names
    assert "gps_enu_x_smooth" in gps_enu.dtype.names
    assert "enu_x_m" in gps_enu.dtype.names
