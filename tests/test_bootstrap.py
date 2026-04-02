from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from urbangs_depth.config import PipelineConfig
from urbangs_depth.paths import STAGE_NAMES
from urbangs_depth.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]


def _make_sequence(tmp_path: Path) -> tuple[Path, str]:
    dataset_root = tmp_path / "dataset"
    sequence_id = "GS000001"
    sequence_dir = dataset_root / sequence_id
    (sequence_dir / "fixed").mkdir(parents=True, exist_ok=True)
    (sequence_dir / "gps-fixed.csv").write_text(
        (
            "index,path,ts,lat,lon,alt,speed,speed3d,date\n"
            "0,/mnt/vision/data/kaust/GS000001/fixed/GS000001-frame-000001.jpg,"
            "0.0,39.100000,-84.500000,200.0,0.0,0.0,2020-01-01 00:00:00+00:00\n"
        ),
        encoding="utf-8",
    )
    return dataset_root, sequence_id


def test_bootstrap_creates_deterministic_output_tree(tmp_path: Path) -> None:
    dataset_root, sequence_id = _make_sequence(tmp_path)
    cfg = PipelineConfig(dataset_root=dataset_root, sequence_id=sequence_id)

    results = run_pipeline(cfg, from_stage=0, to_stage=0, force=True)

    assert results[0].payload["status"] == "ok"
    assert cfg.sequence_log_dir.is_dir()
    assert (cfg.sequence_output_dir / "00_bootstrap" / "config_snapshot.yaml").is_file()
    for stage_id, stage_name in STAGE_NAMES.items():
        if stage_id == 9:
            continue
        assert (cfg.sequence_output_dir / f"{stage_id:02d}_{stage_name}").is_dir()


def test_run_sequence_help_works_from_repo_checkout() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/run_sequence.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "urpan-depth metric depth pipeline" in result.stdout
    assert "--config" in result.stdout
