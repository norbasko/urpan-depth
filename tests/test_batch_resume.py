from __future__ import annotations

import json
from pathlib import Path

from urbangs_depth.cli import batch as batch_cli
from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME
from urbangs_depth.paths import STAGE_NAMES, marker_path, stage_dir, status_path
from urbangs_depth.pipeline import StageResult


def _write_stage_state(sequence_output_dir: Path, stage_id: int, state: str, done: bool) -> None:
    sdir = stage_dir(sequence_output_dir, stage_id)
    sdir.mkdir(parents=True, exist_ok=True)
    status_payload = {
        "stage_id": stage_id,
        "name": STAGE_NAMES[stage_id],
        "state": state,
        "attempt_count": 1,
    }
    status_path(sdir).write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
    if done:
        marker_path(sdir).write_text(json.dumps({"stage_id": stage_id}, indent=2), encoding="utf-8")


def test_run_batch_writes_dispositions_and_last_attempted_stage(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    for seq in ("GS000001", "GS000002", "GS000003"):
        seq_dir = dataset_root / seq
        seq_dir.mkdir(parents=True, exist_ok=True)
        (seq_dir / "gps-fixed.csv").write_text(
            "index,path,ts,lat,lon,alt,speed,speed3d,date\n",
            encoding="utf-8",
        )

    def fake_run_pipeline(config, from_stage: int, to_stage: int, force: bool):
        if config.sequence_id == "GS000001":
            for sid in range(from_stage, to_stage + 1):
                _write_stage_state(config.sequence_output_dir, sid, "completed", done=True)
            return [
                StageResult(stage_id=0, stage_name="bootstrap", payload={"status": "skipped"}),
                StageResult(stage_id=1, stage_name="manifest", payload={"status": "skipped"}),
            ]
        if config.sequence_id == "GS000002":
            _write_stage_state(config.sequence_output_dir, 0, "completed", done=True)
            _write_stage_state(config.sequence_output_dir, 1, "completed", done=True)
            return [
                StageResult(stage_id=0, stage_name="bootstrap", payload={"status": "skipped"}),
                StageResult(stage_id=1, stage_name="manifest", payload={"status": "ok"}),
            ]
        _write_stage_state(config.sequence_output_dir, 0, "completed", done=True)
        _write_stage_state(config.sequence_output_dir, 1, "error", done=False)
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr("urbangs_depth.pipeline.run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_batch.py",
            "--dataset-root",
            str(dataset_root),
            "--from-stage",
            "0",
            "--to-stage",
            "1",
        ],
    )

    batch_cli.main()

    summary = json.loads((dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME / "batch_summary.json").read_text(encoding="utf-8"))
    by_seq = {item["sequence_id"]: item for item in summary}

    assert by_seq["GS000001"]["disposition"] == "fully_skipped"
    assert by_seq["GS000002"]["disposition"] == "resumed"
    assert by_seq["GS000003"]["disposition"] == "failed"
    assert by_seq["GS000003"]["status"] == "error"
    assert by_seq["GS000002"]["last_attempted_stage"] == 1
