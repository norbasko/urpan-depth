from __future__ import annotations

from pathlib import Path

STAGE_NAMES = {
    0: "bootstrap",
    1: "manifest",
    2: "enu",
    3: "spherical",
    4: "sfm",
    5: "sim3",
    6: "dense",
    7: "raycast",
    8: "validation",
    9: "batch",
}


def stage_dir(sequence_output_dir: Path, stage_id: int) -> Path:
    return sequence_output_dir / f"{stage_id:02d}_{STAGE_NAMES[stage_id]}"


def marker_path(stage_output_dir: Path) -> Path:
    return stage_output_dir / ".done.json"


def status_path(stage_output_dir: Path) -> Path:
    return stage_output_dir / "status.json"


def all_stage_dirs(sequence_output_dir: Path) -> list[Path]:
    return [stage_dir(sequence_output_dir, stage_id) for stage_id in sorted(STAGE_NAMES) if stage_id != 9]


def log_dir(sequence_output_dir: Path) -> Path:
    return sequence_output_dir / "logs"


def ensure_sequence_output_tree(sequence_output_dir: Path) -> dict[str, object]:
    sequence_output_dir.mkdir(parents=True, exist_ok=True)

    stage_dirs = all_stage_dirs(sequence_output_dir)
    for path in stage_dirs:
        path.mkdir(parents=True, exist_ok=True)

    logs = log_dir(sequence_output_dir)
    logs.mkdir(parents=True, exist_ok=True)

    return {
        "root": sequence_output_dir,
        "logs": logs,
        "stages": stage_dirs,
    }
