from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from urbangs_depth.config import DEFAULT_OUTPUT_ROOT_DIRNAME, PipelineConfig
from urbangs_depth.logging_utils import setup_logging
from urbangs_depth.paths import STAGE_NAMES, marker_path, stage_dir, status_path
from urbangs_depth.utils import read_json


def discover_sequences(dataset_root: Path, gps_csv_name: str = "gps-fixed.csv") -> list[str]:
    out: list[str] = []
    for p in sorted(dataset_root.iterdir()):
        if p.is_dir() and (p / gps_csv_name).exists():
            out.append(p.name)
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch runner for urpan-depth depth pipeline")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--from-stage", type=int, default=0)
    p.add_argument("--to-stage", type=int, default=8)
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--pilot", action="store_true", help="Run only the first discovered sequence")
    p.add_argument("--colmap-bin", type=str, default="colmap")
    p.add_argument("--log-level", type=str, default="INFO")
    return p


def _stage_snapshot(sequence_output_dir: Path, from_stage: int, to_stage: int) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for stage_id in range(from_stage, to_stage + 1):
        sdir = stage_dir(sequence_output_dir, stage_id)
        marker = marker_path(sdir)
        status = status_path(sdir)
        state = ""
        attempt_count = 0
        if status.exists():
            payload = read_json(status)
            if isinstance(payload, dict):
                state = str(payload.get("state", ""))
                attempt_count = int(payload.get("attempt_count", 0))
        elif marker.exists():
            state = "completed"
            attempt_count = 1
        out.append(
            {
                "stage_id": stage_id,
                "stage_name": STAGE_NAMES[stage_id],
                "state": state,
                "attempt_count": attempt_count,
                "done": marker.exists(),
            }
        )
    return out


def main() -> None:
    args = _build_parser().parse_args()
    out_root = args.output_root or (args.dataset_root / DEFAULT_OUTPUT_ROOT_DIRNAME)
    setup_logging(level=args.log_level, log_path=out_root / "logs" / "run_batch.log")

    from urbangs_depth.pipeline import run_pipeline

    seqs = discover_sequences(args.dataset_root)
    if not seqs:
        raise SystemExit(f"No sequence directories with gps-fixed.csv found under {args.dataset_root}")

    if args.pilot:
        seqs = seqs[:1]
    if args.limit and args.limit > 0:
        seqs = seqs[: args.limit]

    summary: list[dict[str, object]] = []
    for seq in seqs:
        cfg = PipelineConfig(
            dataset_root=args.dataset_root,
            sequence_id=seq,
            output_root=args.output_root,
            colmap_bin=args.colmap_bin,
        )

        status = "ok"
        disposition = "completed"
        error = ""
        run_results: list[object] = []
        try:
            run_results = run_pipeline(cfg, from_stage=args.from_stage, to_stage=args.to_stage, force=args.force)
        except Exception as exc:  # pragma: no cover - integration path
            status = "error"
            disposition = "failed"
            error = str(exc)
        else:
            payload_statuses = [str(r.payload.get("status", "")) for r in run_results]
            if payload_statuses and all(item == "skipped" for item in payload_statuses):
                disposition = "fully_skipped"
            elif any(item == "skipped" for item in payload_statuses):
                disposition = "resumed"

        snapshot = _stage_snapshot(cfg.sequence_output_dir, args.from_stage, args.to_stage)
        attempted = [item for item in snapshot if item["state"] or item["done"]]
        last_attempted_stage = int(attempted[-1]["stage_id"]) if attempted else -1
        last_attempted_stage_name = "" if last_attempted_stage < 0 else STAGE_NAMES[last_attempted_stage]

        summary.append(
            {
                "sequence_id": seq,
                "status": status,
                "disposition": disposition,
                "error": error,
                "last_attempted_stage": last_attempted_stage,
                "last_attempted_stage_name": last_attempted_stage_name,
                "stage_statuses": snapshot,
                "output_dir": str(cfg.sequence_output_dir),
            }
        )

    out_root.mkdir(parents=True, exist_ok=True)
    summary_json = out_root / "batch_summary.json"
    summary_csv = out_root / "batch_summary.csv"

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sequence_id",
                "status",
                "disposition",
                "error",
                "last_attempted_stage",
                "last_attempted_stage_name",
                "output_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "sequence_id": item["sequence_id"],
                    "status": item["status"],
                    "disposition": item["disposition"],
                    "error": item["error"],
                    "last_attempted_stage": item["last_attempted_stage"],
                    "last_attempted_stage_name": item["last_attempted_stage_name"],
                    "output_dir": item["output_dir"],
                }
                for item in summary
            ]
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
