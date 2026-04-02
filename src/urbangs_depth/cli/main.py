from __future__ import annotations

import argparse
import json
from pathlib import Path

from urbangs_depth.config import build_config
from urbangs_depth.logging_utils import setup_logging


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="urpan-depth metric depth pipeline")
    p.add_argument("--config", type=Path, default=None, help="YAML sequence config")
    p.add_argument("--dataset-root", type=Path, default=None)
    p.add_argument("--sequence-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--from-stage", type=int, default=0)
    p.add_argument("--to-stage", type=int, default=8)
    p.add_argument("--force", action="store_true")
    p.add_argument("--colmap-bin", type=str, default=None)
    p.add_argument("--cube-face-size", type=int, default=None)
    p.add_argument("--sequential-overlap", type=int, default=None)
    p.add_argument("--quicklook-frames", type=int, default=None)
    p.add_argument("--log-level", type=str, default=None)
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        cfg = build_config(
            config_path=args.config,
            overrides={
                "dataset_root": args.dataset_root,
                "sequence_id": args.sequence_id,
                "output_root": args.output_root,
                "colmap_bin": args.colmap_bin,
                "cube_face_size": args.cube_face_size,
                "sequential_overlap": args.sequential_overlap,
                "max_quicklook_frames": args.quicklook_frames,
                "log_level": args.log_level,
            },
        )
    except ValueError as exc:
        parser.error(str(exc))

    setup_logging(level=cfg.log_level, log_path=cfg.sequence_log_dir / "run_sequence.log")

    from urbangs_depth.pipeline import run_pipeline

    results = run_pipeline(
        config=cfg,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        force=args.force,
    )

    print(
        json.dumps(
            [
                {
                    "stage_id": r.stage_id,
                    "stage_name": r.stage_name,
                    "result": r.payload,
                }
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
