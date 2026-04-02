from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from urbangs_depth.config import PipelineConfig
from urbangs_depth.stages.base import StageContext
from urbangs_depth.utils import append_progress_note


@dataclass(slots=True)
class StageResult:
    stage_id: int
    stage_name: str
    payload: dict[str, object]


def _stage_class(stage_id: int):
    if stage_id == 0:
        from urbangs_depth.stages.stage0_bootstrap import BootstrapStage

        return BootstrapStage
    if stage_id == 1:
        from urbangs_depth.stages.stage1_manifest import ManifestStage

        return ManifestStage
    if stage_id == 2:
        from urbangs_depth.stages.stage2_enu import EnuStage

        return EnuStage
    if stage_id == 3:
        from urbangs_depth.stages.stage3_spherical import SphericalStage

        return SphericalStage
    if stage_id == 4:
        from urbangs_depth.stages.stage4_sfm import SfMStage

        return SfMStage
    if stage_id == 5:
        from urbangs_depth.stages.stage5_sim3 import Sim3Stage

        return Sim3Stage
    if stage_id == 6:
        from urbangs_depth.stages.stage6_dense import DenseStage

        return DenseStage
    if stage_id == 7:
        from urbangs_depth.stages.stage7_raycast import RaycastStage

        return RaycastStage
    if stage_id == 8:
        from urbangs_depth.stages.stage8_validation import ValidationStage

        return ValidationStage
    raise KeyError(stage_id)


def run_pipeline(
    config: PipelineConfig,
    from_stage: int = 0,
    to_stage: int = 8,
    force: bool = False,
) -> list[StageResult]:
    logger = logging.getLogger("urbangs_depth.pipeline")
    if from_stage < 0 or to_stage > 8 or from_stage > to_stage:
        raise ValueError("Invalid stage range")

    ctx = StageContext(config=config)
    config.sequence_output_dir.mkdir(parents=True, exist_ok=True)

    progress_file = config.sequence_output_dir / "progress_notes.md"
    results: list[StageResult] = []

    logger.info(
        "Running sequence %s from stage %02d to %02d",
        config.sequence_id,
        from_stage,
        to_stage,
    )

    for sid in range(from_stage, to_stage + 1):
        stage = _stage_class(sid)()
        logger.info("Starting stage %02d (%s)", sid, stage.name)
        payload = stage.run(ctx, force=force)
        results.append(StageResult(stage_id=sid, stage_name=stage.name, payload=payload))

        if payload.get("status") == "skipped":
            note = f"skipped ({stage.name}): already complete"
            logger.info("Skipped stage %02d (%s): already complete", sid, stage.name)
        else:
            note = f"completed ({stage.name}): {payload.get('status', 'ok')}"
            logger.info("Completed stage %02d (%s)", sid, stage.name)
        append_progress_note(progress_file, sid, note)

    return results
