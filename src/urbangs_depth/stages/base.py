from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from urbangs_depth.config import PipelineConfig
from urbangs_depth.paths import marker_path, stage_dir, status_path
from urbangs_depth.utils import read_json


@dataclass(slots=True)
class StageContext:
    config: PipelineConfig

    @property
    def sequence_dir(self) -> Path:
        return self.config.sequence_dir

    @property
    def sequence_output_dir(self) -> Path:
        return self.config.sequence_output_dir

    def stage_output_dir(self, stage_id: int) -> Path:
        return stage_dir(self.sequence_output_dir, stage_id)


class Stage(ABC):
    stage_id: int
    name: str

    def __init__(self) -> None:
        if not hasattr(self, "stage_id") or not hasattr(self, "name"):
            raise ValueError("Stage classes must define stage_id and name")

    def output_dir(self, ctx: StageContext) -> Path:
        return ctx.stage_output_dir(self.stage_id)

    def status_file(self, ctx: StageContext) -> Path:
        return status_path(self.output_dir(ctx))

    def read_status(self, ctx: StageContext) -> dict[str, Any] | None:
        path = self.status_file(ctx)
        if not path.exists():
            return None
        try:
            payload = read_json(path)
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    def write_status(
        self,
        ctx: StageContext,
        state: str,
        attempt_count: int,
        payload: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        out = self.output_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        previous = self.read_status(ctx) or {}
        started_utc = previous.get("started_utc")
        if state == "running" or started_utc is None:
            started_utc = datetime.now(timezone.utc).isoformat()
        content = {
            "stage_id": self.stage_id,
            "name": self.name,
            "state": state,
            "attempt_count": int(attempt_count),
            "started_utc": started_utc,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "last_payload": payload or {},
            "last_error": error or "",
        }
        if state in {"completed", "error"}:
            content["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.status_file(ctx).write_text(json.dumps(content, indent=2), encoding="utf-8")

    def is_complete(self, ctx: StageContext) -> bool:
        marker_exists = marker_path(self.output_dir(ctx)).exists()
        if not marker_exists:
            return False
        status = self.read_status(ctx)
        if status is None:
            return True
        return status.get("state") == "completed"

    def mark_complete(self, ctx: StageContext, payload: dict[str, Any] | None = None) -> None:
        out = self.output_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        marker = marker_path(out)
        content = {
            "stage_id": self.stage_id,
            "name": self.name,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "payload": payload or {},
        }
        marker.write_text(json.dumps(content, indent=2), encoding="utf-8")

    def run(self, ctx: StageContext, force: bool = False) -> dict[str, Any]:
        logger = logging.getLogger(f"urbangs_depth.stage.{self.name}")
        out = self.output_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        if self.is_complete(ctx) and not force:
            logger.info("Stage %02d (%s) already complete", self.stage_id, self.name)
            return {"status": "skipped", "reason": "already_complete", "output_dir": str(out)}
        previous = self.read_status(ctx) or {}
        attempt_count = int(previous.get("attempt_count", 0)) + 1
        self.write_status(ctx, state="running", attempt_count=attempt_count)
        logger.info("Running stage %02d (%s)", self.stage_id, self.name)
        try:
            result = self._run(ctx)
        except Exception as exc:
            self.write_status(ctx, state="error", attempt_count=attempt_count, error=str(exc))
            raise
        self.mark_complete(ctx, result)
        self.write_status(ctx, state="completed", attempt_count=attempt_count, payload=result)
        logger.info("Finished stage %02d (%s)", self.stage_id, self.name)
        return {"status": "ok", "output_dir": str(out), **result}

    @abstractmethod
    def _run(self, ctx: StageContext) -> dict[str, Any]:
        raise NotImplementedError
