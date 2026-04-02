from __future__ import annotations

import json

from urbangs_depth.manifest import build_manifest
from urbangs_depth.stages.base import Stage, StageContext


class ManifestStage(Stage):
    stage_id = 1
    name = "manifest"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest, gps, summary = build_manifest(
            sequence_dir=ctx.sequence_dir,
            image_subdirs=ctx.config.image_subdirs,
            image_extensions=ctx.config.image_extensions,
            gps_csv_name=ctx.config.gps_csv_name,
        )

        out = self.output_dir(ctx)
        manifest_path = out / "manifest.csv"
        gps_path = out / "gps_normalized.csv"
        summary_path = out / "summary.json"

        manifest.to_csv(manifest_path, index=False)
        gps.to_csv(gps_path, index=False)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "manifest_csv": str(manifest_path),
            "gps_csv": str(gps_path),
            "summary_json": str(summary_path),
            "frame_count": int(len(manifest)),
            "dropped_rows": int(summary["dropped_rows"]["total"]),
        }
