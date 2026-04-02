from __future__ import annotations

from pathlib import Path

from urbangs_depth.config import save_config
from urbangs_depth.paths import ensure_sequence_output_tree
from urbangs_depth.stages.base import Stage, StageContext


class BootstrapStage(Stage):
    stage_id = 0
    name = "bootstrap"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        seq_dir = ctx.sequence_dir
        if not seq_dir.exists():
            raise FileNotFoundError(f"Sequence directory not found: {seq_dir}")

        out = self.output_dir(ctx)
        layout = ensure_sequence_output_tree(ctx.sequence_output_dir)
        save_config(ctx.config, out / "config_snapshot.yaml")

        expected = [
            seq_dir / ctx.config.gps_csv_name,
        ]
        missing = [str(p) for p in expected if not p.exists()]
        available_image_subdirs = [name for name in ctx.config.image_subdirs if (seq_dir / name).exists()]
        stage_folders = [str(path.relative_to(ctx.sequence_output_dir)) for path in layout["stages"]]

        (out / "folders.txt").write_text(
            "\n".join(
                [
                    f"sequence_dir={seq_dir}",
                    f"sequence_output_dir={ctx.sequence_output_dir}",
                    f"log_dir={layout['logs']}",
                    f"image_subdirs={','.join(ctx.config.image_subdirs)}",
                    f"available_image_subdirs={','.join(available_image_subdirs)}",
                    f"stage_dirs={','.join(stage_folders)}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        return {
            "sequence_dir": str(seq_dir),
            "output_dir": str(ctx.sequence_output_dir),
            "log_dir": str(layout["logs"]),
            "available_image_subdirs": available_image_subdirs,
            "missing_expected_inputs": missing,
        }
