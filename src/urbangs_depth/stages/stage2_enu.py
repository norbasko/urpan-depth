from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from urbangs_depth.geo import geodetic_to_enu, select_enu_origin, smooth_track_positions
from urbangs_depth.stages.base import Stage, StageContext


def _write_trajectory_plot(
    raw_enu: np.ndarray,
    smooth_enu: np.ndarray,
    path: Path,
    origin_mode: str,
    smoothing_window: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        from PIL import Image, ImageDraw

        canvas_w = 900
        canvas_h = 900
        margin = 80
        image = Image.new("RGB", (canvas_w, canvas_h), color="white")
        draw = ImageDraw.Draw(image)

        xy = raw_enu[:, :2]
        if smoothing_window > 1:
            xy = np.vstack([xy, smooth_enu[:, :2]])

        mins = xy.min(axis=0)
        maxs = xy.max(axis=0)
        span = np.maximum(maxs - mins, 1.0)
        scale = min((canvas_w - 2 * margin) / span[0], (canvas_h - 2 * margin) / span[1])

        def _map_points(track_xy: np.ndarray) -> list[tuple[float, float]]:
            mapped: list[tuple[float, float]] = []
            for east, north in track_xy:
                px = margin + (east - mins[0]) * scale
                py = canvas_h - margin - (north - mins[1]) * scale
                mapped.append((float(px), float(py)))
            return mapped

        draw.rectangle(
            [(margin, margin), (canvas_w - margin, canvas_h - margin)],
            outline=(210, 210, 210),
            width=2,
        )
        raw_pts = _map_points(raw_enu[:, :2])
        if len(raw_pts) >= 2:
            draw.line(raw_pts, fill=(31, 119, 180), width=4)
        start_x, start_y = raw_pts[0]
        end_x, end_y = raw_pts[-1]
        draw.ellipse([(start_x - 6, start_y - 6), (start_x + 6, start_y + 6)], fill=(44, 160, 44))
        draw.rectangle([(end_x - 6, end_y - 6), (end_x + 6, end_y + 6)], fill=(214, 39, 40))

        if smoothing_window > 1:
            smooth_pts = _map_points(smooth_enu[:, :2])
            if len(smooth_pts) >= 2:
                draw.line(smooth_pts, fill=(255, 127, 14), width=3)

        draw.text((margin, 24), f"GPS trajectory in ENU meters ({origin_mode} origin)", fill=(0, 0, 0))
        draw.text((margin, canvas_h - 48), "East (m)", fill=(0, 0, 0))
        draw.text((24, margin - 24), "North (m)", fill=(0, 0, 0))
        image.save(path)
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(raw_enu[:, 0], raw_enu[:, 1], linewidth=1.5, label="raw GPS ENU")
    ax.scatter(raw_enu[0, 0], raw_enu[0, 1], s=40, marker="o", label="start")
    ax.scatter(raw_enu[-1, 0], raw_enu[-1, 1], s=40, marker="s", label="end")
    if smoothing_window > 1:
        ax.plot(
            smooth_enu[:, 0],
            smooth_enu[:, 1],
            linewidth=2.0,
            linestyle="--",
            label=f"smoothed (window={smoothing_window})",
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(f"GPS trajectory in ENU meters ({origin_mode} origin)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


class EnuStage(Stage):
    stage_id = 2
    name = "enu"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest_path = ctx.stage_output_dir(1) / "manifest.csv"
        gps_path = ctx.stage_output_dir(1) / "gps_normalized.csv"
        if not manifest_path.exists() or not gps_path.exists():
            raise FileNotFoundError("Manifest stage outputs are missing; run stage 1 first")

        manifest = pd.read_csv(manifest_path)
        gps = pd.read_csv(gps_path)

        glat = gps["lat"].to_numpy(dtype=np.float64)
        glon = gps["lon"].to_numpy(dtype=np.float64)
        galt = gps["alt"].to_numpy(dtype=np.float64)
        ref = select_enu_origin(glat, glon, galt, mode=ctx.config.enu_origin_mode)
        g_enu_raw, _ = geodetic_to_enu(glat, glon, galt, ref["lat"], ref["lon"], ref["alt"])
        g_enu_smooth = smooth_track_positions(g_enu_raw, window=ctx.config.gps_smoothing_window)

        gps_enu = gps.copy()
        gps_enu["gps_enu_x"] = g_enu_raw[:, 0]
        gps_enu["gps_enu_y"] = g_enu_raw[:, 1]
        gps_enu["gps_enu_z"] = g_enu_raw[:, 2]
        gps_enu["gps_enu_x_smooth"] = g_enu_smooth[:, 0]
        gps_enu["gps_enu_y_smooth"] = g_enu_smooth[:, 1]
        gps_enu["gps_enu_z_smooth"] = g_enu_smooth[:, 2]
        gps_enu["enu_x_m"] = gps_enu["gps_enu_x_smooth"]
        gps_enu["enu_y_m"] = gps_enu["gps_enu_y_smooth"]
        gps_enu["enu_z_m"] = gps_enu["gps_enu_z_smooth"]

        manifest_enu = manifest.merge(
            gps_enu[
                [
                    "source_row_idx",
                    "gps_enu_x",
                    "gps_enu_y",
                    "gps_enu_z",
                    "gps_enu_x_smooth",
                    "gps_enu_y_smooth",
                    "gps_enu_z_smooth",
                    "enu_x_m",
                    "enu_y_m",
                    "enu_z_m",
                ]
            ],
            on="source_row_idx",
            how="left",
        )
        if manifest_enu[["enu_x_m", "enu_y_m", "enu_z_m"]].isna().any().any():
            raise RuntimeError("Manifest rows are missing ENU coordinates after GPS merge")

        out = self.output_dir(ctx)
        manifest_enu_path = out / "manifest_enu.csv"
        gps_enu_path = out / "gps_enu.csv"
        anchor_path = out / "enu_anchor.json"
        trajectory_plot_path = out / "gps_trajectory_xy.png"

        manifest_enu.to_csv(manifest_enu_path, index=False)
        gps_enu.to_csv(gps_enu_path, index=False)
        anchor_payload = {
            "lat": ref["lat"],
            "lon": ref["lon"],
            "alt": ref["alt"],
            "mode": ctx.config.enu_origin_mode,
            "gps_smoothing_window": int(ctx.config.gps_smoothing_window),
        }
        if "source_index" in ref:
            anchor_payload["source_index"] = int(ref["source_index"])
        anchor_path.write_text(json.dumps(anchor_payload, indent=2), encoding="utf-8")
        _write_trajectory_plot(
            raw_enu=g_enu_raw,
            smooth_enu=g_enu_smooth,
            path=trajectory_plot_path,
            origin_mode=ctx.config.enu_origin_mode,
            smoothing_window=int(ctx.config.gps_smoothing_window),
        )

        raw_span = np.ptp(g_enu_raw, axis=0)
        smooth_span = np.ptp(g_enu_smooth, axis=0)
        return {
            "manifest_enu_csv": str(manifest_enu_path),
            "gps_enu_csv": str(gps_enu_path),
            "anchor_json": str(anchor_path),
            "trajectory_plot_png": str(trajectory_plot_path),
            "enu_span_m": {"x": float(smooth_span[0]), "y": float(smooth_span[1]), "z": float(smooth_span[2])},
            "gps_raw_span_m": {"x": float(raw_span[0]), "y": float(raw_span[1]), "z": float(raw_span[2])},
        }
