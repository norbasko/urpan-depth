from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from urbangs_depth.spherical import FACE_ORDER, equirect_pixel_to_ray, equirect_to_cubemap, ray_to_equirect_pixel
from urbangs_depth.stages.base import Stage, StageContext


class SphericalStage(Stage):
    stage_id = 3
    name = "spherical"

    def _run(self, ctx: StageContext) -> dict[str, object]:
        manifest_path = ctx.stage_output_dir(2) / "manifest_enu.csv"
        if not manifest_path.exists():
            raise FileNotFoundError("ENU manifest missing; run stage 2 first")

        manifest = pd.read_csv(manifest_path)
        first = manifest.iloc[0]
        img_path = ctx.sequence_dir / str(first["image_path"])

        with Image.open(img_path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)

        faces = equirect_to_cubemap(rgb, face_size=min(256, ctx.config.cube_face_size))

        out = self.output_dir(ctx)
        preview_dir = out / "cubemap_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for face in FACE_ORDER:
            Image.fromarray(faces[face]).save(preview_dir / f"preview_{face}.jpg", quality=90)

        h, w = rgb.shape[:2]
        probe_uv = np.array(
            [
                [0.0, 0.0],
                [w - 1.0, 0.0],
                [0.0, h - 1.0],
                [w - 1.0, h - 1.0],
                [w / 2.0, h / 2.0],
            ],
            dtype=np.float64,
        )
        rays = equirect_pixel_to_ray(probe_uv[:, 0], probe_uv[:, 1], width=w, height=h)
        u2, v2 = ray_to_equirect_pixel(rays, width=w, height=h)
        reproj_err = np.sqrt((u2 - probe_uv[:, 0]) ** 2 + (v2 - probe_uv[:, 1]) ** 2)

        meta = {
            "reference_frame_id": str(first["frame_id"]),
            "reference_resolution": {"width": int(w), "height": int(h)},
            "cube_preview_face_size": min(256, ctx.config.cube_face_size),
            "roundtrip_probe_error_px": [float(x) for x in reproj_err],
            "face_order": list(FACE_ORDER),
        }
        meta_path = out / "spherical_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            "spherical_meta_json": str(meta_path),
            "preview_dir": str(preview_dir),
            "max_roundtrip_error_px": float(np.max(reproj_err)),
        }
