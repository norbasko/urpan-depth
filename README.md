# urpan-depth Metric Depth Pipeline

Resumable Python pipeline for metric radial depth estimation from full-sphere GoPro MAX street panoramas.

## What It Produces (per frame)
1. Native-resolution equirectangular radial range map (`float32`, meters)
2. Valid/invalid mask (`uint8`, 0/1 in the canonical bundle)
3. Confidence and hit metadata (`float32`/`uint8`, [0, 1])
4. Metric camera pose aligned to GPS (ENU frame)
5. QC report and quicklook visualizations

## Core Design
- Input: sequence folder with panorama frames in `fixed/` or `panorama/`
- GPS: `gps-fixed.csv` with columns `timestamp,lat,lon,alt,speed,speed3d`
- Optional GIS: `buildings.geojson`
- SfM: COLMAP sequential matching on cubemap faces derived from each equirect panorama
- Metric scale: post-hoc Sim(3) / Umeyama alignment from SfM trajectory to GPS ENU
- Dense geometry: COLMAP patch-match + fusion + mesh selection with subsequence mesh fallback
- Final depth: mesh-first native-resolution raycasting with point-cloud fallback at exact source resolution
- Canonical render artifact: one `.depth_bundle.npz` per frame with depth, valid mask, confidence, hit type, and confidence components
- Resumable stages with completion markers and deterministic output folders

## Install
```bash
python3 -m pip install -e '.[dev]'
```

Optional COLMAP Python bindings:
```bash
python3 -m pip install -e '.[dev,colmap]'
```

Milestone 0 also supports running the repo-local scripts directly without installing the package first.

## Sequence Config
Example config lives at `configs/sequence.example.yaml` and is prefilled for the documented dataset root:

```bash
python scripts/run_sequence.py --config configs/sequence.example.yaml --help
```

## Run a Pilot Sequence
```bash
urpan-depth \
  --dataset-root /data \
  --sequence-id GS000123 \
  --from-stage 0 \
  --to-stage 8
```

If COLMAP is not on PATH:
```bash
urpan-depth \
  --dataset-root /data \
  --sequence-id GS000123 \
  --colmap-bin /opt/colmap/bin/colmap
```

Direct script entrypoint from a source checkout:
```bash
python scripts/run_sequence.py \
  --dataset-root /mnt/vision/data/kaust \
  --sequence-id GS010001 \
  --from-stage 0 \
  --to-stage 0
```

## Run One Stage
```bash
urpan-depth-stage \
  --dataset-root /data \
  --sequence-id GS000123 \
  --stage 5
```

## Batch Runner
```bash
urpan-depth-batch \
  --dataset-root /data \
  --from-stage 0 \
  --to-stage 8
```

Pilot-only batch (first discovered sequence):
```bash
urpan-depth-batch --dataset-root /data --pilot
```

## Milestones and Stages
- `0 bootstrap`: config snapshot, input preflight, output setup
- `1 manifest`: normalized frame/GPS manifest
- `2 enu`: GPS -> local ENU conversion
  Outputs raw `gps_enu_x/y/z`, optional smoothed ENU coordinates, anchor metadata, and a trajectory plot in meters.
- `3 spherical`: pixel/lon-lat/ray conversions, seam-safe equirectangular geometry, and cubemap preview
- `4 sfm`: COLMAP sequential SfM from virtual cubemap faces, sparse-model export, and panorama pose recovery
- `5 sim3`: robust post-hoc Umeyama/Sim(3) alignment to GPS with stationary-frame filtering and baseline gating
- `6 dense`: COLMAP dense MVS + fused metric geometry, confidence proxying, and mesh backend selection
- `7 raycast`: backend-driven mesh-first native-resolution depth bundle rendering with point-cloud fallback, seam diagnostics, and quicklooks
- `8 validation`: PASS/WARN QC reporting with reprojection, GPS consistency, GIS line-of-sight sanity, frame flags, and quicklooks
- `9 batch`: implemented as CLI batch orchestration (`urpan-depth-batch`)

## Output Layout
For sequence `GS000123`:
```text
<dataset_root>/urpan_depth_outputs/GS000123/
  logs/
    run_sequence.log
  00_bootstrap/
  01_manifest/
  02_enu/
    gps_trajectory_xy.png
  03_spherical/
  04_sfm/
  05_sim3/
  06_dense/
  07_raycast/
  08_validation/
  depth_bundle/
    *.depth_bundle.npz
  depth_exr/                  # optional
  confidence_exr/             # optional
  mask_png/                   # optional
  depth_index.csv
  flagged_frames.csv
  qc_report.json
  qc_report.md
  quicklooks/
    stage7/*.png
    stage8/*.png
  progress_notes.md
```

## Resumability
- Each stage writes `.done.json` marker.
- Each stage also writes `status.json` with `running|completed|error` state and attempt counts.
- Re-running without `--force` skips completed stages.
- Stage 7 also skips already-rendered `depth_bundle` outputs when re-entered mid-run.

## Validation Checks
- Reprojection consistency: adjacent-frame depth consistency after 3D reprojection
- GPS trajectory consistency: residuals and path-length comparison between metric camera centers and ENU GPS
- GIS building sanity (if `buildings.geojson` exists): near-horizon ray/depth comparison against building footprint intersections
- Frame-level QC flags: low coverage/confidence, seam mismatch, reprojection weakness, fallback overuse, optional no-hit warnings

## Testing
```bash
pytest
```

Unit tests include:
- ENU conversion
- ENU origin selection and stage-2 diagnostic artifacts
- Equirectangular seam, horizon, and zenith/nadir spherical mapping checks
- Sim(3) estimation
- Spherical ray generation and roundtrip
- Point-cloud raycasting basics
- Raycast bundle generation, seam diagnostics, and root-level render index
- Dense geometry backend selection and PASS/WARN QC reporting

## Notes
- COLMAP is required for stages 4 and 6.
- `trimesh` is the default Stage 7 ray backend; the renderer is structured behind a backend abstraction for later replacement.
- Final output is not a low-resolution monocular network depth; depth is rendered from reconstructed geometry at full panorama resolution.
- The recommended image source for this dataset is `fixed/`, paired with `gps-fixed.csv`.
