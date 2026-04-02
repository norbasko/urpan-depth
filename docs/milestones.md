# Milestone Progress Notes

- M0 bootstrap: Implemented resumable stage framework (`.done.json` markers), YAML config loading, repo-local CLI wrappers, file-backed logging, and deterministic output folders.
  Validation: executed on pilot sequence `/tmp/urbangs_pilot/GS000001`; stage succeeded, direct `scripts/run_sequence.py --help` worked, and re-run skipped as expected.
- M1 manifest: Implemented `gps-fixed.csv` ingestion, `fixed/`-preferred frame resolution, row-level validation, and normalized manifest/GPS outputs.
  Validation: stage output writes `manifest.csv`, `gps_normalized.csv`, and summary JSON with frame counts, GPS coverage, and dropped-row reasons.
- M2 ENU conversion: Implemented configurable ENU origin selection, raw and optionally smoothed GPS ENU export, and a trajectory diagnostic plot.
  Validation: unit tests cover known synthetic ENU offsets; stage output writes `manifest_enu.csv`, `gps_enu.csv`, `enu_anchor.json`, and `gps_trajectory_xy.png`.
- M3 spherical geometry: Implemented pixel<->lon/lat<->ray conversions, explicit seam wrapping, and cubemap conversion utilities.
  Validation: synthetic tests cover horizontal center-row rays, seam wrapping, zenith/nadir behavior, and roundtrip checks.
- M4 COLMAP panorama SfM wrapper: Implemented virtual cubemap view generation, sequential COLMAP matching/mapping, sparse-model selection, panorama pose export, and recovery-ratio validation.
  Validation: mocked COLMAP integration tests verify sparse-model handling, pose export, and recovery-threshold enforcement; real COLMAP execution remains blocked here because `colmap` is not installed.
- M5 GPS Sim(3) alignment: Implemented robust post-hoc Umeyama alignment with stationary-frame filtering, RANSAC/Huber fitting, minimum-baseline checks, and metric pose export.
  Validation: synthetic tests verify outlier rejection and stage-level filtering/baseline behavior; pose-prior mapper remains optional and experimental behind config.
- M6 dense MVS + mesh: Implemented metric fused point cloud export, geometry stats, proxy/native confidence handling, global mesh evaluation, and subsequence mesh fallback selection.
  Validation: synthetic dense-stage tests verify geometry stats, confidence output, and subsequence mesh selection; real COLMAP dense execution remains blocked here because `colmap` is not installed.
- M7 native-resolution raycasting: Implemented backend-driven chunked mesh-first equirectangular raycasting with point-cloud fallback, per-frame `depth_bundle.npz` outputs, seam diagnostics, and Stage 7 quicklooks at exact source resolution.
  Validation: synthetic raycasting tests verify exact bundle dimensions, mesh hits, point-cloud fallback, seam metric behavior, and root-level depth index output.
- M8 validation suite: Implemented PASS/WARN QC reporting with reprojection consistency, GPS path-length checks, GIS line-of-sight sanity, root-level frame flagging, QC reports, and Stage 8 quicklooks.
  Validation: synthetic validation tests verify reprojection consistency, GIS ray-footprint distance logic, flagged-frame output, root-level QC artifacts, and PASS/WARN status reporting.
- M9 batch runner: Enhanced batch CLI with per-stage `status.json`, last-attempted-stage reporting, and resumable sequence disposition summaries.
  Validation: synthetic batch tests verify `fully_skipped`, `resumed`, and `failed` dispositions plus last-attempted-stage reporting.

## Validation Status
- Date: 2026-03-16
- Unit tests: `35 passed` (`pytest` in the `urpan-depth` conda environment)
- Pilot smoke run:
  - Real staged execution validated for milestones 0-3.
  - Synthetic artifact-based staged execution validated for milestones 5, 7, 8.
  - Batch runner validated on pilot sequence discovery/execution path.
- Outstanding integration dependency: COLMAP runtime required to execute milestones 4 and 6 end-to-end on a real pilot sequence in this environment.
