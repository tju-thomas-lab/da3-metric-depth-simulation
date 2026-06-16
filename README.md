# DA3 Metric Depth Simulation Harness

Project page: https://tju-thomas-lab.github.io/da3-metric-depth-simulation/

Repository: https://github.com/tju-thomas-lab/da3-metric-depth-simulation

This project creates controlled rendered inputs for testing whether Depth Anything 3 can be calibrated into accurate metric depth for small motion measurement.

The first target is intentionally simple: a cube phantom at linac isocenter, a GoPro-like calibrated pinhole camera orbiting around that point, and millimeter-scale cube translations. The simulator writes RGB frames for DA3, exact metric z-depth ground truth, object masks, normals, camera matrices, and debug panels for every frame.

## Why start this way

The calibration question has to separate renderer truth from model behavior.

1. Validate camera intrinsics and extrinsics in a synthetic setup.
2. Render a cube with exact per-pixel depth and known millimeter translations.
3. Run DA3 on the RGB frames.
4. Compare DA3 depth to ground truth before and after scale/offset calibration.
5. Repeat with harder scene geometry and motion: respiratory trajectories, then SMPL-style patient meshes.

## Current outputs

Run:

```bash
PYTHONPATH=src python3 scripts/run_cube_sequence.py
```

By default, positive motion moves the cube toward the camera optical axis for each orbit angle. That makes the first smoke test easy to interpret: a `+5 mm` commanded motion should produce an approximately `-5 mm` depth change on stable visible cube pixels. World-axis motions are also available with `--motion-axis x`, `y`, or `z`.

This writes `outputs/cube_sequence/` with:

- `*_rgb.png`: rendered input image for DA3
- `*_depth_m.npy`: exact float32 ground-truth camera z-depth in meters
- `*_depth_mm.png`: ground-truth camera z-depth in uint16 millimeters
- `*_mask.png`: cube mask
- `*_normal.png`: world-space surface normal visualization
- `*_depth_vis.png`: colored ground-truth depth
- `*_debug_panel.png`: RGB/depth/mask/normal panel for each frame
- `contact_sheet_debug_panel.png`: sequence overview
- `metadata.json`: intrinsics, extrinsics, cube pose, units, and file paths

## Camera model

The first implementation uses an ideal rectilinear OpenCV-style pinhole camera:

- camera coordinates: `x` right, `y` down, `z` forward
- depth definition: `z` along the optical axis, not Euclidean ray distance
- default resolution: `960 x 540`
- default horizontal FOV: `92 deg`

Real GoPro footage will need lens distortion handling. For the metric test, the cleanest path is:

1. Calibrate the GoPro with OpenCV.
2. Either undistort images before DA3 and use the rectified pinhole intrinsics here, or add the calibrated distortion model to the renderer.
3. Keep all DA3 comparisons in the same camera frame as the ground truth.

## Evaluating DA3 predictions

Run the local DA3 metric model on the simulated frames:

```bash
PYTHONPATH=src python3 scripts/run_da3_metric_sequence.py \
  --sequence-dir outputs/cube_sequence \
  --out outputs/da3_metric_cube
```

Once DA3 predictions are available as `.npy` meters or uint16 PNG millimeters:

```bash
PYTHONPATH=src python3 scripts/evaluate_depth_prediction.py \
  --gt-depth outputs/cube_sequence/angle_000p00_move_p000p00mm_depth_m.npy \
  --pred-depth path/to/da3_prediction.npy \
  --mask outputs/cube_sequence/angle_000p00_move_p000p00mm_mask.png \
  --out outputs/eval/example_metrics.json \
  --affine-calibrate
```

Metrics are reported in millimeters:

- MAE
- RMSE
- bias
- 95th percentile absolute error
- valid pixel count

`--affine-calibrate` fits `metric_depth = scale * prediction + offset` on the selected mask. For a real test, fit calibration on one subset of frames and report metrics on held-out motions/camera angles.

## Motion response plot

For the ground-truth sequence:

```bash
PYTHONPATH=src python3 scripts/analyze_motion_response.py \
  --sequence-dir outputs/cube_sequence \
  --depth-kind gt
```

For DA3 outputs named by frame stem:

```bash
PYTHONPATH=src python3 scripts/analyze_motion_response.py \
  --sequence-dir outputs/cube_sequence \
  --depth-kind pred \
  --pred-dir path/to/da3_depths
```

This writes a plot of median masked depth change versus commanded phantom motion. This is the first-order answer to whether small known motions remain measurable after rendering and depth inference.

Evaluate every frame in a sequence:

```bash
PYTHONPATH=src python3 scripts/evaluate_sequence_predictions.py \
  --sequence-dir outputs/cube_sequence \
  --pred-dir outputs/da3_metric_cube \
  --out outputs/eval/da3_metric_cube_resized \
  --resize-pred-to-gt
```

The current comparison resizes DA3 predictions back to the simulator frame. For final benchmark numbers, compare in the exact DA3 preprocessed camera frame instead of using this convenience resize.

## Planned extensions

- Per-frame motion metrics: compare measured depth change against known millimeter translations, not only absolute depth.
- Calibration train/test splits by camera angle and motion amplitude.
- Distorted GoPro rendering using calibrated radial/tangential coefficients.
- Textured couch, gantry/room background, and ArUco/checkerboard reference objects.
- Respiratory motion curves applied to deformable meshes.
- SMPL or patient-surface mesh renderer with ground-truth dense correspondence and per-region motion metrics.
