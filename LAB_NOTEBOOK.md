# DA3 Metric Depth Lab Notebook

## Project Aim

Test whether Depth Anything 3 can be calibrated or used in a multi-view setting to provide accurate metric depth and 3D position measurements for small patient-like motions.

The motivating clinical setup is a GoPro-style camera mounted on or near a linear accelerator. The immediate experimental question is:

> How many camera views of a simple cube phantom are needed to accurately predict its 3D position, and does adding viewpoints improve over a single top-down or single fixed view?

Longer-term experiments will replace the cube with deformable breathing geometry, including SMPL-like patient meshes and respiratory motion trajectories.

---

## Reader's Guide And Current Interpretation

This notebook is a running experimental record. It is not just a software log. The scientific question is whether Depth Anything 3 can be used as a measuring instrument for small physical motion, not just whether it can make visually plausible depth maps.

The real-world analogy is:

- A patient, phantom, or treatment couch is observed by one or more calibrated cameras.
- The true motion may be only a few millimeters.
- We want to know whether DA3 depth maps preserve that motion accurately enough to support measurement.
- The simulation gives us the thing we do not have in real video: exact ground truth for camera calibration, object position, and surface depth.

The experiments progress from simplest to more realistic:

1. A single cube in a clean synthetic scene.
2. A cube on a treatment couch with a static room/floor reference.
3. A curved torso-like object with breathing deformation.
4. Later work should replace the analytic torso with a real patient or SMPL-like mesh.

The most important distinction in this notebook is between two kinds of motion:

- **Camera-frame motion** (`camera_z`): motion is defined relative to each camera's optical axis. This is useful for testing one view at a time, but it is not a physically shared multi-view motion when different cameras are grouped together.
- **World-frame motion** (`x`, `y`, `z`): motion is defined in the shared treatment-room coordinate system. This is the correct setup for multi-view experiments because every camera sees the same physical object state.

This distinction changes how some early results should be interpreted. The first experiments using `camera_z` are valid as single-view depth-response tests, but nonzero `camera_z` motion should not be used to form multi-view groups, because each camera would be seeing a different implied object position. Later experiments correct this by using shared world-`z` motion.

## Current Best Result

The current best-case result is Experiment 010.

Using `DA3NESTED-GIANT-LARGE-1.1`, selected compact camera groups, known camera poses, a simple cube phantom, and shared world-`z` motion:

| Quantity | Result |
|---|---:|
| Motion range tested | `-5` to `+5 mm` |
| Best 4-view motion MAE | `0.86 mm` |
| Best 6-view motion MAE | `0.52 mm` |
| Best 8-view motion MAE | `0.51 mm` |
| Full 19-view motion MAE | `4.19 mm` |

The strongest tested range is a compact calibrated `4-8` view group. Adding all `19` views across the full half-orbit is worse than the best compact subsets.

The more realistic couch/floor cube setup gives:

| Quantity | Result |
|---|---:|
| Motion range tested | `-10` to `+10 mm` |
| Motion MAE | `1.55 mm` |
| Motion RMSE | `1.97 mm` |
| Maximum absolute motion error | `3.66 mm` |

The analytic breathing torso gives:

| Quantity | Result |
|---|---:|
| Motion range tested | `-5` to `+5 mm` |
| Motion MAE | `2.18 mm` |
| Ground-truth estimator floor | `1.34 mm` |

The torso result is limited partly by the measurement method itself. A global median surface-height estimator is not ideal for curved, deforming anatomy.

Experiment 011 shows that this best-case performance currently depends on known calibrated extrinsics. Withholding the extrinsics and letting DA3 infer camera geometry increased the best tested 8-view motion MAE from `0.51 mm` to `3.00 mm`, and increased the 4-view motion MAE from `0.86 mm` to `17.42 mm`.

## Experiment Map

| Experiment | Real-World Question | Simplified Test | Main Lesson |
|---|---|---|---|
| 001 | Can we create known ground truth? | Render a cube with exact camera/depth metadata | The simulator provides exact RGB, depth, masks, and poses. |
| 002 | Is one DA3 metric depth map enough? | Monocular DA3 on cube frames | No. Single-frame metric depth has too much bias/variation for millimeter motion. |
| 003 | Can depth maps become 3D position estimates? | Rough cube-center estimate from masked depth | The first estimator was too crude; estimator error matters. |
| 004 | Does a treatment-room-like scene change behavior? | Cube on couch, static floor/background | More realistic context helps the setup but monocular DA3 is still not enough. |
| 005 | Does the correct multi-view DA3 model help? | Nested DA3 on cube views | Yes. Four known-pose views greatly improve masked depth accuracy. |
| 006 | Does nested DA3 still help in the couch scene? | Nested DA3 on couch/cube views | Yes, but the realistic scene is harder than the isolated cube. |
| 007 | Should we use as many views as possible? | 19 views over 180 degrees, subset sweep | No. View selection matters; compact compatible views can beat all views. |
| 008 | What is the current best-case mm motion error? | Best four views, shared world-`z` cube motion | Best current result: `0.69 mm` motion MAE. |
| 009 | Does the method transfer to patient-like deformation? | Analytic breathing torso | Promising but harder; needs ROI/correspondence metrics. |
| 010 | How does motion error scale with camera count? | Motion curves for 1, 2, 3, 4, 6, 8, 12, and 19 cameras | Compact calibrated `4-8` view groups are best; one view and all views are worse. |
| 011 | Can model-derived poses replace calibrated extrinsics? | Same images with known poses vs no supplied extrinsics | No for this setup; known extrinsics are essential for the sub-millimeter result. |

## Retrospective Review Of Earlier Experiments

### Why The Monocular Metric Results Were Poor

The early monocular `DA3METRIC-LARGE` experiments tested whether a single RGB image could directly produce metric depth accurate enough for millimeter motion measurement. It did not. The model often had a large absolute scale bias and frame-to-frame fluctuations larger than the commanded motion.

This is not surprising in retrospect. Monocular metric depth has to infer scale from image statistics. A synthetic cube or couch scene is outside the natural-image distribution DA3 was trained on, and a small cube occupies relatively few pixels. A few millimeters of true motion is a tiny signal compared with the model's ordinary single-frame depth uncertainty.

### Why Nested Multi-View Helped

The nested model can use several camera views of the same scene state. When known camera poses are supplied, the model receives geometric constraints that the monocular model does not have. In the simple cube test, four nested views reduced raw masked depth MAE from roughly `168 mm` for monocular DA3 to about `17.5 mm`, and the best selected four-view world-motion setup measured `±5 mm` motion with `0.69 mm` MAE.

This suggests the useful path is not "DA3 as a single-frame rangefinder." The useful path is "DA3 as a multi-view geometry engine, with known calibration and differential motion measurement."

### Why More Views Did Not Always Help

Experiment 007 showed that adding views across a full `180 deg` orbit can make results worse. The best subset was a compact group of four views (`120, 130, 140, 150 deg`), while all 19 views from `0` to `180 deg` degraded substantially.

The likely reason is not only model capacity. It is also geometry:

- Wide-baseline views see different faces of the cube.
- A simple cube is symmetric and has repeated texture, so opposite-side views can be ambiguous.
- Across `180 deg`, the object appearance changes from one side to the opposite side, which may be less compatible with DA3's learned multi-view assumptions.
- Some added views may contribute conflicting surface evidence rather than helpful triangulation.

This means the optimal clinical camera layout may involve a small number of well-chosen compatible views rather than as many views as possible.

### Why World-Frame Motion Matters

The earliest motion tests used `camera_z` because it made a single-view depth response easy to interpret: move the cube toward the camera and the depth should decrease. That is a reasonable one-camera smoke test.

However, multi-view experiments require all cameras to observe the same physical state. If `camera_z` is defined separately for each camera, then a `+5 mm` displacement means a different world-space displacement for every camera. Grouping those images together would ask the nested model to reconcile views that do not correspond to the same object pose.

Experiment 008 corrected this by using world-`z` motion. This likely explains why the best-case motion result became much cleaner and more physically meaningful.

---

## Experiment 001: Synthetic Cube Phantom Renderer

**Date:** 2026-05-20  
**Status:** Complete initial renderer and debug outputs

### Purpose

Build a controlled simulation where the camera calibration, cube position, cube motion, and per-pixel ground-truth depth are known exactly.

This gives us a ground-truth test bed before introducing DA3 uncertainty.

### Plain-Language Narrative

This experiment builds the ruler. Before testing DA3, we need a world where the true answer is known exactly. The cube is a simple stand-in for a calibration phantom. The renderer produces the RGB image that DA3 will see, but it also records the true depth at every pixel and the true cube position in the treatment-room coordinate system.

In real measurements, we usually cannot know the exact 3D surface position of a patient from a camera image alone. In simulation, we can. That lets us ask whether DA3 is measuring the same geometry that we know we rendered.

### Setup

- Renderer: analytic ray-box intersection
- Phantom: cube
- Cube size: `0.24 m`
- Camera model: ideal OpenCV-style pinhole
- Camera coordinates: `x` right, `y` down, `z` forward
- Depth definition: camera optical-axis `z` depth, not Euclidean ray distance
- Render resolution: `960 x 540`
- Horizontal FOV: `92 deg`
- Focal length: `fx = fy = 463.53 px`
- Principal point: `cx = 479.5`, `cy = 269.5`
- Camera orbit angles: `0, 15, 30, 45 deg`
- Cube motions: `-5, -2, 0, +2, +5 mm`
- Default motion axis: `camera_z`

Positive `camera_z` motion means the cube moves toward the camera. Therefore, the expected depth change is negative for positive motion.

Retrospective note: `camera_z` is useful for single-view depth-response tests, but it should not be used for nonzero multi-view motion groups. Multi-view groups need shared world-frame motion so every camera observes the same physical cube position.

### Generated Outputs

- RGB renders: `outputs/cube_sequence/*_rgb.png`
- Ground-truth float depth: `outputs/cube_sequence/*_depth_m.npy`
- Ground-truth uint16 depth: `outputs/cube_sequence/*_depth_mm.png`
- Cube masks: `outputs/cube_sequence/*_mask.png`
- Surface normal visualizations: `outputs/cube_sequence/*_normal.png`
- Per-frame debug panels: `outputs/cube_sequence/*_debug_panel.png`
- Metadata: `outputs/cube_sequence/metadata.json`

### Figure: Renderer Contact Sheet

![Cube sequence debug contact sheet](outputs/cube_sequence/contact_sheet_debug_panel.png)

### Figure: Ground-Truth Motion Response

![Ground-truth cube depth response](outputs/cube_sequence/motion_response_gt.png)

### Interpretation

The renderer produces coherent RGB, depth, mask, and normal debug outputs. The ground-truth motion response behaves as expected: moving the cube toward the camera decreases median cube depth, and moving it away increases median cube depth.

Some small deviations from exact `1:1` response are expected because the visible cube surface and mask change slightly with motion and view angle.

---

## Experiment 002: Run DA3 Metric Model On Synthetic Cube Frames

**Date:** 2026-05-20  
**Status:** Complete first monocular DA3 run

### Purpose

Run Depth Anything 3 on the synthetic cube RGB frames and compare the raw predicted metric depth against known ground truth.

This is an early monocular baseline. It does not yet test the nested multi-view model.

**Important correction:** this experiment used `DA3METRIC-LARGE`, which is the monocular metric DA3 model. It is real DA3 output, but it is not the correct model for testing whether DA3's nested multi-view architecture improves 3D prediction from multiple viewpoints. For the multi-view question, the target model is `DA3NESTED-GIANT-LARGE` or `DA3NESTED-GIANT-LARGE-1.1`.

### Plain-Language Narrative

This experiment asks whether one DA3 depth map from one camera image is already good enough to measure a cube moving by a few millimeters.

This corresponds to the simplest possible clinical setup: one camera, one image per time point, and no multi-view geometry. If this worked, the rest of the project would be simpler. The result shows it does not work well enough. The monocular model can produce plausible metric depth, but the small millimeter signal is buried under single-frame depth bias and frame-to-frame variation.

The result is still useful because it defines the baseline that nested multi-view DA3 must beat.

### Model

- Model: `depth-anything/DA3METRIC-LARGE`
- Mode: monocular metric depth
- Device: CUDA GPU
- Input render resolution: `960 x 540`
- DA3 processed resolution: `504 x 280`
- Output directory: `outputs/da3_metric_cube`

### Command

```bash
PYTHONPATH=src python3 scripts/run_da3_metric_sequence.py \
  --sequence-dir outputs/cube_sequence \
  --out outputs/da3_metric_cube
```

### Output Files

- DA3 depth predictions: `outputs/da3_metric_cube/*.npy`
- DA3 uint16 depth PNGs: `outputs/da3_metric_cube/*_depth_mm.png`
- DA3 depth visualizations: `outputs/da3_metric_cube/*_depth_vis.png`
- DA3 metadata: `outputs/da3_metric_cube/metadata.json`

### Absolute Depth Comparison

DA3 predictions were resized back to the simulator resolution for this first debug comparison. This is acceptable for a quick diagnostic but should not be treated as final benchmark methodology.

Raw DA3 metric depth:

| Metric | Value |
|---|---:|
| Mean MAE | `167.8 mm` |
| Mean RMSE | `171.5 mm` |
| Mean bias | `-167.8 mm` |
| Max frame p95 absolute error | `277.3 mm` |

Per-frame affine calibrated DA3 depth:

| Metric | Value |
|---|---:|
| Mean MAE | `14.9 mm` |
| Mean RMSE | `21.1 mm` |
| Mean bias | `0.0 mm` |
| Max frame p95 absolute error | `68.2 mm` |

### Figure: Raw DA3 Motion Response

![Raw DA3 cube depth response](outputs/da3_metric_cube/motion_response_pred_raw.png)

### Figure: Example Raw Error Map

Frame: `angle_000p00_move_p000p00mm`

![Raw DA3 error map](outputs/eval/da3_metric_cube_resized/angle_000p00_move_p000p00mm_error.png)

### Figure: Example Per-Frame Affine-Calibrated Error Map

Frame: `angle_000p00_move_p000p00mm`

![Affine-calibrated DA3 error map](outputs/eval/da3_metric_cube_resized_affine/angle_000p00_move_p000p00mm_error.png)

### Interpretation Of `motion_response_pred_raw.png`

The graph plots median DA3-predicted cube depth change versus commanded cube motion.

- `x-axis`: known cube motion in millimeters
- `y-axis`: median DA3-predicted depth change in millimeters, relative to the `0 mm` frame for the same orbit angle
- Each colored line: one camera orbit angle

For an ideal metric depth sensor, the lines should be approximately straight and downward sloping:

```text
-5 mm motion away/toward convention -> approximately opposite signed depth change
+5 mm toward camera                 -> approximately -5 mm depth change
```

The observed raw DA3 response is not monotonic and not consistently signed. Predicted changes are often much larger than the commanded `2-5 mm` motions.

Examples:

| Angle | Motion | Expected Trend | Observed Median DA3 Change |
|---:|---:|---|---:|
| `0 deg` | `+5 mm` | depth should decrease | `-8.3 mm` |
| `15 deg` | `+5 mm` | depth should decrease | `+5.0 mm` |
| `30 deg` | `+2 mm` | depth should decrease | `+14.5 mm` |
| `45 deg` | `+5 mm` | depth should decrease | `-24.5 mm` |

### Preliminary Conclusion

Raw monocular `DA3METRIC-LARGE` is not reliable as a direct millimeter-scale motion sensor in this synthetic cube setup.

The model produces plausible metric-scale depth, but frame-to-frame prediction variation is larger than the known small motion. The raw depth response appears dominated by model sensitivity to viewpoint, image content, edge effects, preprocessing, or synthetic-render domain shift.

Per-frame affine calibration improves absolute depth error substantially, but that is too permissive for a real benchmark. The next calibration test should fit scale/offset on a training subset and evaluate on held-out camera angles and motions.

---

## Next Experiment: Multi-View Cube Position Estimation

**Status:** Planned

### Question

How accurately can we recover the cube center in 3D as a function of number of camera views?

### Plain-Language Narrative

This planned experiment reframes the project from "is the depth map correct at each pixel?" to "can we recover the physical position of the object?" In the clinical setting, we ultimately care about patient or phantom motion in room coordinates, not only a colored depth image.

The core measurement is therefore a 3D position error in millimeters. Pixel-wise depth maps are intermediate data; the clinically meaningful output is displacement of a known region or surface.

View-count conditions:

- `1 view`
- `2 views`
- `4 views`
- `8 views`
- `16+ views`

Comparisons:

- Single top-down/fixed viewpoint
- Single best orbit viewpoint
- Multiple orbit viewpoints fused using known camera calibration
- DA3 nested multi-view model: `depth-anything/DA3NESTED-GIANT-LARGE-1.1`

### Planned Method

1. Render many camera viewpoints around the cube.
2. Run DA3 on each image.
3. Back-project predicted depth inside the cube mask using known intrinsics/extrinsics.
4. Fuse point clouds from selected view subsets.
5. Estimate cube center in world coordinates.
6. Compare estimated cube center to simulated ground truth.
7. Plot 3D position error versus number of views.

For nested DA3, frames must be grouped by a single static cube/couch position. The model should receive different camera views of the same scene state, not a mixed sequence containing different commanded motions.

### Primary Metric

Cube center 3D position error:

```text
error_mm = 1000 * || estimated_center_world_m - true_center_world_m ||
```

### Secondary Metrics

- Per-axis position error: `x`, `y`, `z`
- Depth-only motion response
- View-angle sensitivity
- Calibration train/test split performance
- Robustness to different texture/background conditions

---

## Experiment 003: Rough Multi-View Cube Center Estimation

**Date:** 2026-05-20  
**Status:** Complete first rough estimator

### Purpose

Begin testing the actual 3D question: how much does cube center localization improve as we fuse more camera views?

This first estimator is deliberately simple. It is not the final cube-fitting method.

### Plain-Language Narrative

This experiment tries to turn depth maps into a physical cube position. It uses the cube mask, back-projects depth into 3D, and estimates where the cube center must be.

The method is intentionally rough. It assumes the visible surface point can be shifted inward by half the cube size to approximate the center. That is not a robust geometric cube fit. The point of this experiment is to verify the full data path from depth map to 3D coordinate before investing in a better estimator.

The key lesson is that the estimator itself has about `18 mm` error even with perfect ground-truth depth. That means this specific estimator is not good enough to judge millimeter-scale DA3 performance. Later experiments therefore switch to differential world-`z` motion estimation, which has a much lower estimator error floor.

### Method

For each view:

1. Use the known cube mask.
2. Compute the median masked depth.
3. Back-project the median mask pixel and median depth using the known intrinsics/extrinsics.
4. Approximate the cube center by moving half a cube width from the visible surface along the camera optical axis.
5. Average estimated centers across selected views.

This is a sanity-check baseline. Because it approximates the visible surface geometry, it has non-trivial error even with perfect ground-truth depth.

### Ground-Truth Depth Baseline

| View Count | Median 3D Error | 95th Percentile Error |
|---:|---:|---:|
| `1` | `18.8 mm` | `31.5 mm` |
| `2` | `18.2 mm` | `27.9 mm` |
| `3` | `18.2 mm` | `23.1 mm` |
| `4` | `18.0 mm` | `19.1 mm` |

### DA3 Metric Depth Baseline

| View Count | Median 3D Error | 95th Percentile Error |
|---:|---:|---:|
| `1` | `149.7 mm` | `168.2 mm` |
| `2` | `143.0 mm` | `154.2 mm` |
| `3` | `140.4 mm` | `150.2 mm` |
| `4` | `139.3 mm` | `145.3 mm` |

### Figures

![GT cube center error vs views](outputs/eval/cube_center_gt/cube_center_error_vs_views.png)

![DA3 metric cube center error vs views](outputs/eval/cube_center_da3_metric/cube_center_error_vs_views.png)

### Interpretation

The rough estimator shows a small improvement as view count increases, especially in the high-error tail. However, the estimator itself is too crude: even with perfect ground-truth depth, median cube center error remains about `18 mm`.

This means a more geometric cube-fitting method is needed before drawing strong conclusions about view count. The next estimator should fit the cube center to the fused 3D point cloud using the known cube dimensions and observed face constraints.

---

## Experiment 004: Cube On Moving Treatment Couch With Static Floor

**Date:** 2026-05-20  
**Status:** Complete renderer and monocular DA3 baseline

### Purpose

Test a more clinically relevant synthetic scene: a cube phantom on a treatment couch moving vertically, with a static floor and room-like background. This provides fixed visual context while the object of interest moves.

This addresses the concern that a floating cube on a blank/checkered background may be too artificial for evaluating metric calibration.

### Plain-Language Narrative

This experiment makes the synthetic scene look more like a treatment-room measurement. A cube sits on a couch, the couch moves up and down, and the floor/background stay fixed.

The real-world idea is that a camera in a treatment room sees more than the patient. It also sees stable geometry: the couch, floor, walls, or linac components. Those static references may help calibrate scale or identify drift. This experiment starts adding that kind of context while keeping the moving object simple and exactly measurable.

### Setup

- Scene: cube on couch, with static floor and static room background
- Moving objects: couch and cube
- Static objects: floor and background
- Motion axis: world `z`
- Couch/cube shifts: `-10, -5, 0, +5, +10 mm`
- Camera orbit angles: `0, 15, 30, 45 deg`
- Model: `depth-anything/DA3METRIC-LARGE`
- Model type: real DA3 monocular metric inference

### Figure: Couch Scene Renderer Contact Sheet

![Couch cube sequence contact sheet](outputs/couch_cube_sequence/contact_sheet_debug_panel.png)

### Figure: Couch Scene Ground-Truth Motion Response

![Couch cube ground-truth response](outputs/couch_cube_sequence/motion_response_gt.png)

### Figure: Couch Scene Raw DA3 Motion Response

![Couch cube raw DA3 response](outputs/da3_metric_couch_cube/motion_response_pred_raw.png)

### Absolute Depth Comparison

Raw DA3 metric depth:

| Metric | Value |
|---|---:|
| Mean MAE | `639.5 mm` |
| Mean RMSE | `665.5 mm` |
| Mean bias | `+639.5 mm` |
| Max frame p95 absolute error | `986.6 mm` |

Per-frame affine calibrated DA3 depth:

| Metric | Value |
|---|---:|
| Mean MAE | `31.0 mm` |
| Mean RMSE | `41.5 mm` |
| Mean bias | `0.0 mm` |
| Max frame p95 absolute error | `98.1 mm` |

### Interpretation

The couch/floor scene is more realistic and provides static visual references, but monocular `DA3METRIC-LARGE` still does not produce a reliable raw millimeter-scale motion response.

The raw DA3 motion response is again non-monotonic across viewpoints. The model also shows a larger absolute metric bias in this scene than in the isolated cube scene. Per-frame affine calibration improves the error, but that is not yet a valid held-out calibration test.

This strengthens the case for testing the nested multi-view model next, grouped by static scene state.

---

## Experiment 005: Nested DA3 Multi-View Smoke Test

**Date:** 2026-05-20  
**Status:** Complete low-resolution run

### Purpose

Run the correct DA3 architecture for the multi-view question:

```text
depth-anything/DA3NESTED-GIANT-LARGE-1.1
```

The earlier `DA3METRIC-LARGE` results are real DA3 outputs, but they are monocular metric baselines. This nested model is the appropriate target for testing whether multiple viewpoints improve depth/geometry prediction.

### Plain-Language Narrative

This experiment switches from the single-image metric model to the model that is actually relevant to the project: nested DA3.

In a real calibrated multi-camera setup, the model can be given several images of the same scene and the camera poses. That gives it geometric information that a monocular image does not contain. The question is whether this extra information makes DA3 behave more like a measurement system and less like a single-frame depth guesser.

This experiment also tests whether the available GPU can run the nested model at useful resolution. It can: four-view inference at `process_res=504` runs on the RTX A2000 12 GB GPU.

### Current Smoke-Test Command

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/cube_sequence \
  --out outputs/da3_nested_cube_smoke \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 280 \
  --view-counts 1 \
  --motion-limit 1
```

### Notes

- Model was not previously cached locally.
- Hugging Face cache path now contains `DA3NESTED-GIANT-LARGE-1.1`.
- Initial cache size observed during download/load: about `6.3 GB`.
- First test uses only one motion group and one view at low resolution to check memory feasibility.

### Low-Resolution Multi-View Run

Command:

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/cube_sequence \
  --out outputs/da3_nested_cube_lowres \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 280 \
  --view-counts 1 2 4
```

Details:

- `1` and `2` view cases omit input extrinsics because DA3's API attempts Umeyama pose alignment whenever extrinsics are provided, and that alignment is degenerate for too few views.
- `4` view cases provide known intrinsics and known extrinsics.
- This is real nested DA3 inference, not simulated depth.

### Figure: Nested DA3 Low-Resolution Depth Error By View Count

![Nested DA3 low-resolution depth error by view count](outputs/eval/da3_nested_cube_lowres/nested_depth_error_by_view_count.png)

### Figure: Nested DA3 Depth Visualizations At 0 mm Motion

![Nested DA3 low-resolution depth visualization contact](outputs/da3_nested_cube_lowres/depth_vis_contact_motion0.png)

### Raw Masked Depth Error

| Input Views | Frame Count | Mean MAE | Mean RMSE | Mean Bias |
|---:|---:|---:|---:|---:|
| `1` | `5` | `251.7 mm` | `253.4 mm` | `+251.7 mm` |
| `2` | `10` | `123.1 mm` | `128.7 mm` | `-123.1 mm` |
| `4` | `20` | `34.3 mm` | `41.8 mm` | `+23.8 mm` |

### Per-Frame Affine-Calibrated Masked Depth Error

| Input Views | Frame Count | Mean MAE | Mean RMSE |
|---:|---:|---:|---:|
| `1` | `5` | `15.2 mm` | `29.2 mm` |
| `2` | `10` | `16.7 mm` | `32.3 mm` |
| `4` | `20` | `16.7 mm` | `25.3 mm` |

### Interpretation

This is the first result that directly supports the multi-view hypothesis. At low processing resolution, raw nested DA3 masked depth error decreases strongly as the number of input views increases.

The `4` view nested run has much lower raw masked depth error than the `1` and `2` view nested runs. This suggests the nested model is using multi-view context in a way that improves metric scale/geometric consistency.

Caveats:

- The comparison is still per-pixel masked depth, not final 3D cube center error.
- The `1` and `2` view nested conditions did not receive known extrinsics because of API alignment limitations.
- The run used low processing resolution (`280`) to establish feasibility.
- The next run should use `process_res=504`, matching the monocular metric baseline.

### 504-Resolution Nested Run

Command:

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/cube_sequence \
  --out outputs/da3_nested_cube_504 \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 504 \
  --view-counts 1 2 4
```

At `process_res=504`, the `4` view nested condition runs successfully on the RTX A2000 12 GB GPU.

Raw masked depth error:

| Input Views | Frame Count | Mean MAE | Mean RMSE | Mean Bias |
|---:|---:|---:|---:|---:|
| `1` | `5` | `1600.4 mm` | `1600.7 mm` | `+1600.4 mm` |
| `2` | `10` | `1779.7 mm` | `1780.6 mm` | `+1779.7 mm` |
| `4` | `20` | `17.5 mm` | `29.8 mm` | `-5.1 mm` |

The `1` and `2` view nested cases at this resolution are not meaningful as metric-scale comparisons because they ran without known extrinsics. The `4` view condition did receive known camera intrinsics/extrinsics and is the relevant multi-view test.

### Figure: 504-Resolution Nested DA3 Error By View Count

![Nested DA3 504 depth error by view count](outputs/eval/da3_nested_cube_504/nested_depth_error_by_view_count.png)

### Figure: 504-Resolution Nested DA3 4-View Motion Response

![Nested DA3 4-view motion response](outputs/da3_nested_cube_504/motion_response_nested_4view.png)

### Updated Interpretation

The four-view nested result is much stronger than the monocular metric baseline on the original cube sequence.

Comparison on the same cube sequence:

| Model / Condition | Mean MAE | Mean RMSE | Mean Bias |
|---|---:|---:|---:|
| `DA3METRIC-LARGE`, monocular baseline | `167.8 mm` | `171.5 mm` | `-167.8 mm` |
| `DA3NESTED-GIANT-LARGE-1.1`, 4 views, known poses | `17.5 mm` | `29.8 mm` | `-5.1 mm` |

The nested four-view motion response also has the expected direction for most points and tracks commanded `2-5 mm` motion much more plausibly than the monocular raw response.

This does not yet prove accurate 3D cube localization, but it is the clearest evidence so far that multi-view nested DA3 is the correct path for the project.

---

## Experiment 006: Nested DA3 On Couch/Floor Phantom

**Date:** 2026-05-20  
**Status:** Complete first four-view run

### Purpose

Test the correct nested multi-view model on the more realistic couch/floor phantom.

This combines the clinically motivated scene from Experiment 004 with the multi-view model from Experiment 005.

### Plain-Language Narrative

This experiment combines two improvements: a more realistic treatment-couch scene and the correct multi-view DA3 model.

The scientific question is whether multi-view geometry still helps once the scene contains large planar surfaces, a static floor, a couch, and a smaller moving phantom. This is closer to the clinical situation than a cube floating alone, because the moving object is surrounded by static structures.

The result shows that nested DA3 still improves substantially over the monocular model, but the scene is harder than the isolated cube. The large couch/floor surfaces appear to help global geometry but do not automatically make the small moving region perfectly measurable.

### Command

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/couch_cube_sequence \
  --out outputs/da3_nested_couch_cube_504 \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 504 \
  --view-counts 4
```

### Figure: Nested Couch/Floor Depth Visualizations

Frame group: `0 mm` couch/cube shift, four camera angles.

![Nested couch cube depth visualization contact](outputs/da3_nested_couch_cube_504/depth_vis_contact_motion0.png)

### Figure: Nested Couch/Floor 4-View Motion Response

![Nested couch cube 4-view motion response](outputs/da3_nested_couch_cube_504/motion_response_nested_4view.png)

### Masked Cube Depth Error

Raw nested DA3 depth:

| Input Views | Frame Count | Mean MAE | Mean RMSE | Mean Bias |
|---:|---:|---:|---:|---:|
| `4` | `20` | `97.1 mm` | `261.4 mm` | `+97.1 mm` |

Per-frame affine calibrated:

| Input Views | Frame Count | Mean MAE | Mean RMSE |
|---:|---:|---:|---:|
| `4` | `20` | `33.2 mm` | `42.2 mm` |

### Interpretation

The nested model improves the couch/floor scene compared with the monocular metric baseline, but the result is not as strong as the simpler floating cube scene.

Comparison on the couch/floor sequence:

| Model / Condition | Mean MAE | Mean RMSE | Mean Bias |
|---|---:|---:|---:|
| `DA3METRIC-LARGE`, monocular baseline | `639.5 mm` | `665.5 mm` | `+639.5 mm` |
| `DA3NESTED-GIANT-LARGE-1.1`, 4 views, known poses | `97.1 mm` | `261.4 mm` | `+97.1 mm` |

The four-view nested motion response is directionally better than the monocular couch response at negative motions, but it is still not a clean monotonic sensor for the full `-10` to `+10 mm` range. In particular, the `+5 mm` points are often predicted with the wrong sign.

Possible reasons:

- The cube occupies a small image region compared with the couch/floor.
- The couch creates large planar surfaces that may dominate the multi-view geometry.
- The cube mask is used only for evaluation, not given to DA3.
- Current rendered room/couch materials may still be too synthetic.
- Per-pixel depth error may be a poor proxy for final 3D couch/cube motion if static floor context can support calibration.

### Next Step Suggested By This Result

Use the static floor/background as an explicit calibration reference:

1. Estimate a global scale/offset from static floor/background pixels.
2. Apply that calibration to the moving cube/couch region.
3. Evaluate whether held-out cube motion improves without per-frame object calibration.

This better matches the clinical question: use stable room/couch/linac geometry to calibrate depth, then measure small patient or phantom motion.

---

## Experiment 007: 180-Degree View Subset Sweep

**Date:** 2026-05-20  
**Status:** Complete first static n-of-k view subset sweep; repeated with world-`z` metadata and 1-view baselines

### Purpose

Test the extremes:

- Does using all 180 degrees of views improve nested DA3 depth?
- At what point do more views stop helping?
- Does it matter which views are included?

This experiment uses a single static cube position (`0 mm` motion) and 19 camera views from `0` to `180 deg` in `10 deg` increments.

### Plain-Language Narrative

This experiment tests a tempting assumption: if four views help, then many views should help more.

The setup is a static cube seen from 19 viewpoints across a half orbit. Because the cube does not move in this experiment, all views are physically compatible and can legitimately be grouped into one nested DA3 input. We then run DA3 on different subsets of those views: compact adjacent views, evenly spaced views, and all views.

The result is important because it shows that view count alone is not the right design variable. The best subsets are not the largest subsets. A compact four-view group can outperform all 19 views. For a real system, this means camera placement and view compatibility matter as much as the number of cameras.

### Sequence Generation

```bash
PYTHONPATH=src python3 scripts/run_cube_sequence.py \
  --out outputs/cube_180_worldz_sequence \
  --angles-deg 0 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 \
  --motion-mm 0 \
  --motion-axis z
```

Earlier this static experiment used `camera_z`. Because `motion-mm` was `0`, that did not create inconsistent object positions, but the sequence was regenerated with `--motion-axis z` to make the metadata unambiguous.

### Nested DA3 Subset Run

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_view_subsets.py \
  --sequence-dir outputs/cube_180_worldz_sequence \
  --out outputs/da3_nested_cube_180_worldz_subsets \
  --process-res 504 \
  --view-counts 1 2 3 4 6 8 12 19 \
  --subset-strategies even adjacent maxspan
```

Strategies:

- `even`: views spread across the full available angular range
- `adjacent`: compact blocks of neighboring views
- `maxspan`: mostly compact views plus a far endpoint
- `19 even`: all available views from `0` to `180 deg`

### Figures

![180-degree subset error by view count](outputs/eval/da3_nested_cube_180_worldz_subsets/subset_error_by_view_count.png)

![180-degree subset error by view count log scale](outputs/eval/da3_nested_cube_180_worldz_subsets/subset_error_by_view_count_log.png)

![180-degree subset error by strategy](outputs/eval/da3_nested_cube_180_worldz_subsets/subset_error_by_strategy.png)

### Results By View Count

| View Count | Subsets Tested | Mean Subset MAE | Best Subset MAE | Worst Subset MAE |
|---:|---:|---:|---:|---:|
| `1` | `19` | `1423.1 mm` | `838.4 mm` | `2264.9 mm` |
| `2` | `11` | `1573.8 mm` | `1217.8 mm` | `1889.5 mm` |
| `3` | `8` | `1637.8 mm` | `1347.7 mm` | `1915.1 mm` |
| `4` | `6` | `46.8 mm` | `12.1 mm` | `117.7 mm` |
| `6` | `5` | `41.9 mm` | `14.8 mm` | `130.9 mm` |
| `8` | `4` | `45.6 mm` | `17.2 mm` | `119.7 mm` |
| `12` | `3` | `90.4 mm` | `57.0 mm` | `135.1 mm` |
| `19` | `1` | `120.7 mm` | `120.7 mm` | `120.7 mm` |

### Best Subsets

| View Count | Best Subset | Angles | MAE |
|---:|---|---|---:|
| `1` | `single_05` | `50 deg` | `838.4 mm` |
| `2` | `adjacent_14` | `140, 150 deg` | `1217.8 mm` |
| `3` | `adjacent_03` | `30, 40, 50 deg` | `1347.7 mm` |
| `4` | `adjacent_12` | `120, 130, 140, 150 deg` | `12.1 mm` |
| `6` | `adjacent_12` | `120, 130, 140, 150, 160, 170 deg` | `14.8 mm` |
| `8` | `maxspan` | `0, 10, 20, 30, 40, 50, 60, 180 deg` | `17.2 mm` |
| `12` | `maxspan` | `0-100 deg plus 180 deg` | `57.0 mm` |
| `19` | `all views` | `0-180 deg every 10 deg` | `120.7 mm` |

### Interpretation

More views do not monotonically help.

The best result in this sweep came from a compact four-view block around `120-150 deg`, with `12.1 mm` masked depth MAE. Adding more views beyond that did not improve the result. The full 19-view, 180-degree condition was substantially worse (`120.7 mm` MAE).

The added single-camera baseline answers an important question: in this nested-DA3 API path, one view is not better. The best single view has `838.4 mm` MAE, much worse than the best four-view known-pose subset.

However, this comparison has a critical caveat. In the current runner, `1`, `2`, and `3` view cases are run without supplied extrinsics because the DA3 API attempts Umeyama pose alignment whenever extrinsics are provided, and that alignment is degenerate for too few views. The `4+` view cases are run with known camera poses. Therefore, the sharp improvement at four views reflects both additional views and the availability of known-pose conditioning.

For the clinical project, that caveat is acceptable in one sense: a real camera-mounted system would have calibrated camera poses. But it means Experiment 007 should not be interpreted as a pure view-count-only ablation below four views.

This suggests that nested DA3 is sensitive to the distribution and compatibility of input views. For this cube scene, wide 180-degree coverage appears to hurt rather than help. Possible explanations:

- The views may become too dissimilar across 180 degrees for this small, symmetric object.
- The cube has repeated/simple texture, making cross-view matching ambiguous.
- Occluded/opposite cube faces introduce incompatible depth cues.
- The model may expect natural multi-view captures with moderate baselines rather than an idealized orbit around a small object.
- More views increase model context length and may dilute the useful local geometric signal.

### Practical Implication

The right design question is not simply “how many views?” but:

> Which set of views provides enough baseline for geometry while remaining visually compatible for DA3?

For the current synthetic cube, a small number of well-chosen views appears better than all available views.

### Next Step

Run a true n-of-k randomized/combinatorial sweep with repeated static scenes:

- Sample many `k`-view combinations from the 19 available views.
- Test `k = 3, 4, 5, 6, 8`.
- Relate error to angle span, mean gap, minimum gap, and maximum gap.
- Repeat for couch/floor scene.
- Then evaluate held-out motion, not only static `0 mm`.

---

## Experiment 008: Current Best-Case Millimeter Motion Measurement

**Date:** 2026-05-20  
**Status:** Complete first best-case cube and couch/cube motion tests

### Purpose

Find the best current setup for measuring millimeter-scale motion before moving to patient-like breathing or head/neck motion.

The 180-degree subset sweep showed that a compact four-view block around `120-150 deg` gave the best static depth accuracy. This experiment uses those four views and tests true shared world-`z` motion.

### Plain-Language Narrative

This is the first experiment that directly matches the practical measurement objective: can we measure a known millimeter displacement in the shared treatment-room coordinate system?

The cube is moved up and down in world `z`, which is analogous to couch vertical motion or a controlled phantom displacement. Four camera views observe the same cube position at each motion state. DA3 produces depth maps, and we back-project the segmented cube surface into world coordinates. We then measure how much the reconstructed surface moved relative to the `0 mm` baseline.

This is a differential measurement. It does not require raw absolute depth to be perfect everywhere. It asks whether the change from baseline is accurate, which is closer to many clinical monitoring tasks.

### Important Correction

For multi-view inference, every view in a group must observe the same world-space scene state.

Earlier nonzero `camera_z` motion sequences are not valid for nested multi-view motion groups because `camera_z` motion was defined separately for each camera angle. Static `0 mm` tests remain valid. For motion measurement, this experiment uses `--motion-axis z`, so all views share the same cube center for each commanded motion.

### Sequence

```bash
PYTHONPATH=src python3 scripts/run_cube_sequence.py \
  --out outputs/cube_best_views_worldz_sequence \
  --angles-deg 120 130 140 150 \
  --motion-mm -5 -2 0 2 5 \
  --motion-axis z
```

### Nested DA3 Run

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/cube_best_views_worldz_sequence \
  --out outputs/da3_nested_cube_best_views_worldz_504 \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 504 \
  --view-counts 4
```

### Depth Accuracy

Raw masked cube depth error:

| Metric | Value |
|---|---:|
| Mean MAE | `11.8 mm` |
| Median MAE | `11.4 mm` |
| Mean RMSE | `18.9 mm` |
| Mean bias | `-4.5 mm` |
| Max frame p95 absolute error | `38.8 mm` |

This is the best raw masked depth result so far.

### Motion Estimator

For each motion state:

1. Back-project all cube-mask depth pixels into world coordinates using known camera intrinsics/extrinsics.
2. Compute median world `z` per view.
3. Fuse views by taking the median across views.
4. Subtract the `0 mm` baseline.
5. Compare measured world-`z` motion with commanded motion.

This uses the segmentation mask for evaluation. The mask is not provided to DA3.

### Figure: Best-Case Cube World-Z Motion Measurement

![Best-case cube world-z motion measurement](outputs/eval/da3_nested_cube_best_views_worldz_504/world_z_motion_pred.png)

### Motion Measurement Result

Nested DA3 prediction:

| Metric | Value |
|---|---:|
| Motion MAE | `0.69 mm` |
| Motion RMSE | `0.95 mm` |
| Max absolute motion error | `1.58 mm` |

Ground-truth depth through the same estimator:

| Metric | Value |
|---|---:|
| Motion MAE | `0.16 mm` |
| Motion RMSE | `0.20 mm` |
| Max absolute motion error | `0.35 mm` |

Per-motion DA3 results:

| Commanded Motion | Measured Motion | Error |
|---:|---:|---:|
| `-5 mm` | `-3.62 mm` | `+1.38 mm` |
| `-2 mm` | `-0.42 mm` | `+1.58 mm` |
| `0 mm` | `0.00 mm` | `0.00 mm` |
| `+2 mm` | `+2.37 mm` | `+0.37 mm` |
| `+5 mm` | `+5.10 mm` | `+0.10 mm` |

### Couch/Floor Motion Measurement

The same world-`z` estimator was also applied to the couch/floor sequence using the existing four-view nested outputs.

![Couch cube world-z motion measurement](outputs/eval/da3_nested_couch_cube_504/world_z_motion_pred.png)

Nested DA3 prediction:

| Metric | Value |
|---|---:|
| Motion MAE | `1.55 mm` |
| Motion RMSE | `1.97 mm` |
| Max absolute motion error | `3.66 mm` |

Ground-truth depth through the same estimator:

| Metric | Value |
|---|---:|
| Motion MAE | `0.32 mm` |
| Motion RMSE | `0.39 mm` |
| Max absolute motion error | `0.64 mm` |

### Interpretation

This is the current best-case result:

> A simple cube phantom, four well-chosen nested DA3 views, known camera poses, known segmentation mask for measurement, and baseline subtraction can measure `±5 mm` world-`z` motion with about `0.7 mm` mean absolute error.

The more realistic couch/floor cube setup is worse but still promising, with about `1.6 mm` mean absolute motion error over `±10 mm` motion.

This suggests DA3 nested multi-view may be useful for small motion measurement when:

- camera views are well chosen,
- known poses are available,
- the object/region of interest can be segmented,
- motion is measured differentially from a baseline rather than relying on raw absolute depth alone.

The next step is to test whether this carries over to patient-like geometry and non-rigid motion.

---

## Experiment 009: Analytic Breathing Torso Phantom

**Date:** 2026-05-20  
**Status:** Complete first patient-like non-rigid phantom test

### Purpose

Move beyond rigid cube motion toward patient-like respiratory motion while keeping exact simulation ground truth.

This is not yet SMPL. It is an analytic torso ellipsoid on the treatment couch with controlled breathing deformation. The goal is to introduce curved non-rigid surface motion before moving to full patient meshes.

### Plain-Language Narrative

This experiment is the bridge from rigid phantoms to patient-like motion. A cube has flat faces and a simple rigid translation. A breathing torso has a curved surface and non-rigid deformation. The exact shape is still analytic, so the ground truth is known, but the geometry is more like a patient surface.

The measurement method used here is still simple: it summarizes the segmented torso surface by median world `z`. That is not a perfect breathing metric because different parts of a curved surface move differently. The ground-truth depth itself shows about `1.34 mm` error with this estimator, so the estimator is now a significant part of the measurement error.

The lesson is that patient-like geometry needs a region-of-interest or surface-correspondence metric, not just a global median height.

### Phantom

- Scene: torso ellipsoid on couch with static floor/background
- Shape: analytic ellipsoid
- Breathing deformation: superior/anterior torso surface height changes by approximately the commanded `breath_mm`
- Posterior surface remains on the couch
- Views: `120, 130, 140, 150 deg`
- Breathing values: `-5, -2, 0, +2, +5 mm`

### Sequence Command

```bash
PYTHONPATH=src python3 scripts/run_torso_breathing_sequence.py
```

### Figure: Breathing Torso Renderer Contact Sheet

![Breathing torso contact sheet](outputs/torso_breathing_sequence/contact_sheet_debug_panel.png)

### Nested DA3 Command

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_multiview.py \
  --sequence-dir outputs/torso_breathing_sequence \
  --out outputs/da3_nested_torso_breathing_504 \
  --model-dir depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
  --process-res 504 \
  --view-counts 4
```

### Figure: Nested DA3 Torso Depth Visualizations

![Nested torso depth visualizations](outputs/da3_nested_torso_breathing_504/depth_vis_contact_motion0.png)

### Figure: Torso Breathing Motion Measurement

![Nested torso breathing motion measurement](outputs/eval/da3_nested_torso_breathing_504/world_z_motion_pred.png)

### Results

Raw masked torso depth error:

| Metric | Value |
|---|---:|
| Mean MAE | `80.7 mm` |
| Median MAE | `79.9 mm` |
| Mean RMSE | `197.5 mm` |
| Mean bias | `+80.7 mm` |
| Max frame p95 absolute error | `121.7 mm` |

World-`z` breathing motion estimate using the same median back-projected surface estimator:

| Source | Motion MAE | Motion RMSE | Max Abs Error |
|---|---:|---:|---:|
| Ground-truth depth | `1.34 mm` | `1.65 mm` | `2.49 mm` |
| Nested DA3 depth | `2.18 mm` | `2.84 mm` | `5.28 mm` |

### Interpretation

The torso result is worse than the best-case cube result, as expected. The surface is curved and deforming, so the simple median-world-`z` estimator is no longer an ideal measure of the commanded respiratory deformation. Even with ground-truth depth, the estimator has `1.34 mm` MAE.

Nested DA3 gives `2.18 mm` MAE with this simple estimator. This is not yet sufficient to conclude patient breathing can be measured accurately, but it is a useful first non-rigid test.

The next patient-geometry step should use a surface-correspondence metric rather than a global median:

1. Define a stable ROI on the anterior torso surface.
2. Track surface displacement in that ROI.
3. Compare predicted ROI displacement to known simulated deformation.
4. Then replace the analytic ellipsoid with a real mesh, such as SMPL or a patient surface mesh.

For head/neck rotation, the analogous next step is to render an analytic head/neck shape with known yaw/pitch/roll, estimate 3D surface/landmark motion from DA3, then move to a mesh.

---

## Experiment 010: Motion Error Curves Versus Number Of Cameras

**Date:** 2026-05-21  
**Status:** Complete representative subset sweep across motion states

### Purpose

The previous many-view experiment measured static depth error at `0 mm` motion. This experiment asks the more clinically relevant question:

> How accurately does each camera subset measure a known millimeter-scale motion curve?

The goal is to plot measured motion versus commanded motion for different numbers of cameras and summarize the overall motion-analysis error with one parameter.

### Motion Error Summary Metric

The primary summary metric is:

```text
nonzero_motion_mae_mm
```

This is the mean absolute error between measured and commanded world-`z` motion, using only nonzero commanded motions.

The `0 mm` point is used as the baseline for each curve, so including it in the MAE would artificially improve the score. Excluding it gives a more honest summary of how well the method measures actual displacement.

### Sequence

The sequence uses shared world-`z` motion, so every camera observes the same physical cube position for a given motion state.

```bash
PYTHONPATH=src python3 scripts/run_cube_sequence.py \
  --out outputs/cube_180_worldz_motion_sequence \
  --angles-deg 0 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 \
  --motion-mm -5 -2 0 2 5 \
  --motion-axis z
```

### Camera Subsets

Representative subsets were chosen to cover:

- single-camera baselines,
- low-view adjacent groups,
- the previously best four-view group,
- moderate camera counts,
- the full 19-camera half-orbit.

Examples:

| Subset | Camera Count | Angles |
|---|---:|---|
| `01_single_050` | `1` | `50 deg` |
| `02_adjacent_050_060` | `2` | `50, 60 deg` |
| `04_best_120_150` | `4` | `120, 130, 140, 150 deg` |
| `08_adjacent_080_150` | `8` | `80, 90, 100, 110, 120, 130, 140, 150 deg` |
| `19_all_000_180` | `19` | `0-180 deg every 10 deg` |

Important caveat: as in Experiment 007, `1`, `2`, and `3` view cases run without supplied extrinsics because DA3's API pose alignment is degenerate for too few views. The `4+` view cases use known camera poses.

### Figures

![Camera layout illustration for optimum sets](outputs/figures/camera_layouts_optimum_sets.png)

![Motion error by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_error_by_view_count.png)

![Best motion curve by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_curves_best_by_view_count.png)

![All measured motion curves](outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_curves_all.png)

### Results By Camera Count

| Camera Count | Curves Tested | Mean Motion MAE | Best Motion MAE | Worst Motion MAE |
|---:|---:|---:|---:|---:|
| `1` | `2` | `20.32 mm` | `16.16 mm` | `24.47 mm` |
| `2` | `2` | `11.67 mm` | `5.41 mm` | `17.92 mm` |
| `3` | `2` | `17.14 mm` | `14.14 mm` | `20.13 mm` |
| `4` | `2` | `1.11 mm` | `0.86 mm` | `1.36 mm` |
| `6` | `2` | `1.92 mm` | `0.52 mm` | `3.32 mm` |
| `8` | `2` | `0.68 mm` | `0.51 mm` | `0.85 mm` |
| `12` | `1` | `1.50 mm` | `1.50 mm` | `1.50 mm` |
| `19` | `1` | `4.19 mm` | `4.19 mm` | `4.19 mm` |

### Best Curves By Camera Count

| Camera Count | Best Subset | Angles | Nonzero Motion MAE | Max Abs Error |
|---:|---|---|---:|---:|
| `1` | `01_single_050` | `50 deg` | `16.16 mm` | `31.99 mm` |
| `2` | `02_adjacent_050_060` | `50, 60 deg` | `5.41 mm` | `8.65 mm` |
| `3` | `03_adjacent_040_060` | `40, 50, 60 deg` | `14.14 mm` | `23.67 mm` |
| `4` | `04_best_120_150` | `120, 130, 140, 150 deg` | `0.86 mm` | `1.58 mm` |
| `6` | `06_adjacent_120_170` | `120, 130, 140, 150, 160, 170 deg` | `0.52 mm` | `1.14 mm` |
| `8` | `08_adjacent_080_150` | `80, 90, 100, 110, 120, 130, 140, 150 deg` | `0.51 mm` | `0.85 mm` |
| `12` | `12_maxspan` | `0-100 deg plus 180 deg` | `1.50 mm` | `3.85 mm` |
| `19` | `19_all_000_180` | `0-180 deg every 10 deg` | `4.19 mm` | `6.99 mm` |

### Interpretation

This experiment separates two ideas that were mixed in the static depth plot:

1. absolute depth accuracy,
2. differential motion measurement.

For motion measurement, the best result is not at one camera and not at all cameras. The best tested camera counts are `6` and `8`, with motion MAE around `0.5 mm`. The previously best four-view subset remains very strong at `0.86 mm` MAE.

The single-camera curves are poor, with errors on the order of centimeters. Two cameras can improve over one, but are still much worse than calibrated `4+` view runs. The full 19-camera half-orbit is worse than the best compact subsets, confirming that more views do not automatically help.

The practical conclusion is:

> For this cube and this DA3 nested setup, a compact calibrated camera group of roughly `4-8` compatible views is the current sweet spot for millimeter-scale world-`z` motion measurement.

Adding views across the full `180 deg` orbit appears to hurt the motion measurement, likely for the same reasons seen in Experiment 007: opposite-side views, inconsistent visible faces, cube symmetry, and overly broad baseline.

### Next Step

Repeat this motion-curve analysis on:

1. the couch/floor cube scene,
2. the analytic breathing torso with an ROI-based surface metric,
3. a realistic patient or SMPL-like mesh with known breathing or head/neck rotations.

---

## Experiment 011: Known Extrinsics Versus Model-Derived Extrinsics

**Date:** 2026-05-21  
**Status:** Complete first controlled pose-source comparison

### Purpose

The previous motion experiment showed that calibrated multi-view DA3 can measure cube world-`z` motion with sub-millimeter to millimeter error for selected `4-8` view groups. This experiment asks whether that performance depends on supplying the true camera extrinsics.

In real linac use, there are two possible workflows:

1. Calibrate the GoPro camera positions relative to the treatment room and pass those known extrinsics to the model.
2. Let the nested DA3 model infer its own camera geometry from the images.

The question is:

> Can model-derived extrinsics replace known calibrated extrinsics for millimeter-scale motion measurement?

### Plain-Language Narrative

This is a direct A/B test. The rendered RGB images are identical in both arms. The cube motion, camera intrinsics, camera positions, masks, and evaluation method are also identical. The only change is whether DA3 is told the true camera poses.

In the known-extrinsics arm, DA3 receives the simulated world-to-camera matrices and aligns its output to that calibrated camera geometry. In the model-derived arm, DA3 receives the same images and intrinsics, but no extrinsics. DA3 must infer the multi-view geometry internally.

The final measurement is still made in the treatment-room/world coordinate system using the known simulator poses. That is deliberate: a clinical measurement must ultimately report motion in room coordinates. The comparison therefore tests whether withholding the calibrated poses from DA3 damages the depth maps enough to affect the downstream room-frame motion estimate.

### Sequence

The experiment reuses the shared world-`z` cube motion sequence from Experiment 010:

```bash
PYTHONPATH=src python3 scripts/run_cube_sequence.py \
  --out outputs/cube_180_worldz_motion_sequence \
  --angles-deg 0 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 \
  --motion-mm -5 -2 0 2 5 \
  --motion-axis z
```

### Model-Derived Extrinsics Command

The known-extrinsics results are the `4+` view subset results from Experiment 010. The new arm reruns the same selected subsets with `--pose-mode predicted`, which means no extrinsics are supplied to DA3:

```bash
PYTHONPATH=src python3 scripts/run_da3_nested_motion_subsets.py \
  --sequence-dir outputs/cube_180_worldz_motion_sequence \
  --out outputs/da3_nested_cube_180_worldz_motion_subsets_predpose \
  --pose-mode predicted \
  --include 04_best_120_150 06_adjacent_120_170 08_adjacent_080_150 19_all_000_180
```

### Evaluation Commands

```bash
PYTHONPATH=src python3 scripts/evaluate_motion_subset_curves.py \
  --sequence-dir outputs/cube_180_worldz_motion_sequence \
  --motion-subset-dir outputs/da3_nested_cube_180_worldz_motion_subsets_predpose \
  --out outputs/eval/da3_nested_cube_180_worldz_motion_subsets_predpose \
  --axis z

PYTHONPATH=src python3 scripts/compare_pose_mode_motion.py \
  --known outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_subset_curves.json \
  --predicted outputs/eval/da3_nested_cube_180_worldz_motion_subsets_predpose/motion_subset_curves.json \
  --out outputs/eval/da3_nested_cube_pose_mode_comparison
```

### Figures

![Pose source motion error by subset](outputs/eval/da3_nested_cube_pose_mode_comparison/pose_mode_motion_error_by_subset.png)

![Pose source measured motion curves](outputs/eval/da3_nested_cube_pose_mode_comparison/pose_mode_motion_curves.png)

### Results

| Subset | Cameras | Angles | Known Extrinsics Motion MAE | Model-Derived Extrinsics Motion MAE | Difference |
|---|---:|---|---:|---:|---:|
| `04_best_120_150` | `4` | `120, 130, 140, 150 deg` | `0.86 mm` | `17.42 mm` | `+16.56 mm` |
| `06_adjacent_120_170` | `6` | `120, 130, 140, 150, 160, 170 deg` | `0.52 mm` | `12.10 mm` | `+11.58 mm` |
| `08_adjacent_080_150` | `8` | `80, 90, 100, 110, 120, 130, 140, 150 deg` | `0.51 mm` | `3.00 mm` | `+2.49 mm` |
| `19_all_000_180` | `19` | `0-180 deg every 10 deg` | `4.19 mm` | `14.58 mm` | `+10.39 mm` |

### Motion Curves

For the best known-extrinsics subsets, the measured motion stayed close to the ideal line:

| Subset | Commanded Motion | Known Extrinsics Measured Motion | Model-Derived Extrinsics Measured Motion |
|---|---:|---:|---:|
| `04_best_120_150` | `-5 mm` | `-3.62 mm` | `-37.34 mm` |
| `04_best_120_150` | `+5 mm` | `+5.10 mm` | `+22.48 mm` |
| `06_adjacent_120_170` | `-5 mm` | `-3.86 mm` | `-23.25 mm` |
| `06_adjacent_120_170` | `+5 mm` | `+5.00 mm` | `+5.95 mm` |
| `08_adjacent_080_150` | `-5 mm` | `-4.51 mm` | `-8.95 mm` |
| `08_adjacent_080_150` | `+5 mm` | `+4.15 mm` | `+9.69 mm` |
| `19_all_000_180` | `-5 mm` | `+1.99 mm` | `+1.02 mm` |
| `19_all_000_180` | `+5 mm` | `+1.00 mm` | `+16.26 mm` |

### Interpretation

Known calibrated extrinsics are currently essential for the best-case millimeter-scale result. The same image sets that gave `0.5-0.9 mm` motion MAE with known poses degraded to `3-17 mm` MAE when extrinsics were withheld from DA3.

The best model-derived result was the `8` camera adjacent subset at `3.00 mm` MAE. That is better than the other predicted-pose groups, but it is still about six times worse than the same subset with known extrinsics.

The full `19` camera half-orbit remained poor. This reinforces the earlier conclusion that more views do not automatically help. Even with known poses the full half-orbit had `4.19 mm` MAE; with model-derived poses it worsened to `14.58 mm`.

### Working Conclusion

For this simulated cube phantom:

> DA3Nested-Giant-Large can produce sub-millimeter differential motion estimates only when the multi-view geometry is constrained by known calibrated extrinsics.

Model-derived extrinsics are not accurate enough here to replace calibration for millimeter-scale motion measurement. They may still be useful for rough scene reconstruction or as an initialization, but the current best clinical path is to calibrate the linac-mounted camera geometry and pass known extrinsics into the nested model.

### Next Step

The next experiment should repeat this known-vs-model-derived comparison on the more realistic couch/floor cube scene. That will test whether visible static room structure helps DA3 derive more stable geometry when extrinsics are withheld.

---

## Experiment 012: Linear Motion-Response Calibration

**Date:** 2026-05-21  
**Status:** Complete first calibration-response analysis

### Purpose

The previous motion analysis scored the raw DA3-derived motion directly against the true simulator motion. That is useful, but it is not the only clinically relevant question.

A measurement system can still be useful if it has a stable, repeatable response that can be calibrated. For example, if DA3 always reports `0.85 mm` for every true `1.0 mm` of motion, a calibration curve can correct that scale error.

This experiment therefore asks:

> Are the DA3 motion responses linear and calibratable, even when the raw motion error is not perfect?

### Calibration Model

For each camera subset, the measured motion curve is fit with:

```text
measured_motion_mm = slope * true_motion_mm + intercept_mm
```

The calibrated motion estimate is then:

```text
calibrated_motion_mm = (measured_motion_mm - intercept_mm) / slope
```

Three errors are reported:

| Metric | Meaning |
|---|---|
| Raw motion MAE | Error before any calibration. |
| Fitted calibration MAE | Residual after fitting and applying the inverse calibration on the same points. This tests whether the response is mathematically correctable, but is optimistic. |
| Leave-one-motion-out calibration MAE | Fit the calibration on all but one motion value, then predict the held-out value. This is a stricter test of whether the calibration generalizes. |

### Commands

```bash
PYTHONPATH=src python3 scripts/calibrate_motion_response.py \
  --curves outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_subset_curves.json \
  --out outputs/eval/da3_nested_cube_180_worldz_motion_calibration \
  --include 01_single_050 02_adjacent_050_060 04_best_120_150 06_adjacent_120_170 08_adjacent_080_150 19_all_000_180

PYTHONPATH=src python3 scripts/calibrate_motion_response.py \
  --curves outputs/eval/da3_nested_cube_180_worldz_motion_subsets_predpose/motion_subset_curves.json \
  --out outputs/eval/da3_nested_cube_180_worldz_motion_calibration_predpose \
  --include 04_best_120_150 06_adjacent_120_170 08_adjacent_080_150 19_all_000_180
```

### Figures

![Known-pose motion calibration curves](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/motion_calibration_curves.png)

![Known-pose raw versus calibrated error](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/raw_vs_calibrated_motion_mae.png)

![Known-pose calibrated error by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/calibrated_motion_error_by_view_count.png)

![Model-derived-pose motion calibration curves](outputs/eval/da3_nested_cube_180_worldz_motion_calibration_predpose/motion_calibration_curves.png)

### Key Known-Extrinsics Results

| Subset | Cameras | Slope | R2 | Raw MAE | Fitted Calibration MAE | Leave-One-Out Calibration MAE |
|---|---:|---:|---:|---:|---:|---:|
| `04_best_120_150` | `4` | `0.85` | `0.980` | `0.86 mm` | `0.25 mm` | `0.43 mm` |
| `06_adjacent_120_170` | `6` | `0.88` | `0.995` | `0.52 mm` | `0.12 mm` | `0.29 mm` |
| `08_adjacent_080_150` | `8` | `0.86` | `0.998` | `0.51 mm` | `0.08 mm` | `0.13 mm` |
| `12_maxspan` | `12` | `0.60` | `0.900` | `1.50 mm` | `0.85 mm` | `1.89 mm` |
| `19_all_000_180` | `19` | `-0.15` | `0.152` | `4.19 mm` | `8.39 mm` | `20.10 mm` |

### Key Model-Derived-Extrinsics Results

| Subset | Cameras | Slope | R2 | Raw MAE | Fitted Calibration MAE | Leave-One-Out Calibration MAE |
|---|---:|---:|---:|---:|---:|---:|
| `04_best_120_150` | `4` | `5.98` | `0.963` | `17.42 mm` | `0.71 mm` | `1.56 mm` |
| `06_adjacent_120_170` | `6` | `3.33` | `0.759` | `12.10 mm` | `1.10 mm` | `2.00 mm` |
| `08_adjacent_080_150` | `8` | `1.86` | `0.989` | `3.00 mm` | `0.40 mm` | `0.79 mm` |
| `19_all_000_180` | `19` | `2.87` | `0.331` | `14.58 mm` | `4.10 mm` | `8.33 mm` |

### Interpretation

This changes the practical interpretation of the motion curves.

The best known-extrinsics `8` camera subset already had a strong raw motion result (`0.51 mm` MAE). Its response was also very linear (`R2 = 0.998`), so a simple calibration curve reduced the apparent residual to `0.08 mm`, with leave-one-motion-out residual `0.13 mm`.

The `6` and `4` camera known-extrinsics subsets show the same pattern: raw motion is already good, and linear calibration improves it further. This supports the idea that DA3 could be used as a calibrated differential motion sensor under idealized conditions.

Some raw-poor curves are also calibratable. For example, the `3` camera adjacent subset has raw error of `14.14 mm`, but a very linear exaggerated response. Its fitted residual is `0.20 mm` and leave-one-out residual is `0.38 mm`. This is scientifically interesting, but still needs caution because those low-view runs did not receive known extrinsics.

The full `19` view half-orbit is not merely a scale-error problem. Its response has poor linearity (`R2 = 0.152` with known poses), and calibration makes the result worse. This confirms that the full half-orbit is not a good measurement configuration for this cube setup.

The model-derived-extrinsics runs are more nuanced than the raw MAE suggested. The `8` view predicted-pose run has raw MAE `3.00 mm`, but a stable linear response with leave-one-out calibrated MAE `0.79 mm`. That means model-derived extrinsics may still be usable if a subject/scene-specific calibration is allowed, although known extrinsics remain clearly better.

### Working Conclusion

The best result is now:

> `8` compact adjacent views, known extrinsics, linear motion-response calibration: `0.08 mm` fitted residual and `0.13 mm` leave-one-motion-out residual over `-5` to `+5 mm` cube motion.

This is not yet a clinical validation. It is an idealized simulation with only five motion points and a simple cube. But it is a strong best-case result: the useful signal is present, stable, and calibratable.

---

## Experiment 013: Real Cube Reference, Gantry Orbit, And Static Feature Test

**Date:** 2026-05-21  
**Status:** Complete quick orientation correction and first static-feature test

### Purpose

The real cube frames in `MachineA_cube_T6/` show that the earlier horizontal camera-orbit abstraction is not the right clinical geometry. The camera path is better approximated as a linac/gantry-style arc around the cube and couch, moving through lateral/oblique/overhead views.

This experiment makes two quick changes:

1. Add a gantry-style simulator camera path in the world `x-z` plane.
2. Test whether adding static room/couch/calibration features helps DA3 infer model-derived extrinsics.

### Real Cube Reference

![Real cube frame contact sheet](outputs/video_review/MachineA_cube_T6_contact_sheet.png)

### Simulated Scenes

![Sparse gantry cube contact sheet](outputs/simple_gantry_cube_sequence/contact_sheet_debug_panel.png)

![Featured gantry cube contact sheet](outputs/featured_gantry_cube_sequence/contact_sheet_debug_panel.png)

### Results

![Static-feature extrinsic comparison](outputs/eval/featured_gantry_scene_comparison/featured_gantry_predicted_pose_comparison.png)

![Sparse gantry predicted camera locations](outputs/eval/da3_nested_simple_gantry_predicted_extrinsics/camera_locations_motion0.png)

![Featured gantry predicted camera locations](outputs/eval/da3_nested_featured_gantry_predicted_extrinsics/camera_locations_motion0.png)

| Metric | Sparse Cube Scene | Featured Room Scene |
|---|---:|---:|
| Scale coefficient of variation across motion states | `11.26%` | `3.14%` |
| Aligned camera-center RMSE | `336.64 mm` | `33.13 mm` |
| Orbit-angle RMSE | `47.51 deg` | `2.99 deg` |
| Baseline relative error | `46.13%` | `4.56%` |
| Raw motion MAE | `59.35 mm` | `35.42 mm` |
| Leave-one-motion-out calibrated motion MAE | `20.39 mm` | `4.65 mm` |
| Motion-response R2 | `0.000` | `0.549` |

For the `0 mm` motion state shown in the camera-location plots, the aligned camera-center RMSE improved from `291.72 mm` in the sparse scene to `27.60 mm` in the featured scene.

### Interpretation

The static-feature hypothesis is partly correct. Adding static room/couch features dramatically improved the model-derived extrinsics. Camera-center error improved by about `10x`, orbit-angle error by about `16x`, and baseline geometry error by about `10x`.

But this did not yet produce a useful millimeter-scale motion measurement. The featured scene still had `35.42 mm` raw motion MAE and `4.65 mm` leave-one-motion-out calibrated MAE. The motion response was only moderately linear, so it is not simply a uniform scale error.

The next simulator should be matched more closely to `MachineA_cube_T6`, including the cube fiducial/holes, couch-dominant views, gantry geometry, wide-angle distortion, and real-room visual structure.

---

## Experiment 014: Dense Motion Test On Featured Gantry Scene

**Date:** 2026-05-21  
**Status:** Complete dense `-10` to `+10 mm` gantry motion test

### Purpose

Repeat the featured-gantry experiment with more motion points to test whether the previous five-point calibration was over-optimistic.

### Sequence

- Scene: featured room/couch/cube gantry scene
- Views: `20, 35, 50, 65, 80, 95, 110, 125 deg`
- Motions: every `1 mm` from `-10` to `+10 mm`
- Model: `DA3NESTED-GIANT-LARGE-1.1`
- Pose modes: known extrinsics and model-derived extrinsics

### Figures

![Dense featured gantry known-vs-predicted pose curves](outputs/eval/featured_gantry_dense_pose_mode_comparison/pose_mode_motion_curves.png)

![Dense featured gantry predicted camera locations](outputs/eval/da3_nested_featured_gantry_dense_predicted_extrinsics/camera_locations_motion0.png)

### Results

| Metric | Known Extrinsics | Model-Derived Extrinsics |
|---|---:|---:|
| Raw motion MAE | `2.64 mm` | `27.40 mm` |
| Fitted calibration MAE | `1.45 mm` | `6.43 mm` |
| Leave-one-motion-out calibration MAE | `1.65 mm` | `7.15 mm` |
| Motion-response slope | `1.25` | `-2.78` |
| Motion-response R2 | `0.908` | `0.398` |

Model-derived extrinsic stability across the dense sequence:

| Metric | Value |
|---|---:|
| Scale CV | `2.59%` |
| Aligned camera-center RMSE | `32.61 mm` |
| Orbit-angle RMSE | `2.62 deg` |
| Baseline relative error | `4.33%` |

### Interpretation

The dense test is stricter than the earlier five-point calibration. It shows that static features make the predicted camera rig plausible, but they do not make the model-derived depth/motion response accurate enough for millimeter measurement.

Known extrinsics remain substantially better, but even known extrinsics give `1.65 mm` leave-one-out calibrated MAE in this harder featured gantry scene. This is worse than the idealized horizontal cube result and suggests the real gantry geometry, couch-dominant views, and scene clutter make the measurement harder.

---

## Experiment 015: Real-Cube-Inspired Wide-FOV Gantry Phantom

**Date:** 2026-05-21  
**Status:** Complete dense `-10` to `+10 mm` test with a more realistic cube/couch image

### Purpose

The previous featured gantry scene showed that static room/couch features improve DA3Nested's model-derived extrinsics, but the images were still abstract. This experiment asks whether moving closer to the real `MachineA_cube_T6` appearance improves either the camera calibration or the millimeter motion measurement.

In real-world terms, this is the first synthetic test that tries to look like the actual cube-on-couch acquisition: a white fiducial cube, a dark couch, a wide camera view, and fixed room/linac structure around the moving phantom.

### Sequence

- Scene: real-cube-inspired white cube with fiducial-like markings on a dark treatment couch
- Camera path: gantry-style orbit around the phantom in the world `x-z` plane
- Views: `20, 35, 50, 65, 80, 95, 110, 125 deg`
- Motions: every `1 mm` from `-10` to `+10 mm`
- Motion axis: world `z`
- Motion mode: cube and couch moved together, approximating couch vertical motion
- Intrinsics: `960 x 540`, synthetic pinhole horizontal FOV `108 deg`
- Model: `depth-anything/DA3NESTED-GIANT-LARGE-1.1`
- Pose modes: known simulator extrinsics and DA3 model-derived extrinsics

### Figures

![Real-cube-inspired gantry contact sheet](outputs/realistic_gantry_cube_dense_motion_sequence/contact_sheet_debug_panel.png)

![Real-cube-inspired known-vs-model pose curves](outputs/eval/realistic_gantry_dense_pose_mode_comparison/pose_mode_motion_curves.png)

![Real-cube-inspired predicted camera locations](outputs/eval/da3_nested_realistic_gantry_dense_predicted_extrinsics/camera_locations_motion0.png)

### Results

| Metric | Known Extrinsics | Model-Derived Extrinsics |
|---|---:|---:|
| Raw motion MAE | `15.31 mm` | `19.08 mm` |
| Fitted calibration MAE | `3.57 mm` | `25.32 mm` |
| Leave-one-motion-out calibration MAE | `3.96 mm` | `57.58 mm` |
| Motion-response slope | `2.87` | `0.35` |
| Motion-response R2 | `0.662` | `0.027` |

Model-derived extrinsic stability across the dense sequence:

| Metric | Value |
|---|---:|
| Scale CV | `2.27%` |
| Aligned camera-center RMSE | `29.70 mm` |
| Orbit-angle RMSE | `1.28 deg` |
| Forward-axis RMSE | `10.69 deg` |
| Baseline relative error | `4.53%` |

For the `0 mm` motion state, aligned camera-center RMSE was `27.04 mm`.

### Interpretation

This result is important because it separates two different questions:

1. Can the model infer the camera path?
2. Can the resulting depth maps measure millimeter-scale motion?

For this real-cube-inspired scene, the answer to the first question is partly yes. The predicted camera centers and orbit angles are close enough to the simulator geometry that they are not random.

The answer to the second question is no with the current estimator. The known-extrinsics curve is only partly calibratable, and the model-derived-extrinsics curve is essentially not calibratable. The model-derived pose result has `R2 = 0.027`, so a fitted calibration line would be unstable and would not reliably predict held-out motion.

The likely failure mode is not just camera calibration. The global cube-mask median is probably mixing several visible cube faces and is sensitive to wide-FOV perspective, couch-dominant images, and DA3's scene priors. Making the image look more real helped camera localization, but it did not automatically make the depth response preserve the `1-10 mm` vertical displacement.

### Next Step Suggested By This Experiment

The next experiment should keep this real-cube-inspired scene but replace the motion estimator. Candidate estimators:

- fit a plane to the visible top cube face and measure plane displacement,
- measure only a fiducial-local ROI rather than the whole cube mask,
- separate cube-only motion from couch-plus-cube motion,
- add explicit camera distortion and then undistort before DA3/measurement.

---

## Experiment 016: Simple Motion Estimator Sweep

**Date:** 2026-05-21  
**Status:** Complete quick estimator test using existing DA3 outputs

### Purpose

Experiment 015 suggested that the whole-mask median might be too crude for the real-cube-inspired scene. This experiment reuses the same DA3 depth outputs and changes only the statistic used to summarize the cube mask.

The scientific question is whether the depth maps contain a better motion signal than the median result suggests.

### Method

For every view and motion state:

1. Load the DA3 predicted depth.
2. Project cube-mask pixels into world coordinates using the known simulator camera.
3. Compute several percentiles of world `z` inside the cube mask.
4. Combine the `8` camera views by taking the median of that statistic across views.
5. Baseline-subtract the `0 mm` motion state.
6. Fit the same linear calibration and leave-one-motion-out calibration used elsewhere.

Tested statistics:

```text
p5, p10, p25, median, p75, p90, p95
```

### Figures

![Known-extrinsics statistic sweep curves](outputs/eval/realistic_gantry_dense_known_stat_sweep/motion_stat_sweep_curves.png)

![Known-extrinsics statistic sweep summary](outputs/eval/realistic_gantry_dense_known_stat_sweep/motion_stat_sweep_summary.png)

![Model-derived-extrinsics statistic sweep summary](outputs/eval/realistic_gantry_dense_predpose_stat_sweep/motion_stat_sweep_summary.png)

### Results

Known-extrinsics sweep:

| Statistic | Raw MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|
| `p5` | `13.48 mm` | `1.86 mm` | `3.30` | `0.888` |
| `p10` | `18.59 mm` | `2.23 mm` | `3.71` | `0.848` |
| `p90` | `14.35 mm` | `3.53 mm` | `2.95` | `0.725` |
| `p95` | `14.08 mm` | `3.59 mm` | `2.87` | `0.716` |
| `median` | `15.31 mm` | `3.96 mm` | `2.87` | `0.662` |

Model-derived-extrinsics sweep:

| Statistic | Raw MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|
| `p95` | `19.86 mm` | `41.17 mm` | `0.39` | `0.032` |
| `median` | `19.08 mm` | `57.58 mm` | `0.35` | `0.027` |
| `p5` | `14.79 mm` | `83.38 mm` | `0.12` | `0.006` |

### Interpretation

This is a useful result. The known-extrinsics output does contain a more calibratable motion signal than the whole-mask median showed. The best simple statistic was `p5`, which improved leave-one-out calibrated MAE from `3.96 mm` to `1.86 mm`.

This does not solve the model-derived-extrinsics case. Those curves remain poorly linear, so the failure there is not just due to choosing the wrong mask percentile.

The next estimator should be geometrically meaningful rather than just a percentile sweep. A visible-face plane fit or fiducial-local ROI is now justified.

### Follow-Up: Oracle Face-Plane Estimator

I tested a cube-face plane estimator using the simulator normal map as an oracle face selector. This is not directly available in real data, but it answers whether perfect face isolation plus a plane fit is enough.

For the real-cube-inspired known-extrinsics scene:

| Estimator | Raw Nonzero MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|
| Whole-mask median | `15.31 mm` | `3.96 mm` | `2.87` | `0.662` |
| Whole-mask `p5` | `13.48 mm` | `1.86 mm` | `3.30` | `0.888` |
| Oracle `z+` face plane | `13.70 mm` | `3.74 mm` | `2.52` | `0.701` |

The plane fit did not beat the simple `p5` statistic. So the next estimator should not just be "fit a plane to the top face"; it should probably use a more stable local ROI or fiducial/surface correspondence.

---

## Note 017: Real-Time Interpretation Of Adjacent-View Result

**Date:** 2026-05-21  
**Status:** Conceptual design note

The camera-layout result suggests that the best synthetic setup is not "all available views" but a compact arc of adjacent views. This matters for a real linac setup because a single camera on a rotating gantry naturally produces adjacent views over time.

The real-time version would treat one rotating camera as a time-multiplexed multi-view system:

```text
recent frame 1 -> gantry angle a1
recent frame 2 -> gantry angle a2
recent frame 3 -> gantry angle a3
recent frame 4 -> gantry angle a4
```

If the gantry angles are close together, this becomes similar to a short-baseline multi-view stereo bundle. The DA3Nested input would be a sliding window of recent frames rather than many simultaneous cameras.

The benefit is that this matches the best result from the static cube experiments: a compact local arc gave better motion accuracy than a wide half-orbit.

The limitation is that DA3Nested expects the views to describe the same scene. If the patient is breathing during the window, then the scene is not static. Therefore, the window must be short enough that patient motion is small, but wide enough in angle to provide useful parallax.

Possible live pipeline:

1. Calibrate GoPro intrinsics.
2. Calibrate camera-to-gantry and gantry-to-room transforms.
3. At each time point, gather the last `N` frames and their gantry poses.
4. Run DA3Nested with known extrinsics and `align_to_input_ext_scale=True`.
5. Convert depth points to room coordinates.
6. Estimate motion from a cube-face plane, fiducial ROI, or patient surface ROI.
7. Feed the measured motion into a temporal filter or breathing model.

Two operating modes should be tested:

| Mode | Frames used | Meaning |
|---|---|---|
| Causal | only frames up to current time | true live tracking |
| Delayed | frames before and after target time | offline best-case tracking |

Next simulation should add time explicitly:

```text
gantry angle(t)
camera pose(t)
phantom position(t)
DA3 sliding window ending at t
estimated position(t)
tracking error(t)
```

This should be tested first with sinusoidal cube motion, then with breathing torso/patient meshes.

---

## Experiment 018: First Causal Live-Tracking Pilot

**Date:** 2026-05-21  
**Status:** Complete first one-camera sliding-window DA3Nested test

### Purpose

Test the real-time idea directly: one camera rotates along a gantry arc while the phantom moves, and DA3Nested receives a short causal window of recently acquired frames.

This is different from the earlier static multi-view experiments. In the earlier experiments, all views in a DA3Nested bundle saw the same motion state. In this live experiment, each frame in the window is acquired at a different time, so the cube has moved slightly between views. That is the clinically relevant difficulty.

### Sequence

- Scene: real-cube-inspired cube on couch
- Camera: one calibrated gantry-mounted camera
- Arc: `80` to `150 deg`
- Frames: `15`
- Motion: sinusoidal world-`z`, `5 mm` amplitude
- Motion mode: cube and couch move together
- DA3 model: `depth-anything/DA3NESTED-GIANT-LARGE-1.1`
- Pose mode: known extrinsics with `align_to_input_ext_scale=True`
- DA3 process resolution: `392`

![Live gantry sinusoidal sequence](outputs/live_realistic_gantry_cube_sine_sequence/contact_sheet_debug_panel.png)

### Important Implementation Finding

DA3's known-extrinsics alignment failed for `1`-frame and `2`-frame windows because Umeyama pose-scale alignment was degenerate. Therefore, the first usable known-extrinsics live windows were:

```text
4 frames
8 frames
```

This is important for real-time design. The nested known-extrinsics route cannot simply be reduced to one calibrated image using the same alignment path.

### Evaluation

Two causal estimators were tested:

1. **Target-frame estimator:** use only the current/target frame's depth output from the DA3 window.
2. **Window-linear estimator:** estimate all frames in the window, fit a short line over time, and evaluate at the target time.

Both used only frames available up to the target time.

### Figures

![Live tracking target-frame curves, p95](outputs/eval/live_realistic_gantry_tracking_p95/live_tracking_curves.png)

![Live tracking target-frame error, p95](outputs/eval/live_realistic_gantry_tracking_p95/live_tracking_error_by_window.png)

![Live tracking window-linear curves, p95](outputs/eval/live_realistic_gantry_tracking_window_linear_p95/live_tracking_curves.png)

### Results

Best target-frame results:

| Statistic | Window | Raw Nonzero MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|---:|
| `p95` | `4` frames | `111.94 mm` | `4.47 mm` | `-9.66` | `0.378` |
| `p90` | `4` frames | `107.67 mm` | `4.48 mm` | `-9.47` | `0.369` |
| `median` | `4` frames | `83.30 mm` | `5.52 mm` | `-7.55` | `0.258` |
| `p95` | `8` frames | `97.92 mm` | `10.60 mm` | `9.96` | `0.030` |

Best window-linear results:

| Statistic | Window | Raw Nonzero MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|---:|
| `p95` | `4` frames | `99.44 mm` | `4.72 mm` | `-9.25` | `0.369` |
| `p90` | `4` frames | `95.10 mm` | `4.73 mm` | `-9.03` | `0.357` |
| `median` | `4` frames | `71.68 mm` | `5.91 mm` | `-7.18` | `0.249` |
| `p95` | `8` frames | `120.85 mm` | `17.12 mm` | `6.35` | `0.010` |

### Interpretation

The first live-tracking result is not good enough for millimeter positioning. The raw motion values are severely biased. Calibration helps for the `4`-frame high-percentile estimators, but the best leave-one-out calibrated error is still about `4.5 mm`.

The `8`-frame window is worse than the `4`-frame window. This supports the hypothesis that a short adjacent arc is better than a longer one, especially when the object is moving during the DA3 window.

The most likely problem is that DA3Nested is being asked to reconstruct a single scene from views that do not actually show the same scene. The cube/couch moves during the window, so the multi-view constraint is internally inconsistent.

### Next Live-Tracking Experiment

The next live experiment should isolate the source of failure:

1. Run a static-control live window where the cube is frozen during each DA3 window.
2. Run a slower breathing sequence to reduce motion within the window.
3. Try a smaller angular step with a `4`-frame window.
4. Test motion compensation before DA3: warp/relabel each frame to the target time using a simple assumed motion model.

---

## Experiment 019: FoundationStereo Branch Setup

**Date:** 2026-05-21  
**Status:** Simulated stereo-pair benchmark prepared; FoundationStereo inference blocked by missing checkpoint

### Purpose

The adjacent-view DA3Nested results suggest that a rotating camera is effectively a stereo system over time. This experiment starts a stereo-specific branch using `NVlabs/FoundationStereo`, which is designed for dense disparity from rectified stereo image pairs.

### Key Difference From DA3Nested

DA3Nested accepts multiple views and internally estimates/uses geometry. FoundationStereo expects a standard stereo pair:

```text
rectified left image
rectified right image
horizontal epipolar lines
intrinsics
baseline
```

Metric depth is computed as:

```text
depth_m = fx * baseline_m / disparity_px
```

### Repository Setup

Cloned:

```text
/mnt/d/_PROJECTS/FoundationStereo
```

Dependency check:

- `torch` with CUDA: available
- `opencv`: available
- `omegaconf`: available
- `open3d`: available
- `xformers`: not installed, but not yet tested as required for demo inference

Checkpoint status:

The Google Drive checkpoint download failed due quota:

```text
Too many users have viewed or downloaded this file recently.
```

The missing required file is:

```text
/mnt/d/_PROJECTS/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
```

### Simulated Stereo Pair Preparation

New script:

[prepare_foundation_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/prepare_foundation_stereo_pairs.py:1)

This script takes two calibrated simulated gantry views and produces:

- `left.png`
- `right.png`
- `K.txt`
- rectified GT left depth
- rectified cube mask
- debug panel

Important geometry finding:

Several gantry pairs naturally rectify as **vertical stereo**. FoundationStereo expects horizontal stereo, so I added a rotation step that converts vertical rectifications into horizontal image pairs.

Prepared simulated pairs:

![FoundationStereo simulated rectified pairs](outputs/foundation_stereo_sim_pairs_motion0_rectified/contact_sheet_debug_panel.png)

The adjacent `15 deg` gantry pairs have a stereo baseline of approximately:

```text
0.334 m
```

### Runner And Evaluator

New FoundationStereo runner:

[run_foundation_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/run_foundation_stereo_pairs.py:1)

New metric evaluator:

[evaluate_foundation_stereo_depth.py](/mnt/d/_PROJECTS/DA/scripts/evaluate_foundation_stereo_depth.py:1)

When the checkpoint is available, run:

```bash
PYTHONPATH=src python3 scripts/run_foundation_stereo_pairs.py \
  --pairs-dir outputs/foundation_stereo_sim_pairs_motion0_rectified \
  --out outputs/foundation_stereo_sim_pairs_motion0_outputs \
  --ckpt /mnt/d/_PROJECTS/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
```

Then:

```bash
PYTHONPATH=src python3 scripts/evaluate_foundation_stereo_depth.py \
  --pairs-dir outputs/foundation_stereo_sim_pairs_motion0_rectified \
  --pred-root outputs/foundation_stereo_sim_pairs_motion0_outputs \
  --out outputs/eval/foundation_stereo_sim_pairs_motion0
```

### OpenCV Stereo Sanity Check

Since the FoundationStereo checkpoint is blocked, I ran OpenCV SGBM on the same rectified simulated pairs to verify the stereo pipeline.

New script:

[run_opencv_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/run_opencv_stereo_pairs.py:1)

![OpenCV stereo simulated depth error summary](outputs/eval/opencv_stereo_sim_pairs_motion0_rectified/foundation_stereo_depth_error_summary.png)

| Pair Angles | Baseline | Masked Cube Depth MAE |
|---|---:|---:|
| `20-35 deg` | `0.334 m` | `23.22 mm` |
| `35-50 deg` | `0.334 m` | `17.74 mm` |
| `50-65 deg` | `0.334 m` | `13.28 mm` |
| `65-80 deg` | `0.334 m` | `17.44 mm` |
| `80-95 deg` | `0.334 m` | `17.32 mm` |

This is not yet good enough, but it confirms the rectified-pair depth evaluation is working.

### Real Cube Uncalibrated Pair Preparation

New script:

[prepare_real_uncalibrated_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/prepare_real_uncalibrated_stereo_pairs.py:1)

This uses SIFT feature matches and uncalibrated fundamental-matrix rectification on real `MachineA_cube_T5_filtered` frames.

![Real uncalibrated stereo candidate pairs](outputs/foundation_stereo_real_uncalibrated_pairs_T5/contact_sheet_debug_panel.png)

These real pairs are qualitative only. They can be used to inspect FoundationStereo disparity, but not to claim metric depth without GoPro intrinsics, distortion correction, and gantry/camera pose calibration.

### Interpretation

The rotating-camera stereo idea is technically sound. The practical requirements are stricter than DA3Nested:

- each pair must be rectified,
- vertical stereo must be converted or avoided,
- real metric depth requires calibrated intrinsics and baseline/pose,
- motion during the pair still matters if the gantry camera is time-multiplexed.

Next action is to obtain the FoundationStereo checkpoint and run the prepared simulated pairs.

---

## Experiment 020: DA3 Intrinsics/Extrinsics On Real Cube Stereo Candidates

**Date:** 2026-05-21  
**Status:** Complete DA3 pose/intrinsic inference and OpenCV disparity on selected real pairs

### Purpose

Run DA3Nested on the real cube stereo candidate pairs to see whether it produces plausible relative intrinsics/extrinsics. This is separate from FoundationStereo, which still needs model weights.

### Pair Selection

I used the real candidate pairs from:

```text
outputs/foundation_stereo_real_uncalibrated_pairs_T5
```

The selection rule was:

```text
fundamental-matrix inliers >= 80
```

Selected:

- `0036-0103`
- `0771-0840`
- `1513-1577`

Skipped:

- `2517-2586`, only `21` inliers

This is a practical proxy for "cube clearly visible and enough stable scene structure for geometry."

### DA3 Run

New script:

[run_da3_real_stereo_pair_poses.py](/mnt/d/_PROJECTS/DA/scripts/run_da3_real_stereo_pair_poses.py:1)

DA3 was run on the **original source frames**, not the projectively rectified images, for the main pose estimate. Reason: OpenCV uncalibrated rectification is useful for stereo matching, but it changes the image coordinate system and does not represent the original physical camera.

Model:

```text
depth-anything/DA3NESTED-GIANT-LARGE-1.1
```

Mode:

```text
extrinsics=None
intrinsics=None
```

So DA3 predicted its own intrinsics and extrinsics.

### Source-Frame Results

![DA3 real stereo source-pair pose summary](outputs/da3_real_stereo_pair_poses_T5_source/da3_real_stereo_pair_pose_summary.png)

| Pair | OpenCV Inliers | DA3 Predicted Baseline | DA3 Relative Rotation | Mean Predicted `fx` | Mean Predicted `fy` |
|---|---:|---:|---:|---:|---:|
| `0036-0103` | `88` | `0.0889` | `7.87 deg` | `186.7` | `176.0` |
| `0771-0840` | `126` | `0.0819` | `12.05 deg` | `151.6` | `136.4` |
| `1513-1577` | `100` | `0.0908` | `11.58 deg` | `188.6` | `176.9` |

The predicted baseline values are in DA3 arbitrary units. They are not meters.

### Rectified-Frame Comparison

I also ran DA3 on the OpenCV-rectified images:

![DA3 real stereo rectified-pair pose summary](outputs/da3_real_stereo_pair_poses_T5_rectified/da3_real_stereo_pair_pose_summary.png)

These were less consistent:

| Pair | DA3 Predicted Baseline | DA3 Relative Rotation |
|---|---:|---:|
| `0036-0103` | `0.0089` | `0.25 deg` |
| `0771-0840` | `0.5823` | `8.27 deg` |
| `1513-1577` | `0.1078` | `2.93 deg` |

This confirms that rectified images should not be used for DA3 physical pose estimation. Use original frames for pose estimation; use rectified frames for stereo disparity.

### OpenCV Disparity On Real Rectified Pairs

New script:

[run_opencv_real_rectified_disparity.py](/mnt/d/_PROJECTS/DA/scripts/run_opencv_real_rectified_disparity.py:1)

![OpenCV real rectified disparity pairs](outputs/opencv_real_rectified_disparity_T5/contact_sheet_debug_panel.png)

This is qualitative disparity only. It is not metric depth because the real pair baseline and intrinsics are not calibrated yet.

### Interpretation

DA3 gives reasonably consistent model-derived baseline magnitudes for the selected source-frame real pairs. This is useful as a diagnostic, but not yet a calibration.

For real metric stereo, we still need:

- physical GoPro intrinsics,
- distortion model,
- camera-to-gantry transform,
- gantry angle for each frame,
- baseline/relative pose between the two selected frames.

FoundationStereo should use those calibrated rectified pairs. DA3-predicted extrinsics should be treated as a comparison or fallback, not ground truth.

---

## Experiment 021: Check For GoPro GPMF IMU In `David_face_T5.mp4`

**Date:** 2026-05-22  
**Status:** No usable GPMF/gyro stream found in this MP4

### Purpose

Check whether the real face video contains embedded GoPro IMU telemetry that could be used as a camera-rotation prior for DA3 or stereo reconstruction.

### Method

I cloned and built GoPro's official parser:

```text
/mnt/d/_PROJECTS/gpmf-parser
```

The parser was verified on the bundled `hero8.mp4` sample, where it successfully printed accelerometer data.

Then I checked `David_face_T5.mp4` using both `ffprobe` and `gpmfdemo`.

### Results

`ffprobe` found only two streams:

| Stream | Type | Codec |
|---|---|---|
| `0` | video | `h264` |
| `1` | audio | `aac` |

There was no `gpmd` metadata stream.

GoPro parser result:

```text
error: /mnt/d/_PROJECTS/DA/David_face_T5.mp4 is an invalid MP4/MOV or it has no GPMF data
```

### Interpretation

This MP4 does not appear to contain extractable GoPro GPMF telemetry. It may have been transcoded/exported through software that stripped the metadata, or it may not be a native GoPro file.

For IMU-guided DA3/stereo experiments, we need the original camera file with the `gpmd` metadata track preserved. If available, the gyro could be used as:

- a camera rotation prior for frame-to-frame pose,
- a stereo-pair selection tool based on angular separation,
- a temporal constraint for DA3 predicted extrinsics,
- a way to rectify real rotating-camera stereo pairs when combined with intrinsics and baseline/gantry geometry.

---

## Experiment 022: Recover GoPro IMU From Original `G_camera_1.mp4` And Match It To `David_face_T5.mp4`

**Date:** 2026-05-22  
**Status:** Original GoPro telemetry recovered; edited face clip matched to source interval

### Purpose

The edited `David_face_T5.mp4` file does not contain GoPro telemetry. The goal here was to check the full original GoPro file, recover its embedded IMU stream, and find the source time interval corresponding to `David_face_T5.mp4`.

This matters because the rotating-camera experiments need the camera motion in real time. If the original GoPro gyro can be aligned to the visible video frames, it can guide stereo-pair selection, constrain DA3 extrinsics, and provide a physically measured gantry/camera rotation prior.

### Source Files

| File | Role | Duration | Notes |
|---|---:|---:|---|
| `G_camera_1.mp4` | full original GoPro capture | `1347.713 s` | contains video, audio, timecode, and `gpmd` metadata |
| `David_face_T5.mp4` | edited/exported face clip | `85.376 s` | contains video and audio only; no `gpmd` metadata |

`ffprobe` showed that `G_camera_1.mp4` contains a GoPro metadata stream:

| Stream | Type | Codec/tag |
|---|---|---|
| `0` | video | HEVC/H.265, `3840x2160`, `29.97 fps` |
| `1` | audio | AAC |
| `2` | timecode | `tmcd` |
| `3` | data | `gpmd` / GoPro metadata |

### Method

I built GoPro's official `gpmf-parser` and added a small CSV extractor:

[extract_imu_csv.c](/mnt/d/_PROJECTS/gpmf-parser/demo/extract_imu_csv.c:1)

The extractor reads every GPMF payload, finds `GYRO` and `ACCL` streams, scales them using `GPMF_ScaledData()`, and writes sample rows to CSV. Sample times are interpolated within each GPMF payload interval.

I also matched `David_face_T5.mp4` back into the full original video by visual frame matching:

1. Sample both videos at 1 fps as small grayscale thumbnails.
2. Compare the edited clip against every possible source offset.
3. Test sampled orientation variants (`as_sampled`, `rot180`, `flip_lr`, `flip_ud`).
4. Refine the best match at approximately one video-frame spacing around the coarse 1 fps offset.

### Results: IMU Recovery

Corrected full-file IMU output:

[G_camera_1_imu_v2.csv](/mnt/d/_PROJECTS/DA/outputs/gpmf/G_camera_1_imu_v2.csv:1)

| Stream | Samples | Time range | Approx rate |
|---|---:|---:|---:|
| `GYRO` | `269,676` | `0.00249-1347.70971 s` | `200.10 Hz` |
| `ACCL` | `269,676` | `0.00249-1347.70971 s` | `200.10 Hz` |

The original GoPro file therefore does contain usable high-rate gyro and accelerometer data.

![Full original GoPro IMU overview](outputs/gpmf/G_camera_1_imu_v2_timeseries_overview.png)

![First 20 seconds of original GoPro IMU](outputs/gpmf/G_camera_1_imu_v2_first20s.png)

### Results: Visual Match To Edited Clip

The best visual match places `David_face_T5.mp4` at:

```text
G_camera_1.mp4 source start: 1208.001 s
G_camera_1.mp4 source end:   1293.377 s
Edited clip duration:        85.376 s
```

The refined match score was very high:

```text
mean normalized image correlation = 0.9984
```

The best orientation was `as_sampled`, not rotated or flipped. This is useful because it means the edited clip and the source thumbnails agree in image orientation after normal video decoding.

![Offset score curve](outputs/video_review/match_G_camera_1_David_face_T5/David_face_T5_to_G_camera_1_offset_scores.png)

![Refined offset score curve](outputs/video_review/match_G_camera_1_David_face_T5/David_face_T5_to_G_camera_1_offset_refined_scores.png)

Representative matched frames:

![Matched source and edited frames](outputs/video_review/match_G_camera_1_David_face_T5/David_face_T5_to_G_camera_1_match_contact_sheet.png)

### Matched IMU Segment

I filtered the full IMU CSV to the matched face-video interval:

[G_camera_1_David_face_T5_imu_segment.csv](/mnt/d/_PROJECTS/DA/outputs/gpmf/G_camera_1_David_face_T5_imu_segment.csv:1)

| Stream | Samples | Clip time range | Approx rate |
|---|---:|---:|---:|
| `GYRO` | `17,079` | `0.004-85.374 s` | `200.06 Hz` |
| `ACCL` | `17,079` | `0.004-85.374 s` | `200.06 Hz` |

![Matched face-clip IMU](outputs/gpmf/G_camera_1_David_face_T5_imu_segment_timeseries.png)

I also created a source clip from the original file for convenience:

[G_camera_1_matched_David_face_T5_with_gpmf.mp4](/mnt/d/_PROJECTS/DA/outputs/video_review/G_camera_1_matched_David_face_T5_with_gpmf.mp4:1)

This cut preserves a `gpmd` data stream, but because it was cut with stream copy around GOP/keyframe boundaries, its duration is `86.292 s`, not exactly `85.376 s`. The filtered CSV above is the cleaner source for exact IMU-to-edited-clip alignment.

### Interpretation

This solves the immediate metadata problem. `David_face_T5.mp4` itself has no GoPro telemetry, but the matching original interval in `G_camera_1.mp4` does.

For the next real-data experiments, use:

- the edited face frames when we want the same visual input already used in DA3/stereo tests,
- the matched IMU segment CSV when we want the physical gyro prior for that same time interval,
- the original source clip only when we need a metadata-preserving MP4 for parser or decoding checks.

The gyro values are currently stored as scaled GoPro sensor triples (`v0`, `v1`, `v2`). The next calibration step is to map these sensor axes into camera/image axes, then integrate gyro orientation over short time windows and compare the resulting relative rotations against DA3-derived and OpenCV-derived frame-pair rotations.

### What The IMU Output Means In This Video

The visible video contains a camera mounted on the rotating gantry. Therefore the GoPro IMU should show angular velocity during gantry motion. It does, but the axes are still GoPro sensor axes, not room axes or gantry axes. That means the physically meaningful rotation is not yet labelled as "gantry angle"; it appears as a mixture of `v0`, `v1`, and `v2`.

The clearest rotation channel in this matched interval is `GYRO v1`. Over broad time windows:

| Clip time | Mean `v1` gyro | Naive integrated `v1` angle | Interpretation |
|---:|---:|---:|---|
| `0-20 s` | `+0.0527 rad/s` | `+60.4 deg` | rotation in one direction |
| `20-45 s` | `-0.1050 rad/s` | `-150.3 deg` | stronger reverse/continued sweep through the main arc |
| `45-70 s` | `+0.0096 rad/s` | `+13.7 deg` | relatively slow or near-pause region |
| `70-85.4 s` | `+0.0652 rad/s` | `+57.4 deg` | rotation resumes in the positive direction |

The other gyro axes are not zero. `v0` has a small steady bias-like component of about `-0.011 rad/s`, integrating to about `-53 deg` over the full clip if left uncorrected. This is why we should not treat a raw single-axis integral as the final gantry angle without bias correction and sensor-axis calibration.

![Matched IMU interpretation](outputs/gpmf/G_camera_1_David_face_T5_imu_interpretation.png)

The accelerometer also changes strongly during the clip. That is expected: a camera-mounted accelerometer sees gravity in its own local sensor frame. As the gantry rotates, gravity projects onto different sensor axes. This is useful because accelerometer direction can help estimate the IMU-to-camera orientation and remove some gyro ambiguity.

Representative visual frames from the matched edited clip:

![David face matched time samples](outputs/video_review/David_face_T5_time_samples_contact_sheet.png)

The practical conclusion is that the GPMF telemetry is consistent with a rotating camera. The next step is not simply to integrate raw `v1`; it is to calibrate the GoPro sensor frame to the camera/gantry frame, estimate gyro bias, and then integrate short windows to predict relative camera rotation between stereo/DA3 frame pairs.

### First Angle Overlay Video

I created a first-pass video overlay that converts the matched GoPro IMU stream into a relative camera/gantry angle:

[render_imu_angle_overlay.py](/mnt/d/_PROJECTS/DA/scripts/render_imu_angle_overlay.py:1)

Output video:

[David_face_T5_imu_angle_overlay.mp4](/mnt/d/_PROJECTS/DA/outputs/video_review/David_face_T5_imu_angle_overlay.mp4:1)

Preview/debug outputs:

- [G_camera_1_David_face_T5_imu_angle_estimate.csv](/mnt/d/_PROJECTS/DA/outputs/gpmf/G_camera_1_David_face_T5_imu_angle_estimate.csv:1)
- [G_camera_1_David_face_T5_imu_angle_report.json](/mnt/d/_PROJECTS/DA/outputs/gpmf/G_camera_1_David_face_T5_imu_angle_report.json:1)
- ![IMU angle calibration plot](outputs/gpmf/G_camera_1_David_face_T5_imu_angle_calibration.png)

Method:

1. Estimate gyro bias from the lowest-motion 15% of gyro samples.
2. Subtract that bias from all three GoPro gyro axes.
3. Select the dominant varying axis as the gantry-like rotation axis.
4. Integrate that corrected angular velocity over time.
5. Overlay the resulting relative angle on each video frame.

Estimated gyro bias:

| Axis | Bias |
|---|---:|
| `v0` | `-0.01065 rad/s` |
| `v1` | `-0.00319 rad/s` |
| `v2` | `-0.00426 rad/s` |

The selected dominant gyro axis was `v1`.

Relative angle values at representative video times:

| Clip time | Relative angle |
|---:|---:|
| `0 s` | `0.0 deg` |
| `20 s` | `+64.1 deg` |
| `40 s` | `-52.3 deg` |
| `60 s` | `-122.5 deg` |
| `80 s` | `-9.6 deg` |
| `85.4 s` | `-3.1 deg` |

The angle range over the clip was approximately `-137.6 deg` to `+83.3 deg`.

This is not yet an absolute gantry-angle overlay. It is a bias-corrected relative GoPro IMU angle, initialized to zero at the first frame. The sign and absolute offset still need to be calibrated to treatment-room coordinates using either known gantry angle, image-derived pose, or a manually identified reference frame.

---

## Experiment 023: FoundationStereo On Real Gantry Pairs Selected By IMU Angle

**Date:** 2026-05-22  
**Status:** FoundationStereo runs on IMU-selected real rotating-camera pairs; output is qualitative until camera geometry is calibrated

### Purpose

The gantry-mounted GoPro behaves like a moving stereo camera: two frames separated by a known gantry angle are effectively two camera viewpoints around the patient. The aim here was to use the IMU-derived relative angle trace to select stereo pairs by angular separation, then run FoundationStereo on those pairs.

This tests a practical version of the earlier idea: instead of choosing arbitrary frame pairs, choose pairs whose viewpoint separation is known from the GoPro gyro.

### Model Weights

Downloaded ZIPs were found in:

```text
/mnt/d/_PROJECTS/FoundationStereo
```

Extracted models:

| Folder | File | Result |
|---|---|---|
| `pretrained_models/11-33-40` | `model_best_bp2.pth` | works with this repo |
| `pretrained_models/23-36-37` | `model_best_bp2_serialize.pth` | not compatible with current `run_demo.py` config |

The working run used:

```text
/mnt/d/_PROJECTS/FoundationStereo/pretrained_models/11-33-40/model_best_bp2.pth
```

The smaller `23-36-37` model failed because its config has `hidden_dims: [128]`, but the current FoundationStereo code indexes `hidden_dims[2]`. This looks like a fast-model/repo-version mismatch, not a data problem.

### Method

New scripts/updates:

- [prepare_imu_angle_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/prepare_imu_angle_stereo_pairs.py:1)
- [run_foundation_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/run_foundation_stereo_pairs.py:1)

Workflow:

1. Read the bias-corrected IMU relative angle trace from `G_camera_1_David_face_T5_imu_angle_estimate.csv`.
2. Choose video frame pairs with target relative angle separations of `±5`, `±10`, `±20`, and `±30 deg`.
3. Extract those frames from `David_face_T5.mp4`.
4. Apply OpenCV feature-based uncalibrated stereo rectification.
5. Run FoundationStereo on the rectified pairs with the `11-33-40` checkpoint.

Important limitation: FoundationStereo expects rectified and undistorted stereo images. These real GoPro pairs are not yet calibrated for intrinsics, distortion, baseline, or exact gantry geometry. Therefore this experiment produces qualitative disparity maps, not metric depth.

### Pair Selection

Prepared pair directory:

[foundation_stereo_imu_angle_pairs_T5](outputs/foundation_stereo_imu_angle_pairs_T5)

![IMU angle pair selection](outputs/foundation_stereo_imu_angle_pairs_T5/imu_angle_pair_selection.png)

Pair quality summary:

[imu_angle_pair_quality_summary.csv](outputs/foundation_stereo_imu_angle_results_T5_11_33_40/imu_angle_pair_quality_summary.csv)

| Target angle | Actual angle | Time separation | Fundamental inliers |
|---:|---:|---:|---:|
| `+5 deg` | `+4.999 deg` | `1.001 s` | `1811` |
| `-5 deg` | `-4.986 deg` | `1.001 s` | `308` |
| `+10 deg` | `+10.000 deg` | `1.702 s` | `885` |
| `-10 deg` | `-9.999 deg` | `1.702 s` | `492` |
| `+20 deg` | `+19.999 deg` | `3.370 s` | `50` |
| `-20 deg` | `-20.000 deg` | `3.403 s` | `69` |
| `+30 deg` | `+29.999 deg` | `5.072 s` | `26` |
| `-30 deg` | `-29.999 deg` | `5.072 s` | `19` |

This is already informative. The small-angle pairs, especially `+5 deg` and `+10 deg`, have many more feature inliers after matching. By `20-30 deg`, overlap and feature consistency fall sharply. That suggests a useful real-time operating region may be short-baseline rotating stereo rather than wide separated views.

### FoundationStereo Results

Output directory:

[foundation_stereo_imu_angle_results_T5_11_33_40](outputs/foundation_stereo_imu_angle_results_T5_11_33_40)

Summary contact sheets:

![FoundationStereo IMU angle pairs part 1](outputs/foundation_stereo_imu_angle_results_T5_11_33_40/imu_angle_foundation_stereo_contact_sheet_part1.jpg)

![FoundationStereo IMU angle pairs part 2](outputs/foundation_stereo_imu_angle_results_T5_11_33_40/imu_angle_foundation_stereo_contact_sheet_part2.jpg)

The FoundationStereo model ran successfully on all eight IMU-selected pairs. Each pair output a `vis.png` containing the rectified left input and the predicted disparity visualization.

### Interpretation

This is the first successful end-to-end real-data stereo test driven by the GoPro IMU:

```text
original GoPro video -> GPMF gyro -> relative gantry angle -> frame-pair selection -> rectification -> FoundationStereo disparity
```

The result is useful but not yet metric. The missing pieces are:

- GoPro intrinsics and distortion correction,
- camera-to-gantry geometry,
- a physical baseline model from gantry angle and source-to-isocenter/camera radius,
- rectification using known geometry instead of uncalibrated feature homographies,
- conversion from disparity to metric depth using the calibrated baseline.

The immediate experimental takeaway is that angle separation matters. Small angular separations produced much more stable rectification than wide separations in this real video. This matches the earlier multiview DA3 finding where adjacent views often behaved better than widely spread views.

### Follow-up: Even Closer Stereo Pairs And DA3 Intrinsics

The natural question is why not use very close stereo pairs, such as `1-2 deg`. The reason is a tradeoff:

- closer pairs have better overlap, better feature matching, and more reliable rectification,
- but closer pairs also have a smaller stereo baseline, so disparity is smaller and metric depth is more sensitive to sub-pixel disparity error.

For live tracking, the first point may matter more than the second. If the goal is short-time relative motion rather than full absolute depth, `1-3 deg` pairs may be useful.

I therefore prepared a closer pair sweep:

[foundation_stereo_imu_angle_pairs_T5_close](outputs/foundation_stereo_imu_angle_pairs_T5_close)

FoundationStereo outputs:

[foundation_stereo_imu_angle_results_T5_close_11_33_40](outputs/foundation_stereo_imu_angle_results_T5_close_11_33_40)

Summary figures:

![Close IMU pair selection](outputs/foundation_stereo_imu_angle_pairs_T5_close/imu_angle_pair_selection.png)

![Close FoundationStereo pairs part 1](outputs/foundation_stereo_imu_angle_results_T5_close_11_33_40/close_imu_angle_foundation_stereo_contact_sheet_part1.jpg)

![Close FoundationStereo pairs part 2](outputs/foundation_stereo_imu_angle_results_T5_close_11_33_40/close_imu_angle_foundation_stereo_contact_sheet_part2.jpg)

I also ran DA3Nested on the original source images for these same close pairs to extract model-derived intrinsics and model-derived relative rotations:

[da3_imu_angle_close_intrinsics_T5_source_all](outputs/da3_imu_angle_close_intrinsics_T5_source_all)

Combined summary:

[close_pair_quality_da3_summary.csv](outputs/foundation_stereo_imu_angle_results_T5_close_11_33_40/close_pair_quality_da3_summary.csv)

![Close pair angle quality and DA3 summary](outputs/foundation_stereo_imu_angle_results_T5_close_11_33_40/close_pair_angle_quality_da3_summary.png)

| IMU angle | Rectification inliers | DA3 predicted rotation | DA3 rotation error |
|---:|---:|---:|---:|
| `+1.0 deg` | `4067` | `1.073 deg` | `0.077 deg` |
| `-1.0 deg` | `1959` | `0.403 deg` | `0.598 deg` |
| `+2.0 deg` | `496` | `2.079 deg` | `0.082 deg` |
| `-2.0 deg` | `595` | `1.491 deg` | `0.510 deg` |
| `+3.0 deg` | `2798` | `2.908 deg` | `0.094 deg` |
| `-3.0 deg` | `490` | `2.267 deg` | `0.732 deg` |
| `+5.0 deg` | `1811` | `4.957 deg` | `0.042 deg` |
| `-5.0 deg` | `308` | `4.287 deg` | `0.699 deg` |
| `+10.0 deg` | `885` | `11.006 deg` | `1.007 deg` |
| `-10.0 deg` | `492` | `9.198 deg` | `0.800 deg` |

DA3-derived intrinsics, scaled from the 392x224 DA3 processing resolution back to 1280x720, imply an approximate GoPro-like wide field of view:

```text
DA3-derived horizontal FOV: about 84-92 deg
DA3-derived vertical FOV:   about 57-64 deg
```

These values are plausible as a bootstrap pinhole model, but they do not include GoPro lens distortion or stabilization/crop effects.

Interpretation:

- `1-3 deg` pairs are worth testing. They give very strong overlap and, in some cases, excellent DA3/IMU rotation agreement.
- The `+1 deg`, `+2 deg`, `+3 deg`, and `+5 deg` examples are especially encouraging.
- Negative-direction pairs in this clip are less consistent, probably because they occur in different parts of the rotation where the face/background visibility and feature distribution differ.
- For metric depth, `1 deg` may still be too close because the baseline is tiny. For real-time relative positioning, it may be ideal because it behaves more like dense optical stereo/flow with a known angular baseline.

The next step is to use DA3 intrinsics as the bootstrap `K`, combine the IMU angle with an assumed or measured camera-to-isocenter radius, and convert FoundationStereo disparity to a first approximate metric depth map. This should be labelled "DA3/IMU-assisted metric bootstrap" until a physical GoPro calibration is available.

### First Bootstrap Point Clouds

I created first-pass point clouds from the best close IMU-selected pairs:

[run_foundation_stereo_pointclouds.py](/mnt/d/_PROJECTS/DA/scripts/run_foundation_stereo_pointclouds.py:1)

Output directory:

[foundation_stereo_imu_angle_pointclouds_T5_close](outputs/foundation_stereo_imu_angle_pointclouds_T5_close)

Summary:

[pointcloud_summary.json](outputs/foundation_stereo_imu_angle_pointclouds_T5_close/pointcloud_summary.json)

Debug contact sheet:

![Bootstrap point cloud contact sheet](outputs/foundation_stereo_imu_angle_pointclouds_T5_close/pointcloud_contact_sheet.png)

The conversion used:

```text
baseline_m = 2 * assumed_camera_radius_m * sin(abs(delta_angle_deg) / 2)
```

For this first run:

```text
assumed_camera_radius_m = 1.0
```

The scale of every depth/point-cloud output is therefore linear in the assumed radius. If the real camera radius is `1.4 m`, multiply the depths and point coordinates by approximately `1.4`.

| Pair | IMU angle | Assumed baseline | Points saved | Median bootstrap depth |
|---|---:|---:|---:|---:|
| `imu_delta_p001p0deg_f2439_f2452` | `0.995 deg` | `0.0174 m` | `149,562` | `2.24 m` |
| `imu_delta_p003p0deg_f2355_f2373` | `3.002 deg` | `0.0524 m` | `150,762` | `1.61 m` |
| `imu_delta_p005p0deg_f2409_f2439` | `4.999 deg` | `0.0872 m` | `105,129` | `1.31 m` |

Each pair directory contains:

```text
cloud_bootstrap.ply
disparity_px.npy
depth_meter_bootstrap.npy
disparity_vis.png
depth_vis.png
debug_panel.png
K_da3_bootstrap_scaled.txt
calibration_bootstrap.json
```

These point clouds are useful for debugging whether the stereo reconstruction has a plausible shape, but they are not final metric point clouds. The current weaknesses are:

- DA3 intrinsics are being used as a bootstrap pinhole model,
- OpenCV uncalibrated rectification changes the image geometry but does not give us a physically calibrated stereo rig,
- GoPro lens distortion has not been removed,
- the camera orbit radius is assumed rather than measured.

The point clouds do load successfully in Open3D. Their lateral bounding boxes are several meters wide, which is another sign that this is still approximate geometry. The next improvement is to replace uncalibrated rectification with calibrated rectification using DA3 `K`, IMU/gantry relative rotation, and a measured or fitted camera radius.
