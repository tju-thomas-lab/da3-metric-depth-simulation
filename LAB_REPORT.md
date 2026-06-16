# Depth Anything 3 Metric Motion Simulation Report

**Date:** 2026-05-21  
**Project:** Testing DA3 for millimeter-scale phantom and patient-surface motion measurement  
**Primary model:** `depth-anything/DA3NESTED-GIANT-LARGE-1.1`  
**Clinical motivation:** A GoPro-like camera mounted on or near a linear accelerator, observing a phantom or patient surface during treatment.

## Executive Summary

This project tests whether Depth Anything 3 can be used as a calibrated metric depth system for small physical motions. The target signal is millimeter-scale displacement, not just visually plausible depth.

The most important results so far are:

| Setting | Best Result | Interpretation |
|---|---:|---|
| Idealized cube, compact horizontal multi-view group, known extrinsics | `0.51 mm` raw MAE; `0.13 mm` leave-one-out calibrated MAE | DA3 contains a useful, calibratable motion signal in a best-case setup. |
| Featured gantry scene with static room features, known extrinsics | `2.64 mm` raw MAE; `1.65 mm` leave-one-out calibrated MAE | The gantry/couch geometry is harder; still promising but not sub-millimeter. |
| Featured gantry scene with model-derived extrinsics | `27.40 mm` raw MAE; `7.15 mm` leave-one-out calibrated MAE | Model-derived extrinsics are not yet good enough for millimeter measurement. |
| Real-cube-inspired wide-FOV phantom scene, known extrinsics | `15.31 mm` raw MAE; `3.96 mm` leave-one-out calibrated MAE with whole-mask median; `1.86 mm` with a low-percentile ROI statistic | Making the scene visually closer to the real cube made the current estimator worse, but estimator choice matters. |
| Real-cube-inspired wide-FOV phantom scene, model-derived extrinsics | `19.08 mm` raw MAE; `57.58 mm` leave-one-out calibrated MAE | Camera geometry was plausible, but the motion response was not calibratable. |

The current working conclusion is:

> DA3Nested can measure small motion in simulation when geometry is constrained by known camera calibration. Model-derived extrinsics improve when static scene features are present, but they are not yet reliable enough to replace calibration.

## What Is Being Measured

The measurement is differential motion, not absolute depth.

For each rendered motion state:

1. DA3 predicts a depth map from the RGB image set.
2. Pixels inside the cube or torso mask are back-projected into 3D using camera intrinsics.
3. The 3D points are transformed into the common room/world coordinate system.
4. The median world-`z` surface position is used as the position estimate.
5. The `0 mm` frame is subtracted as baseline.

The reported motion is:

```text
measured_motion_mm =
    (median_world_z_at_motion - median_world_z_at_0mm) * 1000
```

The ideal motion curve is:

```text
measured_motion_mm = true_commanded_motion_mm
```

In motion plots, the ideal result is the diagonal `y = x` line.

## Calibration Definitions

A raw motion result can be wrong but still useful if the response is stable and calibratable. Therefore the report separates three measurements:

| Metric | Meaning |
|---|---|
| Raw motion MAE | Direct error between DA3-measured motion and true motion, without correction. |
| Fitted calibration MAE | Error after fitting a linear calibration curve on the same points. This is optimistic but tests whether the response is mathematically correctable. |
| Leave-one-motion-out calibration MAE | Fit the calibration on all but one motion state, then predict the held-out state. This is the stricter calibration score. |

The linear calibration model is:

```text
measured_motion_mm = slope * true_motion_mm + intercept_mm
```

The corrected motion estimate is:

```text
calibrated_motion_mm = (measured_motion_mm - intercept_mm) / slope
```

## Visual Reference: Real Cube Data

The workspace contains a real cube image sequence in `MachineA_cube_T6/`. This sequence changed the simulation strategy. It shows that the clinical setup is better approximated as a gantry-style camera path around the cube and couch, not a simple horizontal orbit.

![Real cube frame contact sheet](outputs/video_review/MachineA_cube_T6_contact_sheet.png)

Important visual observations from the real cube sequence:

- the cube is on a treatment couch,
- the couch often dominates the image,
- the view changes from oblique/lateral to overhead and back,
- the cube has real fiducial holes/markers and real lighting variation,
- the room and linac head provide static visual features.

This real sequence is not yet used as quantitative ground truth. It is used here to guide simulation geometry.

## Experiment 1: Build A Synthetic Ground-Truth Cube

### Question

Can we create a simulated phantom scene where camera calibration, object position, object motion, masks, and depth are all known exactly?

### Method

A simple cube phantom was rendered with an analytic ray-box renderer. For each frame the simulator saved:

- RGB image,
- ground-truth depth,
- cube mask,
- surface normals,
- camera intrinsics,
- camera extrinsics,
- true cube position.

![Synthetic cube renderer contact sheet](outputs/cube_180_worldz_motion_sequence/contact_sheet_debug_panel.png)

### Result

The simulator provides exact ground truth for every pixel and every camera. This makes it possible to test DA3 as a measuring instrument rather than just inspect qualitative depth maps.

### Interpretation

This experiment is the ruler. It does not test DA3 yet; it creates the known reference needed to measure DA3 error.

## Experiment 2: Single-Frame DA3 Metric Depth

### Question

Can single-frame metric DA3 act like a rangefinder for millimeter motion?

### Method

The rendered cube and couch/cube RGB images were passed to single-frame `DA3METRIC-LARGE`. Predicted depth maps were compared against ground-truth depth in the cube mask.

### Result

Single-frame metric depth had large absolute bias and frame-to-frame variation compared with millimeter motion. Earlier notebook measurements showed cube masked depth errors on the order of centimeters to hundreds of millimeters, depending on scene.

### Interpretation

Single-frame DA3 metric depth is not enough for this task. A few millimeters of motion is too small relative to the single-image depth uncertainty and scale bias.

Working conclusion:

> The useful direction is not DA3 as a single-frame rangefinder. The useful direction is DA3 as a multi-view geometry model with camera calibration.

## Experiment 3: Multi-View DA3 With Known Camera Calibration

### Question

Does the nested multi-view model improve metric motion measurement when camera poses are known?

### Method

The model was switched to:

```text
depth-anything/DA3NESTED-GIANT-LARGE-1.1
```

Multiple rendered views of the same cube state were passed to DA3 together. For `4+` view experiments, the true simulated camera extrinsics were supplied to DA3.

### Result

Known-pose multi-view DA3 was much better than single-frame metric DA3. In the idealized cube setup, selected compact view groups measured small world-`z` motion with sub-millimeter raw MAE.

### Interpretation

Known camera geometry provides the constraint DA3 needs. This result justifies continuing with nested multi-view experiments.

## Experiment 4: How Many Camera Views Are Needed?

### Question

How many camera views are needed to measure cube position accurately? Does adding more views always help?

### Method

A half-orbit of `19` possible viewpoints was rendered from `0` to `180 deg` in `10 deg` increments. Cube motion was shared world-`z` motion:

```text
-5, -2, 0, +2, +5 mm
```

Different camera subsets were tested.

![Camera layout illustration for optimum sets](outputs/figures/camera_layouts_optimum_sets.png)

![Motion error by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_error_by_view_count.png)

![Best measured motion curve by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_subsets/motion_curves_best_by_view_count.png)

### Result

| Camera Count | Best Subset | Raw Motion MAE |
|---:|---|---:|
| `1` | `01_single_050` | `16.16 mm` |
| `2` | `02_adjacent_050_060` | `5.41 mm` |
| `3` | `03_adjacent_040_060` | `14.14 mm` |
| `4` | `04_best_120_150` | `0.86 mm` |
| `6` | `06_adjacent_120_170` | `0.52 mm` |
| `8` | `08_adjacent_080_150` | `0.51 mm` |
| `12` | `12_maxspan` | `1.50 mm` |
| `19` | `19_all_000_180` | `4.19 mm` |

### Interpretation

More views did not always help. The best results came from compact adjacent groups of `4-8` cameras. The full `19` view half-orbit was worse.

Likely reasons:

- wide-baseline views see different cube faces,
- a cube is symmetric and visually repetitive,
- opposite-side views may add conflicting evidence,
- the model may prefer compatible overlapping views over a full orbit.

Working conclusion:

> For the idealized cube, the useful range is a compact calibrated group of about `4-8` views, not one view and not all views.

## Experiment 5: Known Extrinsics Versus Model-Derived Extrinsics

### Question

Can DA3 infer the camera extrinsics well enough that we do not need external camera calibration?

### Method

The same image sets were run in two modes:

| Mode | DA3 Receives |
|---|---|
| Known extrinsics | Images, intrinsics, and true camera extrinsics |
| Model-derived extrinsics | Images and intrinsics only |

The downstream motion measurement still used the true simulator frame, because a clinical system must report motion in room coordinates.

![Pose source motion error by subset](outputs/eval/da3_nested_cube_pose_mode_comparison/pose_mode_motion_error_by_subset.png)

![Pose source motion curves](outputs/eval/da3_nested_cube_pose_mode_comparison/pose_mode_motion_curves.png)

### Raw Result

| Subset | Cameras | Known Extrinsics MAE | Model-Derived Extrinsics MAE |
|---|---:|---:|---:|
| `04_best_120_150` | `4` | `0.86 mm` | `17.42 mm` |
| `06_adjacent_120_170` | `6` | `0.52 mm` | `12.10 mm` |
| `08_adjacent_080_150` | `8` | `0.51 mm` | `3.00 mm` |
| `19_all_000_180` | `19` | `4.19 mm` | `14.58 mm` |

### Interpretation

Known extrinsics were clearly better. Withholding extrinsics caused large raw motion errors.

However, this did not fully answer whether model-derived extrinsics are useless, because a biased but stable response might be calibratable. That led to the next experiment.

## Experiment 6: Motion-Response Calibration

### Question

If the raw DA3 motion response is biased, can a calibration curve recover accurate motion?

### Method

For each camera subset, a line was fit:

```text
measured = slope * true + intercept
```

Then the inverse calibration was applied to estimate true motion.

![Known-pose calibration curves](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/motion_calibration_curves.png)

![Raw versus calibrated motion error](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/raw_vs_calibrated_motion_mae.png)

![Calibrated motion error by camera count](outputs/eval/da3_nested_cube_180_worldz_motion_calibration/calibrated_motion_error_by_view_count.png)

### Known-Extrinsics Result

| Subset | Cameras | Slope | R2 | Raw MAE | Fitted Calibration MAE | Leave-One-Out Calibration MAE |
|---|---:|---:|---:|---:|---:|---:|
| `04_best_120_150` | `4` | `0.85` | `0.980` | `0.86 mm` | `0.25 mm` | `0.43 mm` |
| `06_adjacent_120_170` | `6` | `0.88` | `0.995` | `0.52 mm` | `0.12 mm` | `0.29 mm` |
| `08_adjacent_080_150` | `8` | `0.86` | `0.998` | `0.51 mm` | `0.08 mm` | `0.13 mm` |
| `19_all_000_180` | `19` | `-0.15` | `0.152` | `4.19 mm` | `8.39 mm` | `20.10 mm` |

### Model-Derived-Extrinsics Result

![Model-derived-pose calibration curves](outputs/eval/da3_nested_cube_180_worldz_motion_calibration_predpose/motion_calibration_curves.png)

| Subset | Cameras | Slope | R2 | Raw MAE | Fitted Calibration MAE | Leave-One-Out Calibration MAE |
|---|---:|---:|---:|---:|---:|---:|
| `04_best_120_150` | `4` | `5.98` | `0.963` | `17.42 mm` | `0.71 mm` | `1.56 mm` |
| `06_adjacent_120_170` | `6` | `3.33` | `0.759` | `12.10 mm` | `1.10 mm` | `2.00 mm` |
| `08_adjacent_080_150` | `8` | `1.86` | `0.989` | `3.00 mm` | `0.40 mm` | `0.79 mm` |
| `19_all_000_180` | `19` | `2.87` | `0.331` | `14.58 mm` | `4.10 mm` | `8.33 mm` |

### Interpretation

This experiment changed the interpretation.

The best known-extrinsics `8` view subset was not just accurate; it was very linear. A simple linear calibration reduced the fitted residual to `0.08 mm`, with leave-one-motion-out residual `0.13 mm`.

The model-derived `8` view subset was worse raw, but still fairly linear in the idealized cube setup, giving `0.79 mm` leave-one-out calibrated MAE.

However, the full `19` view half-orbit was not calibratable. Its response was not a simple scale error.

Working conclusion:

> A calibration curve can be a valid success criterion, but only when the response is stable and linear. The best idealized known-pose result passes this test.

## Experiment 7: Couch/Floor Cube And Breathing Torso

### Question

Does the method transfer from a clean cube to more realistic geometry?

### Method

Two intermediate phantoms were rendered:

1. Cube on a treatment-couch-like surface with static floor.
2. Analytic torso ellipsoid with breathing-like deformation.

![Couch cube contact sheet](outputs/couch_cube_sequence/contact_sheet_debug_panel.png)

![Torso breathing contact sheet](outputs/torso_breathing_sequence/contact_sheet_debug_panel.png)

![Torso predicted breathing motion](outputs/eval/da3_nested_torso_breathing_504/world_z_motion_pred.png)

### Result

The torso experiment used a simple median world-`z` estimator:

| Source | Motion MAE |
|---|---:|
| Ground-truth depth with same estimator | `1.34 mm` |
| Nested DA3 depth | `2.18 mm` |

### Interpretation

Patient-like geometry is harder. Even ground-truth depth gives `1.34 mm` error with this simple estimator, because a curved non-rigid surface cannot be summarized perfectly by one median height.

Working conclusion:

> Patient and breathing experiments need an ROI-based or surface-correspondence metric, not only a global median world-`z` value.

## Experiment 8: Correcting The Camera Path To A Gantry Orbit

### Question

Is the earlier camera-orbit simulation geometrically consistent with the real linac/cube data?

### Method

The real `MachineA_cube_T6` frames were reviewed. They showed that the real camera path is better approximated by a gantry-style orbit around the couch/cube. I added a new simulator pose:

```text
angle 0 deg   = lateral view from +x
angle 90 deg  = overhead view
angle 180 deg = lateral view from -x
```

### Interpretation

This matters because the earlier best-case horizontal orbit is useful for testing whether DA3 can contain a millimeter motion signal, but it is not the best abstraction of the actual linac setup.

Working conclusion:

> The horizontal-orbit experiments are best-case signal tests. The gantry-orbit experiments are more clinically relevant.

## Experiment 9: Do Static Room Features Help Model-Derived Extrinsics?

### Question

Does DA3 fail to infer extrinsics because the synthetic world is too sparse?

### Method

Two gantry sequences were rendered with the same views and same cube motion:

| Scene | Description |
|---|---|
| Sparse gantry cube | Cube with minimal background. |
| Featured gantry room | Cube on couch with floor, wall, monitor-like panels, posts, and asymmetric markers. |

Both were run with model-derived extrinsics only.

![Sparse gantry cube contact sheet](outputs/simple_gantry_cube_sequence/contact_sheet_debug_panel.png)

![Featured gantry cube contact sheet](outputs/featured_gantry_cube_sequence/contact_sheet_debug_panel.png)

![Static-feature extrinsic comparison](outputs/eval/featured_gantry_scene_comparison/featured_gantry_predicted_pose_comparison.png)

The next two plots show DA3-predicted camera centers against simulator ground truth. Because model-derived extrinsics have arbitrary coordinate frame and scale, the predicted camera rig is similarity-aligned to the true rig first. The remaining offsets are the meaningful errors.

![Sparse gantry predicted camera locations](outputs/eval/da3_nested_simple_gantry_predicted_extrinsics/camera_locations_motion0.png)

![Featured gantry predicted camera locations](outputs/eval/da3_nested_featured_gantry_predicted_extrinsics/camera_locations_motion0.png)

### Predicted-Extrinsics Result

| Metric | Sparse Cube Scene | Featured Room Scene |
|---|---:|---:|
| Scale CV across motion states | `11.26%` | `3.14%` |
| Aligned camera-center RMSE | `336.64 mm` | `33.13 mm` |
| Orbit-angle RMSE | `47.51 deg` | `2.99 deg` |
| Baseline relative error | `46.13%` | `4.56%` |

For the `0 mm` frame specifically:

| Scene | Aligned Camera-Center RMSE |
|---|---:|
| Sparse gantry scene | `291.72 mm` |
| Featured gantry scene | `27.60 mm` |

### Motion Result

| Metric | Sparse Cube Scene | Featured Room Scene |
|---|---:|---:|
| Raw motion MAE | `59.35 mm` | `35.42 mm` |
| Fitted calibration MAE | `170.88 mm` | `2.56 mm` |
| Leave-one-motion-out calibration MAE | `20.39 mm` | `4.65 mm` |
| Motion-response R2 | `0.000` | `0.549` |

### Interpretation

Static features dramatically improved predicted extrinsics:

- camera-center error improved by roughly `10x`,
- orbit-angle error improved by roughly `16x`,
- baseline geometry error improved by roughly `10x`.

But the motion measurement was still not clinically useful. The featured scene’s model-derived pose result remained several millimeters after calibration.

Working conclusion:

> Static scene features help DA3 infer camera geometry, but they do not yet replace known camera calibration.

## Experiment 10: Dense Motion Test On Featured Gantry Scene

### Question

Was the five-point calibration result too optimistic?

### Method

The featured gantry scene was rerun with denser motion:

```text
-10, -9, ..., 0, ..., +9, +10 mm
```

The same `8` gantry views were used:

```text
20, 35, 50, 65, 80, 95, 110, 125 deg
```

Both known-extrinsics and model-derived-extrinsics modes were tested.

![Dense featured gantry known-vs-predicted pose curves](outputs/eval/featured_gantry_dense_pose_mode_comparison/pose_mode_motion_curves.png)

![Dense featured gantry predicted camera locations](outputs/eval/da3_nested_featured_gantry_dense_predicted_extrinsics/camera_locations_motion0.png)

### Result

| Metric | Known Extrinsics | Model-Derived Extrinsics |
|---|---:|---:|
| Raw motion MAE | `2.64 mm` | `27.40 mm` |
| Fitted calibration MAE | `1.45 mm` | `6.43 mm` |
| Leave-one-motion-out calibration MAE | `1.65 mm` | `7.15 mm` |
| Motion-response slope | `1.25` | `-2.78` |
| Motion-response R2 | `0.908` | `0.398` |

Model-derived extrinsics remained geometrically plausible but not measurement-grade:

| Predicted-Extrinsic Metric | Value |
|---|---:|
| Scale CV across 21 motion states | `2.59%` |
| Aligned camera-center RMSE | `32.61 mm` |
| Orbit-angle RMSE | `2.62 deg` |
| Baseline relative error | `4.33%` |

### Interpretation

The dense test reduced the optimism of the five-point calibration.

Known extrinsics remained clearly better than model-derived extrinsics, but even known extrinsics were not sub-millimeter in the featured gantry scene. The harder geometry, couch dominance, static clutter, and simple median estimator all likely contribute.

Working conclusion:

> The more clinically relevant gantry scene currently gives millimeter-level but not sub-millimeter performance with known extrinsics, and poor performance with model-derived extrinsics.

## Experiment 11: Real-Cube-Inspired Wide-FOV Gantry Scene

### Question

Does making the synthetic phantom look more like the real `MachineA_cube_T6` sequence improve DA3Nested motion measurement and model-derived camera calibration?

### Method

The renderer was extended to a more realistic cube-on-couch scene:

- a white cube with fiducial-like black holes and surface markings,
- a dark carbon-fiber-like treatment couch,
- static room/linac background panels,
- a wider synthetic GoPro-like field of view of `108 deg`,
- gantry-style camera angles around the phantom:

```text
20, 35, 50, 65, 80, 95, 110, 125 deg
```

The cube and couch were moved together in world `z` by every `1 mm` from `-10` to `+10 mm`, simulating couch vertical motion. DA3Nested was run twice: once using the known simulator extrinsics, and once using DA3's model-derived extrinsics.

![Real-cube-inspired gantry contact sheet](outputs/realistic_gantry_cube_dense_motion_sequence/contact_sheet_debug_panel.png)

![Real-cube-inspired known-vs-model pose curves](outputs/eval/realistic_gantry_dense_pose_mode_comparison/pose_mode_motion_curves.png)

![Real-cube-inspired predicted camera locations](outputs/eval/da3_nested_realistic_gantry_dense_predicted_extrinsics/camera_locations_motion0.png)

### Result

| Metric | Known Extrinsics | Model-Derived Extrinsics |
|---|---:|---:|
| Raw motion MAE | `15.31 mm` | `19.08 mm` |
| Fitted calibration MAE | `3.57 mm` | `25.32 mm` |
| Leave-one-motion-out calibration MAE | `3.96 mm` | `57.58 mm` |
| Motion-response slope | `2.87` | `0.35` |
| Motion-response R2 | `0.662` | `0.027` |

The model-derived camera locations were much better than in the original sparse cube scene:

| Predicted-Extrinsic Metric | Value |
|---|---:|
| Scale CV across 21 motion states | `2.27%` |
| Aligned camera-center RMSE | `29.70 mm` |
| Orbit-angle RMSE | `1.28 deg` |
| Forward-axis RMSE | `10.69 deg` |
| Baseline relative error | `4.53%` |

For the `0 mm` motion state, the aligned camera-center RMSE was `27.04 mm` and orbit geometry was visually close to the simulator gantry arc.

### Interpretation

This experiment separates camera-pose quality from depth-motion quality.

The extra visual structure helped DA3 infer a plausible camera path. The camera centers, relative baselines, and orbit angles were close enough that the predicted extrinsics are no longer random. However, the measured motion curve was poor. With known extrinsics, the response was partially linear but biased and noisy. With model-derived extrinsics, the response had almost no useful linear relationship to the true motion (`R2 = 0.027`), so a calibration curve would not generalize.

The likely explanation is that the current measurement method is too crude for this scene. The global cube-mask median mixes several visible cube faces, couch-dominant views, wide-FOV perspective effects, and DA3 depth priors. A more realistic image helped camera localization, but it did not preserve the small world-`z` displacement signal.

Working conclusion:

> The next improvement should be the motion estimator, not just the renderer. A cube-face plane fit, fiducial-local ROI, or surface-correspondence tracker is needed before moving to patient breathing meshes.

## Experiment 12: Motion Estimator Sweep On Real-Cube-Inspired Scene

### Question

Was the poor real-cube-inspired result caused partly by using the median of the whole cube mask?

### Method

The DA3 outputs from Experiment 11 were reused; no new model inference was run. For each view, pixels inside the cube mask were projected into world coordinates and summarized by a simple world-`z` statistic:

```text
5th, 10th, 25th, 50th, 75th, 90th, and 95th percentile
```

The `50th` percentile is the previous whole-mask median method. The per-view values were combined by taking the median across the `8` gantry views. This is a quick proxy for asking whether a face-local or ROI-local measurement would be better than the whole cube mask.

![Known-extrinsics statistic sweep curves](outputs/eval/realistic_gantry_dense_known_stat_sweep/motion_stat_sweep_curves.png)

![Known-extrinsics statistic sweep summary](outputs/eval/realistic_gantry_dense_known_stat_sweep/motion_stat_sweep_summary.png)

![Model-derived-extrinsics statistic sweep summary](outputs/eval/realistic_gantry_dense_predpose_stat_sweep/motion_stat_sweep_summary.png)

### Result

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

This supports the hypothesis that the whole-mask median is a weak estimator in the realistic cube scene. With known extrinsics, a simple low-percentile statistic improved calibrated error from `3.96 mm` to `1.86 mm`. That is still not as good as the idealized cube result, but it is a substantial improvement without rerunning DA3.

The improvement did not transfer to model-derived extrinsics. Those curves remain poorly linear, so the model-derived-pose failure is not just a mask-statistic problem.

Working conclusion:

> Known camera calibration plus a better ROI/face estimator is the next plausible route to useful millimeter measurement. Model-derived extrinsics still need separate work.

### Follow-Up: Oracle Face-Plane Estimator

A cube-face plane estimator was also tested using simulator normals as an oracle face mask. This asked whether isolating the physical top face and fitting a plane would beat the simple percentile estimator.

For the real-cube-inspired known-extrinsics scene, the `z+` face-plane estimator gave:

| Estimator | Raw Nonzero MAE | Leave-One-Out Calibrated MAE | Slope | R2 |
|---|---:|---:|---:|---:|
| Whole-mask median | `15.31 mm` | `3.96 mm` | `2.87` | `0.662` |
| Whole-mask `p5` | `13.48 mm` | `1.86 mm` | `3.30` | `0.888` |
| Oracle `z+` face plane | `13.70 mm` | `3.74 mm` | `2.52` | `0.701` |

This means the current failure is not solved by a simple least-squares top-face plane fit. The low-percentile statistic is still the best simple estimator so far. A practical ROI estimator should probably target stable fiducial-local regions or robust surface correspondence rather than fitting all visible top-face pixels.

## Overall Conclusions

### What Is Strong

The idealized cube experiments show that DA3Nested can preserve a small differential motion signal. With compact adjacent views and known extrinsics, the response is highly linear and calibratable.

Best idealized result:

| Quantity | Value |
|---|---:|
| Views | `8` adjacent views |
| Raw MAE | `0.51 mm` |
| Fitted calibration MAE | `0.08 mm` |
| Leave-one-motion-out calibration MAE | `0.13 mm` |
| R2 | `0.998` |

### What Is Not Yet Strong

The more clinically relevant gantry scene is harder.

Best dense featured-gantry known-extrinsics result:

| Quantity | Value |
|---|---:|
| Views | `8` gantry views |
| Raw MAE | `2.64 mm` |
| Fitted calibration MAE | `1.45 mm` |
| Leave-one-motion-out calibration MAE | `1.65 mm` |
| R2 | `0.908` |

Model-derived extrinsics are not yet accurate enough for millimeter measurement, even though static scene features make them much closer.

The real-cube-inspired scene makes this clearer: predicted camera geometry can be plausible while the motion curve is still unusable. Extrinsic calibration is necessary, but not sufficient. The depth estimator and ROI motion estimator also have to preserve the specific millimeter-scale motion signal.

### Current Technical Position

1. Use `DA3NESTED-GIANT-LARGE-1.1`, not single-frame DA3, for this problem.
2. Known camera extrinsics are currently required for serious metric motion measurement.
3. A small compatible view group is better than using every available view.
4. Linear calibration is a meaningful success criterion, but only if validated with held-out motion points.
5. The real cube data implies a gantry-style simulator, not the original horizontal orbit.
6. Static room/couch features help DA3 infer extrinsics, but do not yet remove the need for calibration.
7. Realistic phantom texture helps camera-pose recovery more than it helps depth-motion recovery.
8. Patient-like breathing tests need ROI or surface-correspondence metrics.

## Next Work

The next useful work should focus on improving the estimator on `MachineA_cube_T6`-style simulations rather than adding more abstract cube tests.

## Real-Time Interpretation: One Camera On A Rotating Gantry

The adjacent-view result suggests a possible clinical acquisition strategy:

> A single calibrated camera on a rotating gantry could act like a short-baseline multi-view system by using a sliding temporal window of recent frames.

This is not the same as having many simultaneous cameras. It is a time-multiplexed approximation:

```text
frame at time t-3, angle a-3
frame at time t-2, angle a-2
frame at time t-1, angle a-1
frame at time t,   angle a
```

DA3Nested would process this short adjacent-angle bundle and return depth/geometry for the current local arc. The live position estimate would then be computed in room coordinates using the calibrated gantry/camera pose for each frame.

The main advantage is that the best synthetic results already came from adjacent views, not from a full half-orbit. This makes a real-time sliding window plausible: the system may only need a short arc of nearby gantry angles, not a full rotation.

The main limitation is motion during the window. DA3Nested assumes the input views describe one mostly static scene. Patient breathing or couch motion during the sliding window violates that assumption. Therefore, the usable window is constrained by both angular baseline and motion speed:

```text
large enough angle span to improve depth
small enough time span that patient/phantom motion is approximately constant
```

A practical live system would probably have three layers:

1. **Calibrated acquisition:** use known camera intrinsics and known camera-to-room extrinsics from gantry angle.
2. **Short-window DA3Nested depth:** run DA3Nested on a small adjacent view bundle, for example `4-8` recent frames.
3. **Temporal motion filter:** estimate ROI/plane/fiducial motion at each update, then smooth with a state-space filter such as a Kalman filter or breathing-model fit.

There are two possible update modes:

| Mode | Description | Tradeoff |
|---|---|---|
| Causal live estimate | Use only frames already acquired, ending at current time. | Minimal latency, less angular context. |
| Delayed high-confidence estimate | Use frames just before and just after the target time. | Better geometry, but delayed output. |

For treatment guidance, the causal mode is more relevant. For offline validation, the delayed mode is useful because it estimates the best possible performance of the rotating-camera idea.

The next simulation should therefore stop treating view count as simultaneous cameras and instead model gantry time:

```text
gantry angle(t)
camera pose(t)
phantom/patient motion(t)
sliding DA3 window centered at or ending at t
measured position(t)
```

Success should be judged by live tracking error, not only static-position error:

```text
tracking_error(t) = estimated_position(t) - true_position(t)
```

This framing also gives a concrete way to move from cube motion to breathing motion. First test a cube with known sinusoidal `z(t)` motion while the camera rotates. Then test patient-like breathing meshes with known surface displacement fields.

## Experiment 13: First Causal Live-Tracking Pilot

### Question

Can one rotating calibrated camera produce live position estimates by feeding DA3Nested a short causal window of recent gantry frames?

### Method

A new time sequence was rendered with the real-cube-inspired phantom:

- one camera moves from `80` to `150 deg`,
- `15` frames are rendered,
- cube and couch move together in world `z`,
- motion is sinusoidal with `5 mm` amplitude,
- camera intrinsics/extrinsics are known,
- DA3Nested is run on causal windows ending at the target frame.

This simulates a live system where the current estimate can only use frames already acquired.

![Live gantry sinusoidal sequence](outputs/live_realistic_gantry_cube_sine_sequence/contact_sheet_debug_panel.png)

Two important implementation constraints appeared immediately:

1. `align_to_input_ext_scale=True` cannot be used with a single-frame window because pose-scale alignment is degenerate.
2. A two-frame window was also degenerate for DA3's Umeyama pose alignment in this arc.

Therefore, the first usable known-extrinsics live windows were `4` and `8` frames.

Two live estimators were tested:

| Estimator | Meaning |
|---|---|
| Target-frame estimator | Use only the target frame's DA3 depth from the causal window. |
| Window-linear estimator | Estimate all frames in the window, fit a short local line, and evaluate it at the target time. |

![Live tracking target-frame curves, p95](outputs/eval/live_realistic_gantry_tracking_p95/live_tracking_curves.png)

![Live tracking target-frame error, p95](outputs/eval/live_realistic_gantry_tracking_p95/live_tracking_error_by_window.png)

### Result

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

This first live-tracking pilot is not measurement-grade. The raw target-frame estimates are extremely biased, and the calibrated errors are several millimeters. The best result was approximately `4.5 mm` leave-one-out calibrated MAE with a `4`-frame causal window.

The result is still informative:

- `4` frames were better than `8` frames, supporting the idea that a short adjacent window is preferable.
- Once the object moves during the DA3 window, the static-scene assumption becomes a real limitation.
- A longer window gives more parallax but mixes more object motion, which appears to hurt more than it helps in this pilot.
- Single-frame and two-frame known-extrinsics DA3Nested windows are not directly usable with DA3's current pose-scale alignment.

Working conclusion:

> A real-time gantry approach is plausible as an experimental direction, but the current DA3Nested sliding-window setup is not yet accurate enough for millimeter tracking during motion. The next live experiment should reduce the motion-within-window problem: either use a shorter angular/time window that still avoids pose-alignment degeneracy, or motion-compensate the input frames before DA3.

## Experiment 14: Stereo-Specific Reconstruction Branch

### Question

If adjacent gantry views behave like stereo, should we use a stereo-specific model such as `NVlabs/FoundationStereo` instead of DA3Nested for local depth reconstruction?

### Rationale

The best DA3Nested static results came from adjacent camera arcs. That suggests a rotating camera can provide stereo pairs over time. Unlike DA3Nested, FoundationStereo is explicitly trained to estimate dense disparity from a rectified stereo pair. This is closer to the geometry of two nearby gantry frames.

FoundationStereo requires:

- a left/right image pair,
- rectified and undistorted images,
- horizontal epipolar lines,
- intrinsics and stereo baseline to convert disparity to metric depth:

```text
depth_m = fx * baseline_m / disparity_px
```

### Simulated Stereo Pair Preparation

A new preparation script converts calibrated simulated gantry views into FoundationStereo-style inputs:

[prepare_foundation_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/prepare_foundation_stereo_pairs.py:1)

The script:

1. selects two simulated gantry views at the same motion state,
2. computes their relative pose,
3. uses OpenCV stereo rectification,
4. rotates vertical rectifications into horizontal stereo when needed,
5. writes `left.png`, `right.png`, `K.txt`, rectified GT depth, and rectified cube mask.

Prepared simulated pairs:

![FoundationStereo simulated rectified pairs](outputs/foundation_stereo_sim_pairs_motion0_rectified/contact_sheet_debug_panel.png)

The most useful adjacent pairs had a baseline of about `0.334 m` for `15 deg` gantry separation.

### FoundationStereo Setup Status

The repository was cloned to:

```text
/mnt/d/_PROJECTS/FoundationStereo
```

The runner is ready:

[run_foundation_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/run_foundation_stereo_pairs.py:1)

However, the model checkpoint download from Google Drive failed with a quota error:

```text
Too many users have viewed or downloaded this file recently.
```

Only `cfg.yaml` downloaded. The required file is still missing:

```text
/mnt/d/_PROJECTS/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
```

Once that file is present, the simulated pairs can be run with:

```bash
PYTHONPATH=src python3 scripts/run_foundation_stereo_pairs.py \
  --pairs-dir outputs/foundation_stereo_sim_pairs_motion0_rectified \
  --out outputs/foundation_stereo_sim_pairs_motion0_outputs \
  --ckpt /mnt/d/_PROJECTS/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
```

Then evaluate with:

```bash
PYTHONPATH=src python3 scripts/evaluate_foundation_stereo_depth.py \
  --pairs-dir outputs/foundation_stereo_sim_pairs_motion0_rectified \
  --pred-root outputs/foundation_stereo_sim_pairs_motion0_outputs \
  --out outputs/eval/foundation_stereo_sim_pairs_motion0
```

### Stereo Sanity Check With OpenCV SGBM

While FoundationStereo weights are unavailable, an OpenCV SGBM baseline was run on the same rectified simulated pairs:

[run_opencv_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/run_opencv_stereo_pairs.py:1)

![OpenCV stereo simulated depth error summary](outputs/eval/opencv_stereo_sim_pairs_motion0_rectified/foundation_stereo_depth_error_summary.png)

| Pair Angles | Baseline | Masked Cube Depth MAE |
|---|---:|---:|
| `20-35 deg` | `0.334 m` | `23.22 mm` |
| `35-50 deg` | `0.334 m` | `17.74 mm` |
| `50-65 deg` | `0.334 m` | `13.28 mm` |
| `65-80 deg` | `0.334 m` | `17.44 mm` |
| `80-95 deg` | `0.334 m` | `17.32 mm` |

The later `95-110` and `110-125` rectified pairs had too few valid cube pixels after the SGBM validity filter and are not useful in this baseline.

### Real Cube Pair Preparation

Real frames from `MachineA_cube_T5_filtered` were also prepared with uncalibrated feature-based rectification:

[prepare_real_uncalibrated_stereo_pairs.py](/mnt/d/_PROJECTS/DA/scripts/prepare_real_uncalibrated_stereo_pairs.py:1)

![Real uncalibrated stereo candidate pairs](outputs/foundation_stereo_real_uncalibrated_pairs_T5/contact_sheet_debug_panel.png)

This is qualitative only. It can feed a stereo network for visual disparity, but it cannot produce trustworthy metric depth unless we know:

- GoPro intrinsics and lens distortion,
- camera pose or gantry angle for each frame,
- scale/baseline between the two selected frames.

### DA3 Pose/Intrinsic Estimates On Real Stereo Candidates

DA3Nested was then run on the real cube candidate pairs to estimate model-derived intrinsics and extrinsics:

[run_da3_real_stereo_pair_poses.py](/mnt/d/_PROJECTS/DA/scripts/run_da3_real_stereo_pair_poses.py:1)

Selection rule:

```text
fundamental-matrix inliers >= 80
```

This selected the three clearest/most stable candidate pairs and skipped `2517-2586`, which had only `21` inliers.

DA3 was run on the **original source frames** for pose/intrinsic estimation. This is the preferred mode because the OpenCV rectified images are projectively warped and no longer represent the original camera model.

![DA3 real stereo source-pair pose summary](outputs/da3_real_stereo_pair_poses_T5_source/da3_real_stereo_pair_pose_summary.png)

| Pair | OpenCV Inliers | DA3 Predicted Baseline | DA3 Relative Rotation | Mean Predicted `fx` | Mean Predicted `fy` |
|---|---:|---:|---:|---:|---:|
| `0036-0103` | `88` | `0.0889` | `7.87 deg` | `186.7` | `176.0` |
| `0771-0840` | `126` | `0.0819` | `12.05 deg` | `151.6` | `136.4` |
| `1513-1577` | `100` | `0.0908` | `11.58 deg` | `188.6` | `176.9` |

The same DA3 test was also run on the rectified images for comparison:

![DA3 real stereo rectified-pair pose summary](outputs/da3_real_stereo_pair_poses_T5_rectified/da3_real_stereo_pair_pose_summary.png)

The rectified-image estimates were much less consistent. For example, predicted baselines ranged from `0.0089` to `0.5823` in DA3 arbitrary units. This is expected: uncalibrated OpenCV rectification is useful for stereo matching, but it is not a physically meaningful camera model for DA3 pose estimation.

### OpenCV Disparity On Real Rectified Pairs

OpenCV SGBM was also run on the selected real rectified pairs:

[run_opencv_real_rectified_disparity.py](/mnt/d/_PROJECTS/DA/scripts/run_opencv_real_rectified_disparity.py:1)

![OpenCV real rectified disparity pairs](outputs/opencv_real_rectified_disparity_T5/contact_sheet_debug_panel.png)

This output is disparity-only and qualitative. It is not metric depth because the real pairs do not yet have calibrated intrinsics, distortion correction, or known baseline.

### Interpretation Of Real-Pair Pose Results

The DA3 source-frame pose estimates are encouraging in one limited sense: the selected real pairs produce similar model-derived baseline magnitudes and plausible relative rotations. However, these extrinsics are still in DA3's arbitrary coordinate scale. They are not a replacement for a physical GoPro/gantry calibration.

For the stereo branch, the practical path is:

1. Use OpenCV/feature matching only to select candidate adjacent pairs and check rectifiability.
2. Use real camera intrinsics and gantry encoder geometry for metric rectification.
3. Use FoundationStereo, once weights are available, to produce metric disparity/depth.
4. Use DA3's predicted extrinsics only as a diagnostic or fallback, not as the primary metric calibration.

### Interpretation

The rotating-camera idea is geometrically valid as stereo, but only after rectification. For a real gantry camera, every adjacent pair is a calibrated stereo pair if the camera intrinsics and gantry pose are known.

The immediate result is that the stereo-specific path is now set up, but FoundationStereo inference is blocked by the missing checkpoint. The OpenCV sanity check shows that the rectified simulated pairs can already produce metric depth, but classical stereo is still at centimeter-level depth error on this synthetic cube. FoundationStereo is the right next model to test because it may reduce this error substantially.

Working conclusion:

> The next stereo-specific milestone is to run FoundationStereo on the prepared simulated pairs, then compare its metric depth and motion sensitivity against DA3Nested on the same adjacent gantry windows.

Recommended next experiments:

1. Replace the global median motion estimator with a cube-face plane fit or ROI-based surface tracker.
2. Recast the adjacent-view experiment as a sliding temporal window from one rotating camera.
3. Test cube-only motion separately from couch-plus-cube vertical motion.
4. Add camera distortion explicitly instead of approximating GoPro optics with a wide pinhole FOV.
5. Use gantry angles estimated from the real frame sequence.
6. Test whether calibration fitted on one synthetic session transfers to another synthetic session with changed lighting or texture.
7. Move from cube to realistic patient mesh or SMPL-like breathing/head-neck motion only after the cube pipeline is stable.
