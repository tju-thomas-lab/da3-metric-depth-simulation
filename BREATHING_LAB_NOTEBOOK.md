# Breathing Trial Lab Notebook

## Project Aim

Use the calibrated deep-breathing dataset in `D:\Breathing\Trial` to test whether video-derived surface/motion signals can recover respiratory motion measured by VICON markers.

Initial goals:

1. Test whether a single monocular video can recover a breathing trace.
2. If multiview is needed, compare DA3 with known calibrated camera geometry against DA3's model-derived intrinsics/extrinsics.
3. Verify calibration carefully before trusting any metric depth or point cloud.

Lessons carried over from the DA3 gantry work:

- Adjacent/nearby views are often more useful than widely opposing views for coherent point clouds.
- Point clouds from uncalibrated rectification are not trustworthy.
- Bootstrap intrinsics/extrinsics are useful diagnostics, not ground truth.
- Debug figures are required at every stage.

---

## Dataset Inventory

**Date:** 2026-05-22

Root:

```text
/mnt/d/Breathing/Trial
```

Subject/session folder:

```text
/mnt/d/Breathing/Trial/MMC17
```

Deep-breathing video folder:

```text
/mnt/d/Breathing/Trial/MMC17/DB
```

DB videos:

| Group | Cameras | Intended use |
|---|---|---|
| `T` close tripod views | `T1-T6` | Best candidates for breathing/torso motion because they are close to the subject |
| `M` wall views | `M1-M6` | Better suited to gross body/walking tracking because they see more of the room and less detailed torso motion |

Most DB videos are:

```text
3840x2160, 29.970 fps, 1284 frames
```

Exception:

```text
MMC17_DB_T6.mov: 3840x2160, 23.976 fps, 1036 frames
```

VICON marker files:

```text
/mnt/d/Breathing/Trial/MMC17/CLIN_DB.c3d
/mnt/d/Breathing/Trial/MMC17/CLIN_DB.csv
```

The exported CSV has:

```text
4276 VICON frames
72 labels
columns: frame,label,X,Y,Z
```

The metadata file:

```text
/mnt/d/Breathing/Trial/MMC17/MMC17_matrices.json
```

contains:

```text
CLIN_DB startFrame = 572
```

Working assumption for now:

```text
DB video frame 0 corresponds to VICON frame 572
VICON frame rate is approximately 100 Hz
```

This alignment still needs to be validated.

Representative DB camera views:

![DB first frames](outputs/breathing_trial/db_first_frames_contact_sheet.jpg)

Representative DBECal calibration views:

![DBECal mid frames](outputs/breathing_trial/dbe_cal_mid_frames_contact_sheet.jpg)

Interpretation:

- The `T` cameras are close tripod views. These are the appropriate first cameras for respiratory motion because breathing is a small torso-surface signal and benefits from high image scale.
- The `M` cameras are wall-positioned/wide views. They are likely useful for gross body/walking tracking, but they are poor first choices for small breathing motion because the torso occupies fewer pixels.
- `T6`, `T4`, and `T5` are the first useful single-camera candidates.
- `DBECal` videos show a checkerboard/calibration board and should be used to recover physical camera calibration. I have not yet converted these videos into calibrated intrinsics/extrinsics.

---

## Experiment 001: Build VICON Breathing Reference

**Purpose:** Create a reference breathing trace from VICON markers before comparing any video-derived motion.

Script:

[build_breathing_vicon_reference.py](/mnt/d/_PROJECTS/DA/scripts/build_breathing_vicon_reference.py:1)

Chest/torso marker grid used:

```text
R11 R12 L11 L12
R21 R22 L21 L22
R31 R32 L31 L32
R41 R42 L41 L42
```

Method:

1. Load `CLIN_DB.csv`.
2. Extract the 16 chest-grid markers.
3. Interpolate short missing marker gaps.
4. Compute displacement relative to the first ~100 VICON frames.
5. Build a breathing reference using the first PCA component of all 3D chest-marker displacements.
6. Sign the PCA trace to correlate with weighted marker `Z` displacement from `MMC17_matrices.json`.
7. Extract the DB-video-aligned VICON window starting at VICON frame `572`.

Outputs:

- [clin_db_vicon_breathing_reference_full.csv](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_full.csv:1)
- [clin_db_vicon_breathing_reference_video_window.csv](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv:1)
- [clin_db_vicon_breathing_reference_summary.json](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_summary.json:1)

Reference plot:

![VICON breathing reference](outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference.png)

Interpretation:

The VICON marker grid contains a clear repeating respiratory signal. This gives us a usable reference trace for video comparisons. The largest unresolved issue is exact temporal alignment between video and VICON; the current run uses the metadata start frame directly.

---

## Experiment 002: Simple Monocular Fixed-ROI Optical Flow

**Purpose:** Test the simplest possible monocular breathing signal before using Sapiens or DA3.

**Status after review:** rejected as a serious measurement method. The regions are hand-drawn image boxes, not anatomical segmentations. They mix patient, couch/table, marker patches, clothing, and static background. These results are retained only as a failed baseline.

Script:

[run_monocular_breathing_roi_trace.py](/mnt/d/_PROJECTS/DA/scripts/run_monocular_breathing_roi_trace.py:1)

Method:

1. Select fixed chest, abdomen, and static-table ROIs in one video.
2. Sample the video.
3. Compute dense Farneback optical flow.
4. Use median flow in each ROI.
5. Table-correct the chest/abdomen motion.
6. Compare against the VICON PCA breathing trace.

Tested cameras:

```text
MMC17_DB_T6.mov
MMC17_DB_T4.mov
```

Outputs:

- [T6 ROI summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_roi_T6/monocular_roi_summary.json:1)
- [T4 ROI summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_roi_T4/monocular_roi_summary.json:1)

Debug plots:

![T6 ROI trace](outputs/breathing_trial/monocular_roi_T6/monocular_roi_vs_vicon.png)

![T4 ROI trace](outputs/breathing_trial/monocular_roi_T4/monocular_roi_vs_vicon.png)

Result:

| Camera | Best fixed-ROI correlation vs VICON |
|---|---:|
| `T6` | `0.17` |
| `T4` | `0.16` |

Interpretation:

The fixed-ROI dense-flow baseline is weak and methodologically poor. Large ROIs average together body texture, couch/table, marker artifacts, and unrelated appearance changes. This should not be used to support any breathing accuracy claim.

The useful conclusion is negative: coarse image boxes are too blunt. We need at least a person detector mask, and preferably Sapiens body parsing or another real anatomical segmentation.

---

## Experiment 003: Sparse KLT Monocular Tracking

**Purpose:** Test whether trackable torso features/markers carry the breathing signal better than dense median flow.

**Status after review:** useful as a signal-existence check, but still not acceptable as the final monocular method because it used fixed chest/abdomen/table boxes.

Script:

[run_monocular_breathing_klt_trace.py](/mnt/d/_PROJECTS/DA/scripts/run_monocular_breathing_klt_trace.py:1)

Method:

1. Initialize Shi-Tomasi features in chest, abdomen, and static-table ROIs.
2. Track points through the video with pyramidal Lucas-Kanade optical flow.
3. Use median displacement in each ROI.
4. Table-correct the torso motion.
5. Compare against VICON over a lag search of `-3` to `+3 s`.

Outputs:

- [T6 KLT summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_klt_T6/monocular_klt_summary.json:1)
- [T4 KLT summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_klt_T4/monocular_klt_summary.json:1)

Debug figures:

![T6 KLT trace](outputs/breathing_trial/monocular_klt_T6/monocular_klt_vs_vicon.png)

![T6 KLT debug frames](outputs/breathing_trial/monocular_klt_T6/monocular_klt_debug_frames.jpg)

![T4 KLT trace](outputs/breathing_trial/monocular_klt_T4/monocular_klt_vs_vicon.png)

![T4 KLT debug frames](outputs/breathing_trial/monocular_klt_T4/monocular_klt_debug_frames.jpg)

Results:

| Camera | Best signal | Corr vs VICON | Lag |
|---|---|---:|---:|
| `T6` | torso mean horizontal KLT | `0.69` | `+2.7 s` |
| `T6` | chest vertical KLT | `0.47` | `+2.55 s` |
| `T4` | chest vertical KLT | `0.53` | `-1.5 s` |

Interpretation:

Sparse KLT is a much stronger signal detector than dense ROI flow. This suggests that visible torso markers/body features do contain a respiratory signal. However, because the features were initialized from manually chosen image boxes, the result may partly reflect lucky region choice rather than a generalizable monocular method.

The large best-fit lags also mean the video/VICON alignment is not yet robust. Before making claims about accuracy, we need to resolve timing.

The fact that `T6` horizontal motion correlates best is plausible: `T6` is a side/oblique view, so AP chest/abdomen expansion projects strongly into image horizontal motion.

---

## Experiment 004: Detector-Derived Person Mask KLT

**Purpose:** Replace the rejected fixed image ROIs with an actual person detector/segmentation mask. This is the minimum acceptable step before Sapiens. The aim is not to create anatomical chest segmentation yet; it is to stop tracking background/table regions by construction.

Script:

[run_monocular_breathing_yolo_person_trace.py](/mnt/d/_PROJECTS/DA/scripts/run_monocular_breathing_yolo_person_trace.py:1)

Method:

1. Run Ultralytics YOLO segmentation on each sampled frame.
2. Select the largest/most-central `person` instance.
3. Build three detector-derived regions:
   - `person_all`: the whole detected person mask.
   - `person_upper_band`: an upper bbox-relative slice inside the person mask.
   - `person_mid_band`: a middle bbox-relative slice inside the person mask.
4. Initialize Shi-Tomasi/KLT features only inside these masks.
5. Track features through the video with pyramidal Lucas-Kanade optical flow.
6. Compare median feature displacement against the VICON chest-grid PCA breathing trace over a `-3` to `+3 s` lag search.

Outputs:

- [T6 person-mask summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_yolo_person_T6/person_mask_summary.json:1)
- [T4 person-mask summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_yolo_person_T4/person_mask_summary.json:1)

Debug figures:

![T6 YOLO person-mask trace](outputs/breathing_trial/monocular_yolo_person_T6/person_mask_vs_vicon.png)

![T6 YOLO person-mask debug frames](outputs/breathing_trial/monocular_yolo_person_T6/person_mask_debug_frames.jpg)

![T4 YOLO person-mask trace](outputs/breathing_trial/monocular_yolo_person_T4/person_mask_vs_vicon.png)

![T4 YOLO person-mask debug frames](outputs/breathing_trial/monocular_yolo_person_T4/person_mask_debug_frames.jpg)

Results:

| Camera | Best detector-mask signal | Corr vs VICON | Lag |
|---|---|---:|---:|
| `T6` | `person_upper_band_klt_dx_px` | `0.59` | `-1.7 s` |
| `T6` | `person_mid_band_klt_dx_px` | `0.48` | `-1.7 s` |
| `T4` | `person_all_klt_dy_px` | `0.67` | `+2.6 s` |
| `T4` | `person_mask_area_px` | `0.23` | `-1.4 s` |

Interpretation:

This is cleaner than fixed ROIs because the tracked features are constrained to a detected person silhouette. It also gives a real debug image showing what the algorithm believes is the patient.

The result is mixed. `T4` whole-person vertical KLT reaches about the same correlation as the earlier hand-box KLT, while `T6` drops from the hand-box result. This suggests the old `T6` fixed ROI probably benefited from manually selecting a favorable region and should not be treated as a robust method.

The YOLO masks are still not good anatomical segmentations. They identify the person but do not know chest, abdomen, couch contact, clothing, or marker patches. The debug sheets show that the mask is broad and sometimes includes visually ambiguous body/table-adjacent regions. Therefore, YOLO person segmentation is only a minimum detector baseline. The next proper monocular experiment should use Sapiens segmentation/body parsing to isolate torso anatomy.

The persistent multi-second best lags are still a major warning. The current video/VICON temporal alignment assumption is not good enough for quantitative motion accuracy.

---

## Experiment 005: Sapiens Torso Segmentation KLT

**Purpose:** Use real Sapiens segmentation output instead of fixed boxes or a whole-person detector. This directly addresses the segmentation problem: the trace should come from anatomical torso/upper-clothing labels, not the couch, table, or manually selected image rectangles.

Script:

[run_monocular_breathing_sapiens_trace.py](/mnt/d/_PROJECTS/DA/scripts/run_monocular_breathing_sapiens_trace.py:1)

Model actually used:

```text
Sapiens2 0.4B segmentation
/home/dave/sapiens2_host/seg/sapiens2_0.4b_seg.safetensors
```

Key Sapiens labels:

| Label | Meaning |
|---:|---|
| `22` | `Torso` |
| `23` | `Upper_Clothing` |

Mask regions tested:

| Region | Labels |
|---|---|
| `sapiens_torso_core` | `22, 23` |
| `sapiens_upper_body` | `1, 3, 11, 16, 20, 22, 23` |
| `sapiens_body_all` | all non-background body/apparel labels |

Method:

1. Sample video frames at about `4 fps`, resized to `640 px` width for this first pass.
2. Run Sapiens segmentation on each sampled frame and save the class-label maps.
3. Build anatomical masks from the saved labels.
4. Initialize and refresh KLT features only inside those masks.
5. Compare median feature displacement and mask area against the VICON chest-grid PCA trace using the same `-3` to `+3 s` lag search.

Outputs:

- [T4 Sapiens summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_sapiens_T4/sapiens_summary.json:1)
- [T6 Sapiens summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/monocular_sapiens_T6/sapiens_summary.json:1)

Debug figures:

![T4 Sapiens trace](outputs/breathing_trial/monocular_sapiens_T4/sapiens_vs_vicon.png)

![T4 Sapiens debug frames](outputs/breathing_trial/monocular_sapiens_T4/sapiens_debug_frames.jpg)

![T6 Sapiens trace](outputs/breathing_trial/monocular_sapiens_T6/sapiens_vs_vicon.png)

![T6 Sapiens debug frames](outputs/breathing_trial/monocular_sapiens_T6/sapiens_debug_frames.jpg)

Results:

| Camera | Best Sapiens signal | Corr vs VICON | Lag |
|---|---|---:|---:|
| `T4` | `sapiens_torso_core_klt_dy_px` | `0.82` | `-1.45 s` |
| `T4` | `sapiens_torso_core_klt_dx_px` | `0.73` | `-1.40 s` |
| `T6` | `sapiens_torso_core_area_px` | `0.81` | `-1.75 s` |
| `T6` | `sapiens_torso_core_klt_dx_px` | `0.80` | `-1.70 s` |
| `T6` | `sapiens_torso_core_klt_dy_px` | `0.72` | `-1.70 s` |

Interpretation:

This is the first monocular result in this notebook that is both visually plausible and anatomically constrained. Sapiens isolates the torso/shirt region cleanly in the debug frames, and the strongest traces come from `sapiens_torso_core`, not from the whole person mask. That is exactly what we would expect if the method is measuring breathing-related torso motion rather than gross patient/table motion.

The view-specific direction also makes physical sense:

- In `T4`, vertical image motion in the torso mask is strongest.
- In `T6`, horizontal torso motion and torso-mask area are strongest, consistent with a side/oblique view where AP expansion changes both projected position and visible torso area.

The remaining blocker is temporal alignment. The Sapiens traces correlate strongly with VICON, but the best lags are still around `1.4-1.8 s`. This means the current assumed mapping between video frame 0 and VICON frame 572 is probably wrong, or there is a systematic offset between exported video and VICON start times. We should not report motion amplitude or phase accuracy until this is fixed.

---

## Experiment 006: Synchronize Video to VICON Using Visible Torso Markers

**Purpose:** Use the actual marker grid visible in the video to estimate the temporal offset between the DB videos and the VICON trace. This is stronger than aligning Sapiens to VICON directly, because the synchronization signal comes from the physical markers that are measured by VICON.

Script:

[sync_video_vicon_from_torso_markers.py](/mnt/d/_PROJECTS/DA/scripts/sync_video_vicon_from_torso_markers.py:1)

Important limitation:

This experiment detects and tracks the visible torso-marker subset in image space. It does **not yet** assign every visible image marker to a named VICON label such as `R11` or `L42`. That requires calibrated camera projection or a manual/optimization-based 2D-to-3D marker assignment. For synchronization, marker identity is not strictly required; the marker-grid motion trace is enough.

Method:

1. Use the existing Sapiens segmentation output.
2. Restrict marker detection to Sapiens torso-core labels:
   - `22 = Torso`
   - `23 = Upper_Clothing`
3. Detect small bright/dark high-contrast circular blobs inside the torso mask.
4. Track those marker centers with KLT through the sampled video frames.
5. Build marker-only image traces:
   - median marker `x` displacement
   - median marker `y` displacement
   - marker-grid displacement norm
   - marker motion PC1
6. Cross-correlate those marker-only traces against the VICON 16-marker torso-grid PCA trace.
7. Recompute the Sapiens-vs-VICON comparison using the marker-derived lag, not a free Sapiens/VICON lag.

Outputs:

- [T4 marker sync summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/marker_sync_T4/marker_sync_summary.json:1)
- [T6 marker sync summary](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/marker_sync_T6/marker_sync_summary.json:1)
- [T4 marker-synced VICON window](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/marker_sync_T4/vicon_window_marker_synced.csv:1)
- [T6 marker-synced VICON window](/mnt/d/_PROJECTS/DA/outputs/breathing_trial/marker_sync_T6/vicon_window_marker_synced.csv:1)

Debug figures:

![T4 detected torso markers](outputs/breathing_trial/marker_sync_T4/torso_marker_debug_frames.jpg)

![T4 marker sync comparison](outputs/breathing_trial/marker_sync_T4/marker_sync_and_sapiens_comparison.png)

![T4 marker-synced Sapiens traces](outputs/breathing_trial/marker_sync_T4/sapiens_marker_synced_traces.png)

![T6 detected torso markers](outputs/breathing_trial/marker_sync_T6/torso_marker_debug_frames.jpg)

![T6 marker sync comparison](outputs/breathing_trial/marker_sync_T6/marker_sync_and_sapiens_comparison.png)

![T6 marker-synced Sapiens traces](outputs/breathing_trial/marker_sync_T6/sapiens_marker_synced_traces.png)

Marker synchronization results:

| Camera | Visible torso markers tracked | Best marker signal | Corr vs VICON | Lag |
|---|---:|---|---:|---:|
| `T4` | `8` | `marker_median_dy_px` | `0.83` | `-1.475 s` |
| `T6` | `12` | `marker_median_dx_px` | `0.80` | `-1.700 s` |

Interpretation of the lag:

The lag convention is:

```text
video signal at time t is compared with VICON at time t + lag
```

Therefore the corrected VICON time axis is:

```text
video_time_s_marker_synced = video_time_s - lag
```

Using the current assumption of `100 Hz` VICON, the estimated start-frame correction is approximately:

| Camera | Lag | Approximate VICON start-frame delta |
|---|---:|---:|
| `T4` | `-1.475 s` | `-147.5 frames` |
| `T6` | `-1.700 s` | `-170.0 frames` |

These are close but not identical. That may reflect frame-rate differences, different video export start times, or residual marker-detection error. `T6` has a different video frame rate (`23.976 fps`) than most DB videos, so camera-specific sync should be expected until the acquisition/export timing is fully verified.

Sapiens comparison after marker synchronization:

| Camera | Sapiens signal | Zero-lag corr | Marker-synced corr | Free-lag upper bound |
|---|---|---:|---:|---:|
| `T4` | `sapiens_torso_core_klt_dy_px` | `0.39` | `0.82` | `0.82` |
| `T4` | `sapiens_torso_core_klt_dx_px` | `0.34` | `0.73` | `0.73` |
| `T6` | `sapiens_torso_core_area_px` | `0.26` | `0.81` | `0.81` |
| `T6` | `sapiens_torso_core_klt_dx_px` | `0.23` | `0.80` | `0.80` |
| `T6` | `sapiens_torso_core_klt_dy_px` | `0.20` | `0.72` | `0.72` |

This is a strong validation of the timing correction. Marker-synchronized Sapiens correlations almost exactly match the free-lag upper bounds, meaning the lag needed by Sapiens is independently recovered from the visible physical markers.

Practical conclusion:

The poor zero-lag comparisons were not mainly a Sapiens failure. They were mostly a synchronization problem. After marker-based synchronization, Sapiens torso motion agrees well with VICON respiratory motion in 2D image space.

Next implication for 3D validation:

The next step should explicitly assign the detected image markers to named VICON torso markers (`R11`, `R12`, ..., `L42`) using calibrated camera projection. Once that is working, we can validate 3D motion in three increasingly strict ways:

1. Project VICON 3D torso markers into each calibrated camera and measure 2D reprojection agreement with detected image markers.
2. Triangulate detected 2D markers from synchronized multiview videos and compare reconstructed 3D marker motion against VICON.
3. Compare Sapiens/DA3 monocular or multiview surface motion against the same VICON 3D torso-marker motion after both systems are in a common coordinate frame.

---

## Sapiens Status

The Sapiens2 repo and checkpoints exist:

```text
/mnt/d/_PROJECTS/Sapiens2
/home/dave/sapiens2_host/seg/sapiens2_0.4b_seg.safetensors
/home/dave/sapiens2_host/pointmap/sapiens2_0.4b_pointmap.safetensors
```

Sapiens segmentation is now running successfully when launched from the Sapiens repo with the repo on the Python path. I ran the actual 0.4B segmentation checkpoint on `T4` and `T6`.

Pointmaps have not yet been run for this breathing dataset. The immediate monocular result uses segmentation only.

---

## Calibration Status

No ready-to-use calibration JSON/TOML/XML was found in the dataset. The files present are calibration videos:

```text
/mnt/d/Breathing/Trial/ICal/imgs
/mnt/d/Breathing/Trial/MMC17/DBECal/*.mov
/mnt/d/Breathing/Trial/MMC17/DBCal/*.mov
/mnt/d/Breathing/Trial/MMC17/ECal/*.mov
```

`DBECal` clearly contains a checkerboard/calibration board visible across cameras. The calibration path should be:

1. Extract checkerboard frames from `DBECal`.
2. Estimate per-camera intrinsics and distortion.
3. Estimate extrinsics between cameras using shared board poses.
4. Validate calibration by reprojection error and cross-camera triangulation error.
5. Only then compare known-calibration DA3 against DA3 model-derived calibration.

This calibration step is likely the hardest part and should be done before any multiview point-cloud claims.

---

## Current Conclusions

1. The VICON reference trace is available and appears usable.
2. Fixed monocular ROIs are rejected as a serious segmentation method.
3. Sparse KLT tracking can recover a visible breathing-like trace, but region definition controls the result.
4. YOLO person masks are a better minimum baseline than boxes, but they are not anatomical torso masks.
5. Sapiens torso segmentation is the current best monocular method: `T4` reaches `0.82` correlation and `T6` reaches `0.80-0.81` correlation against the VICON breathing trace.
6. The large timing offset is now explained by visible torso-marker synchronization. Marker-derived lags recover the Sapiens free-lag optima.
7. Camera calibration is not yet available as files; it must be reconstructed from calibration videos and verified before 3D marker assignment/triangulation.

## Next Steps

1. Extract checkerboard detections from `DBECal`.
2. Build and validate camera intrinsics/extrinsics.
3. Project VICON 3D torso markers into `T4/T5/T6` and assign detected image markers to named VICON labels.
4. Triangulate synchronized multiview marker detections and compare 3D marker motion against VICON.
5. Repeat the Sapiens trace at higher sample rate/resolution after calibration/sync is fixed.
6. Run DA3 on selected nearby view sets with known calibration and with model-derived calibration, then compare breathing motion traces.
