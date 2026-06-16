---
title: DA3 Metric Depth Simulation Harness
---

# DA3 Metric Depth Simulation Harness

Controlled rendering harness for testing whether monocular depth models can recover calibrated metric depth and small motion in radiotherapy-style camera geometries.

[View the repository on GitHub](https://github.com/tju-thomas-lab/da3-metric-depth-simulation)

## What It Does

- Renders simple calibrated phantom scenes with exact camera intrinsics and extrinsics.
- Writes RGB inputs, metric ground-truth depth, masks, normals, and debug panels.
- Compares predicted depth response against known millimeter-scale object motion.
- Provides a path from cube phantom tests toward breathing and patient-mesh scenarios.

## Current Outputs

- Synthetic cube motion sequences with exact per-pixel depth.
- Motion response plots for evaluating depth scale and sign.
- Lab notes and reports describing current experiments and planned extensions.

## Methods

The first target is intentionally simple: validate camera geometry and metric depth behavior before adding harder scene geometry, respiratory motion, and SMPL-style patient meshes.

## Limitations

- Research prototype only; not a clinical system or medical device.
- Raw videos, model weights, generated outputs, and local experiment folders are excluded from Git.
- Synthetic tests validate measurement behavior under controlled assumptions, not clinical accuracy.

## Next Steps

- Add shareable example panels and plots to `docs/assets/`.
- Add reproducible command examples for a lightweight public smoke test.
- Extend the harness from cube motion to breathing mesh motion.

