#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from da3_metric_sim.metrics import compare_depths, load_depth_m, resize_depth_to_shape, save_error_debug


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare predicted metric depth against simulated ground truth.")
    parser.add_argument("--gt-depth", type=Path, required=True, help="Ground-truth depth PNG in millimeters or .npy in meters.")
    parser.add_argument("--pred-depth", type=Path, required=True, help="Prediction PNG in millimeters or .npy in meters.")
    parser.add_argument("--mask", type=Path, required=True, help="Object mask PNG.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON metrics path.")
    parser.add_argument("--affine-calibrate", action="store_true", help="Fit pred*scale+offset to GT before reporting.")
    parser.add_argument("--resize-pred-to-gt", action="store_true", help="Resize prediction to GT image shape before comparing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gt = load_depth_m(args.gt_depth)
    pred = load_depth_m(args.pred_depth)
    mask = np.asarray(Image.open(args.mask).convert("L")) > 0
    if args.resize_pred_to_gt:
        pred = resize_depth_to_shape(pred, gt.shape)
    metrics, error_mm = compare_depths(gt, pred, mask, affine_calibrate=args.affine_calibrate)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics.__dict__, indent=2))
    save_error_debug(
        args.out.with_suffix(".error.png"),
        error_mm,
        mask,
        "Depth error after calibration" if args.affine_calibrate else "Depth error",
    )
    print(json.dumps(metrics.__dict__, indent=2))


if __name__ == "__main__":
    main()
