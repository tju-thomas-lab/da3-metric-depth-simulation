#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from da3_metric_sim.metrics import (
    compare_depths,
    load_depth_m,
    resize_depth_to_shape,
    save_error_debug,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate predicted depth for every frame in a simulated sequence.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resize-pred-to-gt", action="store_true")
    parser.add_argument("--affine-calibrate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    rows = []
    for frame in metadata["frames"]:
        stem = frame["stem"]
        gt = load_depth_m(args.sequence_dir / frame["depth_m_path"])
        pred = load_depth_m(args.pred_dir / f"{stem}.npy")
        if args.resize_pred_to_gt:
            pred = resize_depth_to_shape(pred, gt.shape)
        mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
        metrics, error_mm = compare_depths(gt, pred, mask, affine_calibrate=args.affine_calibrate)
        save_error_debug(
            args.out / f"{stem}_error.png",
            error_mm,
            mask,
            f"{stem} error",
        )
        row = {
            "stem": stem,
            "angle_deg": frame["angle_deg"],
            "motion_mm": frame["motion_mm"],
            **metrics.__dict__,
        }
        rows.append(row)

    aggregate = {
        "frame_count": len(rows),
        "resize_pred_to_gt": args.resize_pred_to_gt,
        "affine_calibrate": args.affine_calibrate,
        "mean_mae_mm": float(np.mean([r["mae_mm"] for r in rows])),
        "mean_rmse_mm": float(np.mean([r["rmse_mm"] for r in rows])),
        "mean_bias_mm": float(np.mean([r["bias_mm"] for r in rows])),
        "max_p95_abs_mm": float(np.max([r["p95_abs_mm"] for r in rows])),
        "frames": rows,
    }
    (args.out / "metrics.json").write_text(json.dumps(aggregate, indent=2))
    print(json.dumps({k: v for k, v in aggregate.items() if k != "frames"}, indent=2))


if __name__ == "__main__":
    main()
