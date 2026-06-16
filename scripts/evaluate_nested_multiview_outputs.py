#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.metrics import compare_depths, load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DA3 nested multi-view depth outputs.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--nested-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--affine-calibrate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    nested_meta = json.loads((args.nested_dir / "metadata.json").read_text())
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}

    rows = []
    for run in nested_meta["runs"]:
        run_dir = Path(run["run_dir"])
        for pred_frame in run["frames"]:
            stem = pred_frame["stem"]
            frame = frame_by_stem[stem]
            gt = load_depth_m(args.sequence_dir / frame["depth_m_path"])
            pred = load_depth_m(run_dir / pred_frame["pred_depth_m_path"])
            pred = resize_depth_to_shape(pred, gt.shape)
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            metrics, _ = compare_depths(gt, pred, mask, affine_calibrate=args.affine_calibrate)
            rows.append(
                {
                    "run_name": run["run_name"],
                    "view_count": run["view_count"],
                    "motion_mm": run["motion_mm"],
                    "angle_deg": pred_frame["angle_deg"],
                    "stem": stem,
                    **metrics.__dict__,
                }
            )

    summary = {
        "nested_dir": str(args.nested_dir),
        "sequence_dir": str(args.sequence_dir),
        "affine_calibrate": args.affine_calibrate,
        "by_view_count": _summarize_by_view_count(rows),
        "rows": rows,
    }
    (args.out / "nested_depth_metrics.json").write_text(json.dumps(summary, indent=2))
    _plot(summary, args.out / "nested_depth_error_by_view_count.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def _summarize_by_view_count(rows: list[dict]) -> dict:
    summary = {}
    for view_count in sorted({row["view_count"] for row in rows}):
        selected = [row for row in rows if row["view_count"] == view_count]
        summary[str(view_count)] = {
            "frame_count": len(selected),
            "mean_mae_mm": float(np.mean([row["mae_mm"] for row in selected])),
            "median_mae_mm": float(np.median([row["mae_mm"] for row in selected])),
            "mean_rmse_mm": float(np.mean([row["rmse_mm"] for row in selected])),
            "mean_bias_mm": float(np.mean([row["bias_mm"] for row in selected])),
            "max_p95_abs_mm": float(np.max([row["p95_abs_mm"] for row in selected])),
        }
    return summary


def _plot(summary: dict, path: Path) -> None:
    counts = [int(k) for k in summary["by_view_count"].keys()]
    mae = [summary["by_view_count"][str(k)]["mean_mae_mm"] for k in counts]
    rmse = [summary["by_view_count"][str(k)]["mean_rmse_mm"] for k in counts]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(counts, mae, marker="o", label="Mean MAE")
    ax.plot(counts, rmse, marker="s", label="Mean RMSE")
    ax.set_xlabel("Input views to nested DA3")
    ax.set_ylabel("Masked depth error (mm)")
    ax.set_title("Nested DA3 depth error by view count")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
