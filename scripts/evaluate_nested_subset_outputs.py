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
    parser = argparse.ArgumentParser(description="Evaluate nested DA3 view subset experiment.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    subset_meta = json.loads((args.subset_dir / "metadata.json").read_text())
    frames_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}

    rows = []
    for run in subset_meta["runs"]:
        run_dir = Path(run["run_dir"])
        frame_metrics = []
        for pred_frame in run["frames"]:
            frame = frames_by_stem[pred_frame["stem"]]
            gt = load_depth_m(args.sequence_dir / frame["depth_m_path"])
            pred = load_depth_m(run_dir / pred_frame["pred_depth_m_path"])
            pred = resize_depth_to_shape(pred, gt.shape)
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            metrics, _ = compare_depths(gt, pred, mask, affine_calibrate=False)
            frame_metrics.append(metrics.__dict__)
        rows.append(
            {
                "name": run["name"],
                "view_count": run["view_count"],
                "strategy": run["strategy"],
                "angles_deg": run["angles_deg"],
                "angle_span_deg": run["angle_span_deg"],
                "mean_angle_gap_deg": run["mean_angle_gap_deg"],
                "min_angle_gap_deg": run["min_angle_gap_deg"],
                "max_angle_gap_deg": run["max_angle_gap_deg"],
                "use_known_poses": run["use_known_poses"],
                "mean_mae_mm": float(np.mean([m["mae_mm"] for m in frame_metrics])),
                "mean_rmse_mm": float(np.mean([m["rmse_mm"] for m in frame_metrics])),
                "mean_bias_mm": float(np.mean([m["bias_mm"] for m in frame_metrics])),
                "max_p95_abs_mm": float(np.max([m["p95_abs_mm"] for m in frame_metrics])),
            }
        )

    summary = {
        "sequence_dir": str(args.sequence_dir),
        "subset_dir": str(args.subset_dir),
        "by_view_count": _by_view_count(rows),
        "by_strategy": _by_strategy(rows),
        "best_by_view_count": _best_by_view_count(rows),
        "rows": rows,
    }
    (args.out / "nested_subset_metrics.json").write_text(json.dumps(summary, indent=2))
    _plot_view_count(summary, args.out / "subset_error_by_view_count.png")
    _plot_view_count(summary, args.out / "subset_error_by_view_count_log.png", log_y=True)
    _plot_strategy(rows, args.out / "subset_error_by_strategy.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def _by_view_count(rows: list[dict]) -> dict:
    out = {}
    for k in sorted({row["view_count"] for row in rows}):
        vals = [row for row in rows if row["view_count"] == k]
        out[str(k)] = {
            "subset_count": len(vals),
            "mean_mae_mm": float(np.mean([v["mean_mae_mm"] for v in vals])),
            "median_mae_mm": float(np.median([v["mean_mae_mm"] for v in vals])),
            "best_mae_mm": float(np.min([v["mean_mae_mm"] for v in vals])),
            "worst_mae_mm": float(np.max([v["mean_mae_mm"] for v in vals])),
        }
    return out


def _by_strategy(rows: list[dict]) -> dict:
    out = {}
    for strategy in sorted({row["strategy"] for row in rows}):
        vals = [row for row in rows if row["strategy"] == strategy]
        out[strategy] = {
            "subset_count": len(vals),
            "mean_mae_mm": float(np.mean([v["mean_mae_mm"] for v in vals])),
            "median_mae_mm": float(np.median([v["mean_mae_mm"] for v in vals])),
        }
    return out


def _best_by_view_count(rows: list[dict]) -> dict:
    out = {}
    for k in sorted({row["view_count"] for row in rows}):
        best = min([row for row in rows if row["view_count"] == k], key=lambda r: r["mean_mae_mm"])
        out[str(k)] = best
    return out


def _plot_view_count(summary: dict, path: Path, log_y: bool = False) -> None:
    counts = [int(k) for k in summary["by_view_count"].keys()]
    mean = [summary["by_view_count"][str(k)]["mean_mae_mm"] for k in counts]
    best = [summary["by_view_count"][str(k)]["best_mae_mm"] for k in counts]
    worst = [summary["by_view_count"][str(k)]["worst_mae_mm"] for k in counts]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(counts, mean, marker="o", label="Mean subset MAE")
    ax.plot(counts, best, marker="s", label="Best subset MAE")
    ax.plot(counts, worst, marker="^", label="Worst subset MAE")
    ax.set_xlabel("Number of input views")
    ax.set_ylabel("Mean masked depth MAE (mm)")
    ax.set_title("Nested DA3 subset error vs view count")
    if log_y:
        ax.set_yscale("log")
        ax.set_title("Nested DA3 subset error vs view count (log scale)")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_strategy(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for strategy in sorted({row["strategy"] for row in rows}):
        vals = sorted([row for row in rows if row["strategy"] == strategy], key=lambda r: r["view_count"])
        ax.plot(
            [v["view_count"] for v in vals],
            [v["mean_mae_mm"] for v in vals],
            marker="o",
            label=strategy,
        )
    ax.set_xlabel("Number of input views")
    ax.set_ylabel("Mean masked depth MAE (mm)")
    ax.set_title("Nested DA3 subset error by strategy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
