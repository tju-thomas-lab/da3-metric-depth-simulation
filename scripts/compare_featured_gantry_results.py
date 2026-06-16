#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare sparse and static-feature gantry predicted-pose experiments.")
    parser.add_argument("--sparse-extrinsics", type=Path, required=True)
    parser.add_argument("--featured-extrinsics", type=Path, required=True)
    parser.add_argument("--sparse-calibration", type=Path, required=True)
    parser.add_argument("--featured-calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sparse_ext = _load_subset(args.sparse_extrinsics)
    featured_ext = _load_subset(args.featured_extrinsics)
    sparse_cal = _load_cal(args.sparse_calibration)
    featured_cal = _load_cal(args.featured_calibration)
    rows = [
        _row("Sparse cube scene", sparse_ext, sparse_cal),
        _row("Featured room scene", featured_ext, featured_cal),
    ]
    (args.out / "featured_gantry_comparison.json").write_text(json.dumps({"rows": rows}, indent=2))
    _plot(rows, args.out / "featured_gantry_predicted_pose_comparison.png")
    print(json.dumps({"rows": rows}, indent=2))


def _load_subset(path: Path) -> dict:
    data = json.loads(path.read_text())
    return data["by_subset"]["08_gantry_020_125"]


def _load_cal(path: Path) -> dict:
    data = json.loads(path.read_text())
    return data["rows"][0]


def _row(label: str, ext: dict, cal: dict) -> dict:
    return {
        "label": label,
        "scale_cv_pct": ext["scale_cv_pct"],
        "center_rmse_mean_mm": ext["center_rmse_mean_mm"],
        "orbit_angle_rmse_mean_deg": ext["orbit_angle_rmse_mean_deg"],
        "baseline_mean_abs_relative_error_pct": ext["baseline_mean_abs_relative_error_pct"],
        "raw_motion_mae_mm": cal["raw_nonzero_mae_mm"],
        "calibrated_motion_mae_mm": cal["calibrated_nonzero_mae_mm"],
        "loocv_calibrated_motion_mae_mm": cal["loocv_calibrated_nonzero_mae_mm"],
        "motion_response_slope": cal["slope"],
        "motion_response_r2": cal["r2"],
    }


def _plot(rows: list[dict], path: Path) -> None:
    metrics = [
        ("center_rmse_mean_mm", "Aligned center RMSE (mm)"),
        ("baseline_mean_abs_relative_error_pct", "Baseline error (%)"),
        ("scale_cv_pct", "Scale CV (%)"),
        ("loocv_calibrated_motion_mae_mm", "LOO calibrated motion MAE (mm)"),
    ]
    labels = [row["label"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.3), dpi=150)
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [row[key] for row in rows]
        ax.bar(np.arange(len(rows)), vals, color=["#6b6f76", "#26737d"])
        ax.set_title(title, fontsize=10)
        ax.set_xticks(np.arange(len(rows)))
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        for i, val in enumerate(vals):
            ax.text(i, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Do static room features improve DA3 model-derived extrinsics?", y=0.995)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
