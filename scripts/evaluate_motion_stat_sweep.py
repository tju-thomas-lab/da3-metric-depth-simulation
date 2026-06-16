#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.geometry import intrinsics_from_metadata, pose_from_metadata_frame
from da3_metric_sim.metrics import load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep simple per-mask axis statistics for DA3 motion measurement.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--motion-subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--subset", default="08_gantry_020_125")
    parser.add_argument("--percentiles", type=float, nargs="+", default=[5, 10, 25, 50, 75, 90, 95])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    run_meta = json.loads((args.motion_subset_dir / "metadata.json").read_text())
    intrinsics = intrinsics_from_metadata(seq_meta)
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    axis_idx = {"x": 0, "y": 1, "z": 2}[args.axis]
    stats = [("median", 50.0)] + [(f"p{p:g}", float(p)) for p in args.percentiles if abs(p - 50.0) > 1e-9]

    points_by_stat: dict[str, list[dict]] = {name: [] for name, _ in stats}
    for run in run_meta["runs"]:
        if run["name"] != args.subset:
            continue
        per_view_by_stat: dict[str, list[float]] = {name: [] for name, _ in stats}
        for pred_frame in run["frames"]:
            frame = frame_by_stem[pred_frame["stem"]]
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            depth = load_depth_m(Path(run["run_dir"]) / pred_frame["pred_depth_m_path"])
            depth = resize_depth_to_shape(depth, mask.shape)
            world_axis = _masked_depth_to_world_axis(depth, mask, intrinsics, pose_from_metadata_frame(frame), axis_idx)
            for name, percentile in stats:
                per_view_by_stat[name].append(float(np.percentile(world_axis, percentile)))
        for name, vals in per_view_by_stat.items():
            points_by_stat[name].append(
                {
                    "motion_mm": float(run["motion_mm"]),
                    "estimated_axis_m": float(np.median(vals)),
                    "per_view_axis_m": vals,
                }
            )

    rows = []
    for name, points in points_by_stat.items():
        if not points:
            continue
        rows.append(_score_points(name, sorted(points, key=lambda p: p["motion_mm"])))
    rows = sorted(rows, key=lambda row: row["loocv_calibrated_nonzero_mae_mm"])

    summary = {
        "axis": args.axis,
        "subset": args.subset,
        "sequence_dir": str(args.sequence_dir),
        "motion_subset_dir": str(args.motion_subset_dir),
        "metric_note": "Each statistic is computed inside the cube mask per view, then the median across views is used as the motion-state estimate.",
        "rows": rows,
    }
    (args.out / "motion_stat_sweep.json").write_text(json.dumps(summary, indent=2))
    _plot_curves(rows, args.out / "motion_stat_sweep_curves.png")
    _plot_summary(rows, args.out / "motion_stat_sweep_summary.png")
    print(json.dumps({"best": rows[0], "row_count": len(rows)}, indent=2))


def _masked_depth_to_world_axis(depth_m, mask, intrinsics, pose, axis_idx: int) -> np.ndarray:
    ys, xs = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0))
    z = depth_m[ys, xs].astype(np.float64)
    camera = np.stack(
        [
            (xs.astype(np.float64) - intrinsics.cx) / intrinsics.fx * z,
            (ys.astype(np.float64) - intrinsics.cy) / intrinsics.fy * z,
            z,
            np.ones_like(z),
        ],
        axis=1,
    )
    world = camera @ pose.camera_to_world.T
    return world[:, axis_idx]


def _score_points(name: str, points: list[dict]) -> dict:
    baseline = next(p["estimated_axis_m"] for p in points if abs(p["motion_mm"]) < 1e-9)
    true = []
    measured = []
    nonzero_errors = []
    for point in points:
        y = (point["estimated_axis_m"] - baseline) * 1000.0
        err = y - point["motion_mm"]
        point["measured_motion_mm"] = float(y)
        point["motion_error_mm"] = float(err)
        true.append(point["motion_mm"])
        measured.append(y)
        if abs(point["motion_mm"]) > 1e-9:
            nonzero_errors.append(err)
    true_arr = np.asarray(true, dtype=np.float64)
    meas_arr = np.asarray(measured, dtype=np.float64)
    slope, intercept = np.polyfit(true_arr, meas_arr, 1)
    fitted = (meas_arr - intercept) / slope if abs(slope) > 1e-9 else np.full_like(meas_arr, np.nan)
    residual = fitted - true_arr
    nonzero = np.abs(true_arr) > 1e-9
    loo_residual = _loocv_residual(true_arr, meas_arr)
    ss_res = float(np.sum((meas_arr - (slope * true_arr + intercept)) ** 2))
    ss_tot = float(np.sum((meas_arr - np.mean(meas_arr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "stat": name,
        "raw_nonzero_mae_mm": float(np.mean(np.abs(np.asarray(nonzero_errors, dtype=np.float64)))),
        "slope": float(slope),
        "intercept_mm": float(intercept),
        "r2": float(r2),
        "calibrated_nonzero_mae_mm": float(np.mean(np.abs(residual[nonzero]))),
        "loocv_calibrated_nonzero_mae_mm": float(np.mean(np.abs(loo_residual[nonzero]))),
        "points": points,
    }


def _loocv_residual(true_arr: np.ndarray, meas_arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(true_arr)
    for idx in range(len(true_arr)):
        keep = np.ones(len(true_arr), dtype=bool)
        keep[idx] = False
        slope, intercept = np.polyfit(true_arr[keep], meas_arr[keep], 1)
        pred_true = (meas_arr[idx] - intercept) / slope if abs(slope) > 1e-9 else np.nan
        out[idx] = pred_true - true_arr[idx]
    return out


def _plot_curves(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
    ax.plot([-10, 10], [-10, 10], color="black", linewidth=1.1, label="Ideal")
    for row in rows:
        pts = row["points"]
        ax.plot(
            [p["motion_mm"] for p in pts],
            [p["measured_motion_mm"] for p in pts],
            marker="o",
            linewidth=1.2,
            label=f"{row['stat']} raw {row['raw_nonzero_mae_mm']:.1f} mm",
        )
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Measured world-z motion (mm)")
    ax.set_title("Motion curves for simple cube-mask statistics")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_summary(rows: list[dict], path: Path) -> None:
    labels = [row["stat"] for row in rows]
    x = np.arange(len(rows))
    raw = [row["raw_nonzero_mae_mm"] for row in rows]
    loo = [row["loocv_calibrated_nonzero_mae_mm"] for row in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.bar(x - 0.18, raw, 0.36, label="Raw MAE")
    ax.bar(x + 0.18, loo, 0.36, label="LOO calibrated MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Nonzero motion MAE (mm)")
    ax.set_title("Estimator statistic sweep")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
