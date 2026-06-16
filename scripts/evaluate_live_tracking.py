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
    parser = argparse.ArgumentParser(description="Evaluate live sliding-window DA3 tracking on target frames.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--live-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stat", choices=["median", "p5", "p10", "p90", "p95"], default="p5")
    parser.add_argument(
        "--mode",
        choices=["target", "window-linear"],
        default="target",
        help="target: use only target frame depth; window-linear: estimate each frame in the window and fit a local line to the target time.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    live_meta = json.loads((args.live_dir / "metadata.json").read_text())
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    intrinsics = intrinsics_from_metadata(seq_meta)
    percentile = _stat_to_percentile(args.stat)
    rows_by_window: dict[int, list[dict]] = {}
    for run in live_meta["runs"]:
        target_pred = next(frame for frame in run["frames"] if frame["is_target"])
        if args.mode == "target":
            z_stat = _frame_stat(args.sequence_dir, frame_by_stem, run, target_pred, intrinsics, percentile)
        else:
            times = []
            z_vals = []
            for pred_frame in run["frames"]:
                source_frame = frame_by_stem[pred_frame["stem"]]
                times.append(float(source_frame["index"]))
                z_vals.append(_frame_stat(args.sequence_dir, frame_by_stem, run, pred_frame, intrinsics, percentile))
            coeff = np.polyfit(np.asarray(times, dtype=np.float64), np.asarray(z_vals, dtype=np.float64), 1)
            z_stat = float(coeff[0] * float(run["target_index"]) + coeff[1])
        rows_by_window.setdefault(run["window_size"], []).append(
            {
                "target_index": run["target_index"],
                "target_angle_deg": float(run["target_angle_deg"]),
                "true_motion_mm": float(run["target_motion_mm"]),
                "estimated_axis_m": z_stat,
                "window_size": run["window_size"],
            }
        )

    summaries = []
    for window_size, rows in sorted(rows_by_window.items()):
        scored = _score_rows(sorted(rows, key=lambda r: r["target_index"]))
        summaries.append({"window_size": window_size, **scored})

    summary = {
        "sequence_dir": str(args.sequence_dir),
        "live_dir": str(args.live_dir),
        "stat": args.stat,
        "mode": args.mode,
        "metric_note": "Causal windows end at the target frame. target mode uses only target depth; window-linear estimates each frame in the DA3 window and fits a local line to target time.",
        "rows": summaries,
    }
    (args.out / "live_tracking_eval.json").write_text(json.dumps(summary, indent=2))
    _plot_tracking(summaries, args.out / "live_tracking_curves.png")
    _plot_errors(summaries, args.out / "live_tracking_error_by_window.png")
    print(json.dumps({**summary, "rows": [{k: v for k, v in row.items() if k != "points"} for row in summaries]}, indent=2))


def _stat_to_percentile(stat: str) -> float:
    if stat == "median":
        return 50.0
    return float(stat[1:])


def _frame_stat(sequence_dir: Path, frame_by_stem: dict, run: dict, pred_frame: dict, intrinsics, percentile: float) -> float:
    frame = frame_by_stem[pred_frame["stem"]]
    mask = np.asarray(Image.open(sequence_dir / frame["mask_path"]).convert("L")) > 0
    depth = load_depth_m(Path(run["run_dir"]) / pred_frame["pred_depth_m_path"])
    depth = resize_depth_to_shape(depth, mask.shape)
    world_z = _masked_depth_to_world_axis(depth, mask, intrinsics, pose_from_metadata_frame(frame), axis_idx=2)
    return float(np.percentile(world_z, percentile))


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


def _score_rows(rows: list[dict]) -> dict:
    baseline = rows[0]["estimated_axis_m"]
    true0 = rows[0]["true_motion_mm"]
    true = np.asarray([row["true_motion_mm"] - true0 for row in rows], dtype=np.float64)
    measured = np.asarray([(row["estimated_axis_m"] - baseline) * 1000.0 for row in rows], dtype=np.float64)
    for row, y, t in zip(rows, measured, true):
        row["relative_true_motion_mm"] = float(t)
        row["raw_measured_motion_mm"] = float(y)
        row["raw_error_mm"] = float(y - t)
    slope, intercept = np.polyfit(true, measured, 1)
    calibrated = (measured - intercept) / slope
    residual = calibrated - true
    loo = _loocv_residual(true, measured)
    nonzero = np.abs(true) > 1e-9
    ss_res = float(np.sum((measured - (slope * true + intercept)) ** 2))
    ss_tot = float(np.sum((measured - np.mean(measured)) ** 2))
    return {
        "point_count": len(rows),
        "raw_mae_mm": float(np.mean(np.abs(measured - true))),
        "raw_nonzero_mae_mm": float(np.mean(np.abs((measured - true)[nonzero]))),
        "slope": float(slope),
        "intercept_mm": float(intercept),
        "r2": float(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0),
        "calibrated_mae_mm": float(np.mean(np.abs(residual))),
        "loocv_calibrated_mae_mm": float(np.mean(np.abs(loo))),
        "points": rows,
    }


def _loocv_residual(true_arr: np.ndarray, meas_arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(true_arr)
    for idx in range(len(true_arr)):
        keep = np.ones(len(true_arr), dtype=bool)
        keep[idx] = False
        slope, intercept = np.polyfit(true_arr[keep], meas_arr[keep], 1)
        out[idx] = (meas_arr[idx] - intercept) / slope - true_arr[idx]
    return out


def _plot_tracking(summaries: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=150)
    for row in summaries:
        pts = row["points"]
        ax.plot([p["target_index"] for p in pts], [p["relative_true_motion_mm"] for p in pts], color="black", lw=1.1, alpha=0.4)
        ax.plot(
            [p["target_index"] for p in pts],
            [p["raw_measured_motion_mm"] for p in pts],
            marker="o",
            label=f"{row['window_size']} frame window",
        )
    ax.set_xlabel("Target frame index")
    ax.set_ylabel("Relative motion (mm)")
    ax.set_title("Causal sliding-window DA3 tracking")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_errors(summaries: list[dict], path: Path) -> None:
    labels = [str(row["window_size"]) for row in summaries]
    x = np.arange(len(labels))
    raw = [row["raw_nonzero_mae_mm"] for row in summaries]
    loo = [row["loocv_calibrated_mae_mm"] for row in summaries]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    ax.bar(x - 0.18, raw, 0.36, label="Raw MAE")
    ax.bar(x + 0.18, loo, 0.36, label="LOO calibrated MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Causal window size")
    ax.set_ylabel("Tracking error (mm)")
    ax.set_title("Live tracking error vs temporal window")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
