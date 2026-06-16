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
    parser = argparse.ArgumentParser(description="Evaluate measured motion curves for nested DA3 view subsets.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--motion-subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axis", choices=["x", "y", "z"], default="z")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    run_meta = json.loads((args.motion_subset_dir / "metadata.json").read_text())
    intrinsics = intrinsics_from_metadata(seq_meta)
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    axis_idx = {"x": 0, "y": 1, "z": 2}[args.axis]

    curves = {}
    for run in run_meta["runs"]:
        name = run["name"]
        curve = curves.setdefault(
            name,
            {
                "name": name,
                "view_count": run["view_count"],
                "angles_deg": run["angles_deg"],
                "use_known_poses": run["use_known_poses"],
                "points": [],
            },
        )
        per_view_axis = []
        for pred_frame in run["frames"]:
            frame = frame_by_stem[pred_frame["stem"]]
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            depth = load_depth_m(Path(run["run_dir"]) / pred_frame["pred_depth_m_path"])
            depth = resize_depth_to_shape(depth, mask.shape)
            pose = pose_from_metadata_frame(frame)
            world_points = _masked_depth_to_world(depth, mask, intrinsics, pose)
            per_view_axis.append(float(np.median(world_points[:, axis_idx])))
        curve["points"].append(
            {
                "motion_mm": float(run["motion_mm"]),
                "estimated_axis_m": float(np.median(per_view_axis)),
                "per_view_axis_m": per_view_axis,
            }
        )

    curve_rows = []
    point_rows = []
    for curve in curves.values():
        points = sorted(curve["points"], key=lambda p: p["motion_mm"])
        baseline = next(p["estimated_axis_m"] for p in points if abs(p["motion_mm"]) < 1e-9)
        errors = []
        nonzero_errors = []
        for point in points:
            measured = (point["estimated_axis_m"] - baseline) * 1000.0
            error = measured - point["motion_mm"]
            point["measured_motion_mm"] = float(measured)
            point["motion_error_mm"] = float(error)
            errors.append(error)
            if abs(point["motion_mm"]) > 1e-9:
                nonzero_errors.append(error)
            point_rows.append(
                {
                    "name": curve["name"],
                    "view_count": curve["view_count"],
                    "angles_deg": curve["angles_deg"],
                    "use_known_poses": curve["use_known_poses"],
                    **point,
                }
            )
        errors_arr = np.asarray(errors, dtype=np.float64)
        nz_arr = np.asarray(nonzero_errors, dtype=np.float64)
        curve_rows.append(
            {
                "name": curve["name"],
                "view_count": curve["view_count"],
                "angles_deg": curve["angles_deg"],
                "use_known_poses": curve["use_known_poses"],
                "motion_mae_mm": float(np.mean(np.abs(errors_arr))),
                "motion_rmse_mm": float(np.sqrt(np.mean(errors_arr**2))),
                "nonzero_motion_mae_mm": float(np.mean(np.abs(nz_arr))),
                "nonzero_motion_rmse_mm": float(np.sqrt(np.mean(nz_arr**2))),
                "max_abs_motion_error_mm": float(np.max(np.abs(errors_arr))),
                "points": points,
            }
        )

    summary = {
        "axis": args.axis,
        "sequence_dir": str(args.sequence_dir),
        "motion_subset_dir": str(args.motion_subset_dir),
        "metric_definition": "Primary summary is nonzero_motion_mae_mm: mean absolute measured-minus-commanded motion error over nonzero commanded motions.",
        "by_view_count": _summarize_by_view_count(curve_rows),
        "best_by_view_count": _best_by_view_count(curve_rows),
        "curves": sorted(curve_rows, key=lambda r: (r["view_count"], r["nonzero_motion_mae_mm"], r["name"])),
    }
    (args.out / "motion_subset_curves.json").write_text(json.dumps(summary, indent=2))
    _plot_all_curves(summary["curves"], args.out / "motion_curves_all.png")
    _plot_error_by_view_count(summary, args.out / "motion_error_by_view_count.png")
    _plot_best_curves(summary, args.out / "motion_curves_best_by_view_count.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "curves"}, indent=2))


def _masked_depth_to_world(depth_m, mask, intrinsics, pose):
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
    return world[:, :3]


def _summarize_by_view_count(curves):
    out = {}
    for k in sorted({row["view_count"] for row in curves}):
        vals = [row for row in curves if row["view_count"] == k]
        metric = np.asarray([v["nonzero_motion_mae_mm"] for v in vals], dtype=np.float64)
        out[str(k)] = {
            "curve_count": len(vals),
            "mean_nonzero_motion_mae_mm": float(np.mean(metric)),
            "median_nonzero_motion_mae_mm": float(np.median(metric)),
            "best_nonzero_motion_mae_mm": float(np.min(metric)),
            "worst_nonzero_motion_mae_mm": float(np.max(metric)),
        }
    return out


def _best_by_view_count(curves):
    out = {}
    for k in sorted({row["view_count"] for row in curves}):
        best = min([row for row in curves if row["view_count"] == k], key=lambda r: r["nonzero_motion_mae_mm"])
        out[str(k)] = {
            "name": best["name"],
            "view_count": best["view_count"],
            "angles_deg": best["angles_deg"],
            "use_known_poses": best["use_known_poses"],
            "nonzero_motion_mae_mm": best["nonzero_motion_mae_mm"],
            "nonzero_motion_rmse_mm": best["nonzero_motion_rmse_mm"],
            "max_abs_motion_error_mm": best["max_abs_motion_error_mm"],
        }
    return out


def _plot_all_curves(curves, path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot([-5, 5], [-5, 5], color="black", linewidth=1.2, label="Ideal")
    for curve in curves:
        pts = sorted(curve["points"], key=lambda p: p["motion_mm"])
        alpha = 0.35 if curve["view_count"] < 4 else 0.75
        ax.plot(
            [p["motion_mm"] for p in pts],
            [p["measured_motion_mm"] for p in pts],
            marker="o",
            linewidth=1.2,
            alpha=alpha,
            label=f"{curve['view_count']}v {curve['name']}",
        )
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Measured world-z motion (mm)")
    ax.set_title("Measured motion curves for camera subsets")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_error_by_view_count(summary, path):
    counts = [int(k) for k in summary["by_view_count"].keys()]
    mean = [summary["by_view_count"][str(k)]["mean_nonzero_motion_mae_mm"] for k in counts]
    best = [summary["by_view_count"][str(k)]["best_nonzero_motion_mae_mm"] for k in counts]
    worst = [summary["by_view_count"][str(k)]["worst_nonzero_motion_mae_mm"] for k in counts]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(counts, mean, marker="o", label="Mean curve MAE")
    ax.plot(counts, best, marker="s", label="Best curve MAE")
    ax.plot(counts, worst, marker="^", label="Worst curve MAE")
    ax.set_xlabel("Number of cameras")
    ax.set_ylabel("Nonzero motion MAE (mm)")
    ax.set_title("Motion measurement error vs camera count")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_best_curves(summary, path):
    best_names = {row["name"] for row in summary["best_by_view_count"].values()}
    curves = [row for row in summary["curves"] if row["name"] in best_names]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot([-5, 5], [-5, 5], color="black", linewidth=1.2, label="Ideal")
    for curve in sorted(curves, key=lambda r: r["view_count"]):
        pts = sorted(curve["points"], key=lambda p: p["motion_mm"])
        ax.plot(
            [p["motion_mm"] for p in pts],
            [p["measured_motion_mm"] for p in pts],
            marker="o",
            label=f"{curve['view_count']}v {curve['name']}",
        )
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Measured world-z motion (mm)")
    ax.set_title("Best motion curve by camera count")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
