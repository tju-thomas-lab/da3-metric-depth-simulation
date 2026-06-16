#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.geometry import (
    estimate_cube_center_from_masked_depth,
    intrinsics_from_metadata,
    pose_from_metadata_frame,
)
from da3_metric_sim.metrics import load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate cube 3D center from one or more camera views.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--pred-dir", type=Path, help="Prediction directory. Omit for GT depth baseline.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", choices=["gt", "pred"], default="pred")
    parser.add_argument("--view-counts", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-combinations", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    intrinsics = intrinsics_from_metadata(metadata)
    grouped = _group_frames_by_motion(metadata["frames"])

    rows = []
    for motion_mm, frames in grouped.items():
        frames = sorted(frames, key=lambda f: f["angle_deg"])
        true_center = np.asarray(frames[0]["cube_center_m"], dtype=np.float64)
        per_view = [_estimate_view_center(args, intrinsics, frame) for frame in frames]

        for view_count in args.view_counts:
            if view_count > len(per_view):
                continue
            combos = list(combinations(range(len(per_view)), view_count))[: args.max_combinations]
            for combo in combos:
                estimate = np.mean([per_view[i]["estimated_center_m"] for i in combo], axis=0)
                error = (estimate - true_center) * 1000.0
                rows.append(
                    {
                        "motion_mm": motion_mm,
                        "view_count": view_count,
                        "angles_deg": [per_view[i]["angle_deg"] for i in combo],
                        "estimated_center_m": estimate.tolist(),
                        "true_center_m": true_center.tolist(),
                        "error_x_mm": float(error[0]),
                        "error_y_mm": float(error[1]),
                        "error_z_mm": float(error[2]),
                        "error_3d_mm": float(np.linalg.norm(error)),
                    }
                )

    summary = _summarize(rows, args)
    (args.out / "cube_center_multiview.json").write_text(json.dumps(summary, indent=2))
    _plot(summary, args.out / "cube_center_error_vs_views.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def _estimate_view_center(args: argparse.Namespace, intrinsics, frame: dict) -> dict:
    mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
    if args.source == "gt":
        depth = load_depth_m(args.sequence_dir / frame["depth_m_path"])
    else:
        if args.pred_dir is None:
            raise ValueError("--pred-dir is required for --source pred")
        depth = load_depth_m(args.pred_dir / f"{frame['stem']}.npy")
        depth = resize_depth_to_shape(depth, mask.shape)
    pose = pose_from_metadata_frame(frame)
    center = estimate_cube_center_from_masked_depth(
        depth_m=depth,
        mask=mask,
        intrinsics=intrinsics,
        pose=pose,
        cube_size_m=float(frame["cube_size_m"]),
    )
    return {
        "angle_deg": frame["angle_deg"],
        "estimated_center_m": center,
    }


def _group_frames_by_motion(frames: list[dict]) -> dict[float, list[dict]]:
    grouped: dict[float, list[dict]] = {}
    for frame in frames:
        grouped.setdefault(float(frame["motion_mm"]), []).append(frame)
    return dict(sorted(grouped.items()))


def _summarize(rows: list[dict], args: argparse.Namespace) -> dict:
    by_count = {}
    for view_count in sorted({row["view_count"] for row in rows}):
        vals = np.array([row["error_3d_mm"] for row in rows if row["view_count"] == view_count])
        by_count[str(view_count)] = {
            "mean_error_3d_mm": float(np.mean(vals)),
            "median_error_3d_mm": float(np.median(vals)),
            "p95_error_3d_mm": float(np.percentile(vals, 95)),
            "sample_count": int(vals.size),
        }
    return {
        "source": args.source,
        "pred_dir": None if args.pred_dir is None else str(args.pred_dir),
        "sequence_dir": str(args.sequence_dir),
        "method": "median mask depth + known half-cube optical-axis offset; average selected views",
        "by_view_count": by_count,
        "rows": rows,
    }


def _plot(summary: dict, path: Path) -> None:
    counts = [int(k) for k in summary["by_view_count"].keys()]
    med = [summary["by_view_count"][str(k)]["median_error_3d_mm"] for k in counts]
    p95 = [summary["by_view_count"][str(k)]["p95_error_3d_mm"] for k in counts]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(counts, med, marker="o", label="Median")
    ax.plot(counts, p95, marker="s", label="95th percentile")
    ax.set_xlabel("Number of fused camera views")
    ax.set_ylabel("Cube center 3D error (mm)")
    ax.set_title(f"Cube center error vs view count ({summary['source']})")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
