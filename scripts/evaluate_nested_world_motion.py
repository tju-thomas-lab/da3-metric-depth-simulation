#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.camera import CameraIntrinsics, CameraPose
from da3_metric_sim.geometry import intrinsics_from_metadata, pose_from_metadata_frame
from da3_metric_sim.metrics import load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure world-axis motion from nested DA3 depth maps.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--nested-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view-count", type=int, default=4)
    parser.add_argument("--axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--source", choices=["pred", "gt"], default="pred")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    nested_meta = json.loads((args.nested_dir / "metadata.json").read_text()) if args.source == "pred" else None
    intrinsics = intrinsics_from_metadata(seq_meta)
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    axis_idx = {"x": 0, "y": 1, "z": 2}[args.axis]

    if args.source == "pred":
        run_records = [run for run in nested_meta["runs"] if int(run["view_count"]) == args.view_count]
    else:
        grouped = {}
        for frame in seq_meta["frames"]:
            grouped.setdefault(float(frame["motion_mm"]), []).append(frame)
        run_records = [
            {
                "motion_mm": motion,
                "view_count": args.view_count,
                "run_dir": None,
                "frames": [
                    {"stem": frame["stem"], "angle_deg": frame["angle_deg"], "pred_depth_m_path": None}
                    for frame in sorted(frames, key=lambda f: f["angle_deg"])[: args.view_count]
                ],
            }
            for motion, frames in sorted(grouped.items())
        ]

    rows = []
    for run in run_records:
        per_view_axis = []
        for pred_frame in run["frames"]:
            frame = frame_by_stem[pred_frame["stem"]]
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            if args.source == "pred":
                depth = load_depth_m(Path(run["run_dir"]) / pred_frame["pred_depth_m_path"])
                depth = resize_depth_to_shape(depth, mask.shape)
            else:
                depth = load_depth_m(args.sequence_dir / frame["depth_m_path"])
            pose = pose_from_metadata_frame(frame)
            world_points = _masked_depth_to_world(depth, mask, intrinsics, pose)
            per_view_axis.append(float(np.median(world_points[:, axis_idx])))
        rows.append(
            {
                "motion_mm": float(run["motion_mm"]),
                "estimated_axis_m": float(np.median(per_view_axis)),
                "per_view_axis_m": per_view_axis,
            }
        )

    baseline = next(row["estimated_axis_m"] for row in rows if abs(row["motion_mm"]) < 1e-9)
    for row in rows:
        row["measured_motion_mm"] = (row["estimated_axis_m"] - baseline) * 1000.0
        row["motion_error_mm"] = row["measured_motion_mm"] - row["motion_mm"]

    errors = np.array([row["motion_error_mm"] for row in rows])
    summary = {
        "source": args.source,
        "axis": args.axis,
        "view_count": args.view_count,
        "mae_motion_mm": float(np.mean(np.abs(errors))),
        "rmse_motion_mm": float(np.sqrt(np.mean(errors**2))),
        "max_abs_motion_error_mm": float(np.max(np.abs(errors))),
        "rows": rows,
    }
    (args.out / f"world_{args.axis}_motion_{args.source}.json").write_text(json.dumps(summary, indent=2))
    _plot(summary, args.out / f"world_{args.axis}_motion_{args.source}.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def _masked_depth_to_world(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
) -> np.ndarray:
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


def _plot(summary: dict, path: Path) -> None:
    rows = sorted(summary["rows"], key=lambda r: r["motion_mm"])
    x = np.array([row["motion_mm"] for row in rows])
    y = np.array([row["measured_motion_mm"] for row in rows])
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=150)
    ax.plot(x, x, color="black", linewidth=1, label="Ideal")
    ax.plot(x, y, marker="o", label=f"{summary['source']} measured")
    ax.set_xlabel("Commanded motion (mm)")
    ax.set_ylabel("Measured motion (mm)")
    ax.set_title(f"World {summary['axis']} motion measurement")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
