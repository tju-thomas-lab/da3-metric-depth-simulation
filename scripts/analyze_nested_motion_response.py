#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.metrics import load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot nested DA3 motion response for one view-count condition.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--nested-dir", type=Path, required=True)
    parser.add_argument("--view-count", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    nested_meta = json.loads((args.nested_dir / "metadata.json").read_text())
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    rows = []

    for run in nested_meta["runs"]:
        if int(run["view_count"]) != args.view_count:
            continue
        run_dir = Path(run["run_dir"])
        for pred_frame in run["frames"]:
            frame = frame_by_stem[pred_frame["stem"]]
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            depth = load_depth_m(run_dir / pred_frame["pred_depth_m_path"])
            depth = resize_depth_to_shape(depth, mask.shape)
            valid = mask & np.isfinite(depth) & (depth > 0)
            rows.append(
                {
                    "angle_deg": frame["angle_deg"],
                    "motion_mm": frame["motion_mm"],
                    "median_depth_mm": float(np.median(depth[valid]) * 1000.0),
                    "mean_depth_mm": float(np.mean(depth[valid]) * 1000.0),
                    "valid_pixels": int(np.sum(valid)),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for angle in sorted({row["angle_deg"] for row in rows}):
        selected = sorted([row for row in rows if row["angle_deg"] == angle], key=lambda r: r["motion_mm"])
        x = np.array([row["motion_mm"] for row in selected])
        y = np.array([row["median_depth_mm"] for row in selected])
        y = y - y[x == 0][0] if np.any(x == 0) else y - y[0]
        ax.plot(x, y, marker="o", label=f"{angle:g} deg")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Commanded phantom motion (mm)")
    ax.set_ylabel("Median masked depth change (mm)")
    ax.set_title(f"Nested DA3 motion response ({args.view_count} views)")
    ax.legend(title="Camera orbit")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out)
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {args.out}")
    print(f"Wrote {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
