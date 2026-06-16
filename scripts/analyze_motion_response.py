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
    parser = argparse.ArgumentParser(description="Plot mean masked depth response versus known phantom motion.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--depth-kind", choices=["gt", "pred"], default="gt")
    parser.add_argument("--pred-dir", type=Path, help="Directory containing prediction files named <stem>.npy or <stem>_depth_mm.png.")
    parser.add_argument("--out", type=Path, help="Output plot path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    rows = []
    for frame in metadata["frames"]:
        stem = frame["stem"]
        mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
        if args.depth_kind == "gt":
            depth_path = args.sequence_dir / frame.get("depth_m_path", frame["depth_mm_path"])
        else:
            if args.pred_dir is None:
                raise ValueError("--pred-dir is required when --depth-kind pred")
            npy = args.pred_dir / f"{stem}.npy"
            png = args.pred_dir / f"{stem}_depth_mm.png"
            depth_path = npy if npy.exists() else png
        depth = load_depth_m(depth_path)
        depth = resize_depth_to_shape(depth, mask.shape)
        valid = mask & np.isfinite(depth) & (depth > 0)
        rows.append(
            {
                "angle_deg": frame["angle_deg"],
                "motion_mm": frame["motion_mm"],
                "mean_depth_mm": float(np.mean(depth[valid]) * 1000.0),
                "median_depth_mm": float(np.median(depth[valid]) * 1000.0),
                "valid_pixels": int(np.sum(valid)),
            }
        )

    out = args.out or args.sequence_dir / f"motion_response_{args.depth_kind}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for angle in sorted({row["angle_deg"] for row in rows}):
        angle_rows = sorted([row for row in rows if row["angle_deg"] == angle], key=lambda r: r["motion_mm"])
        x = np.array([row["motion_mm"] for row in angle_rows])
        y = np.array([row["median_depth_mm"] for row in angle_rows])
        y = y - y[x == 0][0] if np.any(x == 0) else y - y[0]
        ax.plot(x, y, marker="o", label=f"{angle:g} deg")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Commanded phantom motion (mm)")
    ax.set_ylabel("Median masked depth change (mm)")
    ax.set_title(f"{args.depth_kind.upper()} depth response")
    ax.legend(title="Camera orbit")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}")
    print(f"Wrote {json_out}")


if __name__ == "__main__":
    main()
