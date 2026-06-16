#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare known-pose and predicted-pose motion curve evaluations.")
    parser.add_argument("--known", type=Path, required=True, help="Known-extrinsics motion_subset_curves.json")
    parser.add_argument("--predicted", type=Path, required=True, help="Predicted-extrinsics motion_subset_curves.json")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    known = json.loads(args.known.read_text())
    predicted = json.loads(args.predicted.read_text())

    known_by_name = {row["name"]: row for row in known["curves"]}
    predicted_by_name = {row["name"]: row for row in predicted["curves"]}
    names = sorted(set(known_by_name) & set(predicted_by_name), key=lambda n: (known_by_name[n]["view_count"], n))
    rows = []
    for name in names:
        k = known_by_name[name]
        p = predicted_by_name[name]
        rows.append(
            {
                "name": name,
                "view_count": k["view_count"],
                "angles_deg": k["angles_deg"],
                "known_nonzero_motion_mae_mm": k["nonzero_motion_mae_mm"],
                "predicted_nonzero_motion_mae_mm": p["nonzero_motion_mae_mm"],
                "predicted_minus_known_mae_mm": p["nonzero_motion_mae_mm"] - k["nonzero_motion_mae_mm"],
                "known_points": k["points"],
                "predicted_points": p["points"],
            }
        )

    summary = {
        "metric_definition": "nonzero_motion_mae_mm is mean absolute measured-minus-commanded motion error over nonzero commanded motions.",
        "known_source": str(args.known),
        "predicted_source": str(args.predicted),
        "rows": rows,
    }
    (args.out / "pose_mode_motion_comparison.json").write_text(json.dumps(summary, indent=2))
    _plot_error_bars(rows, args.out / "pose_mode_motion_error_by_subset.png")
    _plot_curves(rows, args.out / "pose_mode_motion_curves.png")
    print(json.dumps({"rows": [{k: v for k, v in row.items() if not k.endswith("_points")} for row in rows]}, indent=2))


def _plot_error_bars(rows: list[dict], path: Path) -> None:
    labels = [f"{row['view_count']}v\n{row['name'].split('_', 1)[1]}" for row in rows]
    x = np.arange(len(rows))
    width = 0.38
    known = [row["known_nonzero_motion_mae_mm"] for row in rows]
    predicted = [row["predicted_nonzero_motion_mae_mm"] for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    ax.bar(x - width / 2, known, width, label="Known calibrated extrinsics", color="#26737d")
    ax.bar(x + width / 2, predicted, width, label="Model-derived extrinsics", color="#c15a2c")
    ax.set_ylabel("Nonzero motion MAE (mm)")
    ax.set_title("Motion error: calibrated extrinsics vs model-derived extrinsics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_curves(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.5), dpi=150, sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, row in zip(axes, rows):
        ax.plot([-5, 5], [-5, 5], color="black", linewidth=1.0, label="Ideal")
        for label, points, color in [
            ("Known", row["known_points"], "#26737d"),
            ("Model-derived", row["predicted_points"], "#c15a2c"),
        ]:
            pts = sorted(points, key=lambda p: p["motion_mm"])
            ax.plot(
                [p["motion_mm"] for p in pts],
                [p["measured_motion_mm"] for p in pts],
                marker="o",
                linewidth=1.4,
                label=label,
                color=color,
            )
        ax.set_title(f"{row['view_count']} views: {row['name']}", fontsize=9)
        ax.grid(True, alpha=0.25)
    for ax in axes[2:]:
        ax.set_xlabel("Commanded world-z motion (mm)")
    for ax in axes[::2]:
        ax.set_ylabel("Measured world-z motion (mm)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Measured motion curves by pose source", y=0.995)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
