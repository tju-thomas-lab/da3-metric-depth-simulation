#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle


SETS = [
    {
        "name": "Best 4 views",
        "angles": [120, 130, 140, 150],
        "raw_mae": "0.86 mm raw",
        "cal_mae": "0.43 mm LOO calibrated",
        "color": "#26737d",
    },
    {
        "name": "Best 6 views",
        "angles": [120, 130, 140, 150, 160, 170],
        "raw_mae": "0.52 mm raw",
        "cal_mae": "0.29 mm LOO calibrated",
        "color": "#5a8f2a",
    },
    {
        "name": "Best 8 views",
        "angles": [80, 90, 100, 110, 120, 130, 140, 150],
        "raw_mae": "0.51 mm raw",
        "cal_mae": "0.13 mm LOO calibrated",
        "color": "#c15a2c",
    },
    {
        "name": "Full tested half-orbit",
        "angles": list(range(0, 181, 10)),
        "raw_mae": "4.19 mm raw",
        "cal_mae": "20.10 mm LOO calibrated",
        "color": "#6b6f76",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot top-down camera layouts for DA3 view subsets.")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/camera_layouts_optimum_sets.png"))
    parser.add_argument("--radius-m", type=float, default=1.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.2), dpi=170)
    for ax, spec in zip(axes.ravel(), SETS):
        _plot_layout(ax, spec, args.radius_m)

    fig.suptitle("Top-down simulated camera layouts around isocenter", y=0.995, fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out)
    plt.close(fig)
    print(args.out)


def _plot_layout(ax, spec: dict, radius_m: float) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
    ax.axis("off")

    # Tested orbit context.
    ax.add_patch(Arc((0, 0), 2 * radius_m, 2 * radius_m, theta1=0, theta2=180, color="#c8cdd2", lw=1.4))
    for angle in range(0, 181, 10):
        x, y = _xy(angle, radius_m)
        ax.plot(x, y, marker="o", ms=2.3, color="#c8cdd2", zorder=1)

    # Treatment-room axes.
    ax.add_patch(FancyArrowPatch((0, 0), (0.56, 0), arrowstyle="-|>", mutation_scale=10, color="#34383d", lw=1))
    ax.add_patch(FancyArrowPatch((0, 0), (0, 0.56), arrowstyle="-|>", mutation_scale=10, color="#34383d", lw=1))
    ax.text(0.62, 0, "+x", va="center", fontsize=8)
    ax.text(0, 0.64, "+y", ha="center", fontsize=8)

    # Phantom/couch/isocenter.
    ax.add_patch(Rectangle((-0.15, -0.15), 0.30, 0.30, angle=0, facecolor="#f0d36b", edgecolor="#8d7a2f", lw=1.2, zorder=3))
    ax.plot(0, 0, marker="+", ms=10, mew=1.6, color="#111111", zorder=4)
    ax.text(0.0, -0.27, "isocenter / cube", ha="center", va="top", fontsize=7)

    # Highlight selected cameras and their viewing directions.
    for angle in spec["angles"]:
        x, y = _xy(angle, radius_m)
        ax.plot(x, y, marker="o", ms=6, color=spec["color"], zorder=5)
        end = np.array([x, y]) * 0.82
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                tuple(end),
                arrowstyle="-|>",
                mutation_scale=8,
                color=spec["color"],
                alpha=0.75,
                lw=1.0,
                zorder=4,
            )
        )
        if angle % 20 == 0 or len(spec["angles"]) <= 6:
            label = f"{angle}°"
            label_pos = np.array([x, y]) * 1.10
            ax.text(label_pos[0], label_pos[1], label, ha="center", va="center", fontsize=7, color=spec["color"])

    ax.text(
        -1.55,
        -1.50,
        f"{spec['name']}\n{_angle_text(spec['angles'])}\n{spec['raw_mae']}; {spec['cal_mae']}",
        ha="left",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#d0d3d6", "lw": 0.8},
    )


def _xy(angle_deg: float, radius_m: float) -> tuple[float, float]:
    angle = np.deg2rad(angle_deg)
    return float(radius_m * np.cos(angle)), float(radius_m * np.sin(angle))


def _angle_text(angles: list[int]) -> str:
    if len(angles) > 10:
        return "0-180° every 10°"
    return ", ".join(f"{a}°" for a in angles)


if __name__ == "__main__":
    main()
