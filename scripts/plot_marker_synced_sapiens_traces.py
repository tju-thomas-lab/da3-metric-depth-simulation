#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_monocular_breathing_roi_trace import detrend_norm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot marker-synchronized Sapiens traces against VICON.")
    parser.add_argument("--marker-sync", type=Path, required=True)
    parser.add_argument("--sapiens-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads((args.marker_sync / "marker_sync_summary.json").read_text())
    vicon = pd.read_csv(args.marker_sync / "vicon_window_marker_synced.csv")
    sapiens = pd.read_csv(args.sapiens_out / "sapiens_trace.csv")
    markers = pd.read_csv(args.marker_sync / "torso_marker_trace.csv")
    metrics = summary["sapiens_metrics_at_marker_sync"]
    marker_metrics = summary["marker_metrics"]

    keys = [
        "sapiens_torso_core_klt_dx_px",
        "sapiens_torso_core_klt_dy_px",
        "sapiens_torso_core_area_px",
        "sapiens_upper_body_klt_dx_px",
        "sapiens_upper_body_klt_dy_px",
    ]
    keys = sorted(keys, key=lambda k: metrics[k]["marker_sync"]["corr"], reverse=True)[:4]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    vt = vicon["video_time_s_marker_synced"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    axes[0].plot(vt, vy, color="k", lw=1.2, label="VICON torso-grid PC1, marker-synced")
    for key in keys:
        m = metrics[key]["marker_sync"]
        y = detrend_norm(sapiens[key].to_numpy())
        axes[0].plot(sapiens["time_s"], m["sign"] * y, lw=1.0, label=f"{key} corr={m['corr']:.2f}")
    axes[0].set_title(args.title or f"Sapiens vs VICON after marker sync, lag={summary['selected_lag_s']:.3f}s")
    axes[0].set_ylabel("normalized")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    best_marker_key = summary["selected_sync_signal"]
    mm = marker_metrics[best_marker_key]
    axes[1].plot(vt, vy, color="k", lw=1.0, label="VICON marker-synced")
    axes[1].plot(markers["time_s"], mm["sign"] * detrend_norm(markers[best_marker_key].to_numpy()), lw=1.0, color="#b85c00", label=f"video marker trace: {best_marker_key}, corr={mm['corr']:.2f}")
    axes[1].set_title("Physical marker trace used for synchronization")
    axes[1].set_ylabel("normalized")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    x = np.arange(len(keys))
    axes[2].bar(x - 0.18, [metrics[k]["zero_lag"]["corr"] for k in keys], width=0.36, label="metadata zero-lag")
    axes[2].bar(x + 0.18, [metrics[k]["marker_sync"]["corr"] for k in keys], width=0.36, label="marker-synced")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("corr vs VICON")
    axes[2].set_xlabel("video time (s)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
