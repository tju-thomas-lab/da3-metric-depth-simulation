#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CHEST_LABELS = [
    "R11",
    "R12",
    "L11",
    "L12",
    "R21",
    "R22",
    "L21",
    "L22",
    "R31",
    "R32",
    "L31",
    "L32",
    "R41",
    "R42",
    "L41",
    "L42",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VICON breathing reference trace from CLIN_DB markers.")
    parser.add_argument("--csv", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/CLIN_DB.csv"))
    parser.add_argument("--matrices-json", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/MMC17_matrices.json"))
    parser.add_argument("--trial-key", default="CLIN_DB")
    parser.add_argument("--out", type=Path, default=Path("outputs/breathing_trial/vicon"))
    parser.add_argument("--vicon-fps", type=float, default=100.0)
    parser.add_argument("--video-fps", type=float, default=29.97002997002997)
    parser.add_argument("--video-frames", type=int, default=1284)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    meta = json.loads(args.matrices_json.read_text())
    start_frame = int(meta["files"][args.trial_key]["startFrame"])
    weights = meta["files"][args.trial_key].get("contributionMatrix", {})

    ref = build_reference(df, weights)
    ref["time_s"] = (ref["frame"] - ref["frame"].iloc[0]) / args.vicon_fps

    # Video-aligned VICON window. Assumption to verify later: video frame 0
    # corresponds to VICON frame `startFrame`.
    duration_s = args.video_frames / args.video_fps
    win = ref[(ref["frame"] >= start_frame) & (ref["frame"] < start_frame + duration_s * args.vicon_fps)].copy()
    win["video_time_s"] = (win["frame"] - start_frame) / args.vicon_fps
    win.to_csv(args.out / "clin_db_vicon_breathing_reference_video_window.csv", index=False)
    ref.to_csv(args.out / "clin_db_vicon_breathing_reference_full.csv", index=False)

    summary = {
        "csv": str(args.csv),
        "trial_key": args.trial_key,
        "start_frame": start_frame,
        "vicon_fps_assumed": args.vicon_fps,
        "video_fps": args.video_fps,
        "video_frames": args.video_frames,
        "video_duration_s": duration_s,
        "labels": CHEST_LABELS,
        "method": "PCA first component of centered 3D chest-grid marker displacements, sign selected to correlate with weighted marker Z displacement.",
        "outputs": {
            "full_csv": "clin_db_vicon_breathing_reference_full.csv",
            "video_window_csv": "clin_db_vicon_breathing_reference_video_window.csv",
            "plot": "clin_db_vicon_breathing_reference.png",
        },
    }
    (args.out / "clin_db_vicon_breathing_reference_summary.json").write_text(json.dumps(summary, indent=2))
    plot_reference(ref, win, args.out / "clin_db_vicon_breathing_reference.png", start_frame)
    print(json.dumps(summary, indent=2))


def build_reference(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    selected = df[df["label"].isin(CHEST_LABELS)].copy()
    frames = np.sort(selected["frame"].unique())
    coords = np.full((len(frames), len(CHEST_LABELS), 3), np.nan, dtype=np.float64)
    frame_to_idx = {frame: i for i, frame in enumerate(frames)}
    label_to_idx = {label: i for i, label in enumerate(CHEST_LABELS)}
    for row in selected.itertuples(index=False):
        coords[frame_to_idx[row.frame], label_to_idx[row.label]] = [row.X, row.Y, row.Z]

    # Fill short gaps per marker/axis by interpolation.
    for marker_i in range(coords.shape[1]):
        for axis_i in range(3):
            vals = coords[:, marker_i, axis_i]
            good = np.isfinite(vals)
            if good.sum() >= 2:
                vals[~good] = np.interp(frames[~good], frames[good], vals[good])
            coords[:, marker_i, axis_i] = vals

    baseline = np.nanmedian(coords[: min(100, len(coords))], axis=0, keepdims=True)
    disp = coords - baseline
    flat = disp.reshape(len(frames), -1)
    flat = np.nan_to_num(flat, nan=0.0)
    flat -= flat.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(flat, full_matrices=False)
    pc1 = flat @ vh[0]

    w = np.asarray([float(weights.get(label, 1.0)) for label in CHEST_LABELS], dtype=np.float64)
    w /= max(w.sum(), 1e-9)
    weighted_z = np.nansum(disp[:, :, 2] * w[None, :], axis=1)
    weighted_y = np.nansum(disp[:, :, 1] * w[None, :], axis=1)
    if np.corrcoef(pc1, weighted_z)[0, 1] < 0:
        pc1 *= -1.0

    out = pd.DataFrame(
        {
            "frame": frames.astype(int),
            "breathing_pc1_mm_like": pc1,
            "weighted_z_disp_mm": weighted_z,
            "weighted_y_disp_mm": weighted_y,
        }
    )
    for label_i, label in enumerate(CHEST_LABELS):
        out[f"{label}_x_disp_mm"] = disp[:, label_i, 0]
        out[f"{label}_y_disp_mm"] = disp[:, label_i, 1]
        out[f"{label}_z_disp_mm"] = disp[:, label_i, 2]
    return out


def plot_reference(ref: pd.DataFrame, win: pd.DataFrame, path: Path, start_frame: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=False)
    axes[0].plot(ref["frame"], ref["breathing_pc1_mm_like"], lw=0.8, label="PCA breathing trace")
    axes[0].axvline(start_frame, color="k", ls="--", lw=1, label="video start frame metadata")
    axes[0].set_title("Full CLIN_DB VICON breathing trace from chest marker grid")
    axes[0].set_xlabel("VICON frame")
    axes[0].set_ylabel("PC1 displacement (mm-like)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(win["video_time_s"], win["breathing_pc1_mm_like"], lw=1.0, label="PC1")
    axes[1].plot(win["video_time_s"], win["weighted_z_disp_mm"], lw=0.8, alpha=0.8, label="weighted Z")
    axes[1].plot(win["video_time_s"], win["weighted_y_disp_mm"], lw=0.8, alpha=0.8, label="weighted Y")
    axes[1].set_title("VICON reference window aligned to DB videos")
    axes[1].set_xlabel("video time (s)")
    axes[1].set_ylabel("displacement")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    labels = ["R11", "R21", "R31", "R41", "L11", "L21", "L31", "L41"]
    for label in labels:
        axes[2].plot(win["video_time_s"], win[f"{label}_z_disp_mm"], lw=0.7, label=label)
    axes[2].set_title("Representative individual chest marker Z displacements")
    axes[2].set_xlabel("video time (s)")
    axes[2].set_ylabel("Z displacement (mm)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(ncol=4, fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
