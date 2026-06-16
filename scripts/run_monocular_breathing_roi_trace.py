#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_ROIS = {
    "T6": {
        "chest": (0.34, 0.34, 0.61, 0.58),
        "abdomen": (0.43, 0.43, 0.74, 0.70),
        "static_table": (0.05, 0.52, 0.25, 0.82),
    },
    "T4": {
        "chest": (0.37, 0.24, 0.64, 0.50),
        "abdomen": (0.43, 0.35, 0.72, 0.62),
        "static_table": (0.09, 0.55, 0.33, 0.84),
    },
    "T5": {
        "chest": (0.36, 0.24, 0.62, 0.50),
        "abdomen": (0.43, 0.36, 0.73, 0.64),
        "static_table": (0.08, 0.58, 0.32, 0.86),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple monocular breathing trace from fixed ROIs and optical flow.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/DB/MMC17_DB_T6.mov"))
    parser.add_argument("--vicon-window", type=Path, default=Path("outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/breathing_trial/monocular_roi_T6"))
    parser.add_argument("--camera", default=None, help="Camera id such as T6. Inferred from filename if omitted.")
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    camera = args.camera or infer_camera(args.video)
    rois = DEFAULT_ROIS.get(camera)
    if rois is None:
        raise KeyError(f"No default ROI for camera {camera}")
    rows, debug_frames, actual_fps = run_trace(args.video, rois, args.max_width, args.sample_fps, args.max_seconds)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "monocular_roi_trace.csv", index=False)

    vicon = pd.read_csv(args.vicon_window)
    metrics = compare_to_vicon(df, vicon)
    summary = {
        "video": str(args.video),
        "camera": camera,
        "rois": rois,
        "sample_fps_requested": args.sample_fps,
        "sample_fps_actual": actual_fps,
        "metrics": metrics,
        "method": "Fixed torso ROIs with Farneback optical-flow median displacement, static-table correction, and comparison to VICON chest-grid PCA trace.",
        "note": "This is a non-Sapiens baseline used to verify timing and signal direction before replacing the fixed ROIs with Sapiens body/torso masks.",
    }
    (args.out / "monocular_roi_summary.json").write_text(json.dumps(summary, indent=2))
    plot_trace(df, vicon, metrics, args.out / "monocular_roi_vs_vicon.png")
    save_debug(debug_frames, rois, args.out / "monocular_roi_debug_frames.jpg")
    print(json.dumps(summary, indent=2))


def infer_camera(video: Path) -> str:
    stem = video.stem
    return stem.split("_")[-1]


def run_trace(video: Path, rois: dict[str, tuple[float, float, float, float]], max_width: int, sample_fps: float, max_seconds: float | None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    stride = max(1, int(round(src_fps / sample_fps)))
    actual_fps = src_fps / stride
    rows = []
    prev_gray = None
    cumulative = {name: np.zeros(2, dtype=np.float64) for name in rois}
    debug_frames = []
    frame_i = -1
    sample_i = -1
    max_frames = int(max_seconds * src_fps) if max_seconds else None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        if max_frames is not None and frame_i >= max_frames:
            break
        if frame_i % stride != 0:
            continue
        sample_i += 1
        if max_width and frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            flow = np.zeros((gray.shape[0], gray.shape[1], 2), dtype=np.float32)
        else:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 4, 31, 4, 7, 1.5, 0)
        prev_gray = gray
        row = {"sample": sample_i, "video_frame": frame_i, "time_s": frame_i / src_fps}
        roi_flow = {}
        for name, roi in rois.items():
            mask = roi_mask(gray.shape, roi)
            med = np.nanmedian(flow[mask], axis=0)
            cumulative[name] += med
            roi_flow[name] = med
            row[f"{name}_flow_dx_px"] = float(med[0])
            row[f"{name}_flow_dy_px"] = float(med[1])
            row[f"{name}_cum_dx_px"] = float(cumulative[name][0])
            row[f"{name}_cum_dy_px"] = float(cumulative[name][1])
        for name in ["chest", "abdomen"]:
            row[f"{name}_cum_dy_tablecorr_px"] = float(cumulative[name][1] - cumulative["static_table"][1])
            row[f"{name}_cum_dx_tablecorr_px"] = float(cumulative[name][0] - cumulative["static_table"][0])
        row["torso_mean_cum_dy_tablecorr_px"] = 0.5 * (row["chest_cum_dy_tablecorr_px"] + row["abdomen_cum_dy_tablecorr_px"])
        row["torso_mean_cum_dx_tablecorr_px"] = 0.5 * (row["chest_cum_dx_tablecorr_px"] + row["abdomen_cum_dx_tablecorr_px"])
        rows.append(row)
        if sample_i in [0, 20, 80, 160, 260, 360]:
            debug_frames.append((sample_i, frame.copy()))
    cap.release()
    return rows, debug_frames, actual_fps


def roi_mask(shape: tuple[int, int], roi: tuple[float, float, float, float]) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = roi
    mask = np.zeros((h, w), dtype=bool)
    mask[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = True
    return mask


def compare_to_vicon(df: pd.DataFrame, vicon: pd.DataFrame) -> dict:
    vt = vicon["video_time_s"].to_numpy()
    vy = vicon["breathing_pc1_mm_like"].to_numpy()
    vy = detrend_norm(vy)
    metrics = {}
    for key in ["chest_cum_dy_tablecorr_px", "abdomen_cum_dy_tablecorr_px", "torso_mean_cum_dy_tablecorr_px", "torso_mean_cum_dx_tablecorr_px"]:
        y = detrend_norm(df[key].to_numpy())
        ref = np.interp(df["time_s"].to_numpy(), vt, vy)
        corr = float(np.corrcoef(y, ref)[0, 1]) if len(y) > 2 else np.nan
        corr_flip = float(np.corrcoef(-y, ref)[0, 1]) if len(y) > 2 else np.nan
        metrics[key] = {"corr_with_vicon": corr, "best_abs_corr": max(abs(corr), abs(corr_flip)), "sign": 1 if abs(corr) >= abs(corr_flip) else -1}
    return metrics


def detrend_norm(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    good = np.isfinite(y)
    if good.sum() < 3:
        return np.zeros_like(y)
    x = np.arange(len(y), dtype=np.float64)
    coef = np.polyfit(x[good], y[good], 1)
    out = y - np.polyval(coef, x)
    std = np.nanstd(out)
    return (out - np.nanmean(out)) / max(std, 1e-9)


def plot_trace(df: pd.DataFrame, vicon: pd.DataFrame, metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    axes[0].plot(vt, vy, color="k", lw=1.0, label="VICON chest-grid PC1")
    for key, label in [
        ("chest_cum_dy_tablecorr_px", "chest vertical ROI flow"),
        ("abdomen_cum_dy_tablecorr_px", "abdomen vertical ROI flow"),
        ("torso_mean_cum_dy_tablecorr_px", "torso mean vertical ROI flow"),
    ]:
        sign = metrics[key]["sign"]
        axes[0].plot(df["time_s"], sign * detrend_norm(df[key].to_numpy()), lw=0.8, label=f"{label} (sign aligned)")
    axes[0].set_title("Monocular ROI breathing traces against VICON reference")
    axes[0].set_ylabel("normalized signal")
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)

    axes[1].plot(df["time_s"], df["chest_cum_dy_tablecorr_px"], label="chest dy table-corrected")
    axes[1].plot(df["time_s"], df["abdomen_cum_dy_tablecorr_px"], label="abdomen dy table-corrected")
    axes[1].plot(df["time_s"], df["static_table_cum_dy_px"], label="static table dy raw", alpha=0.6)
    axes[1].set_ylabel("cumulative px")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    keys = list(metrics.keys())
    vals = [metrics[k]["best_abs_corr"] for k in keys]
    axes[2].bar(np.arange(len(keys)), vals)
    axes[2].set_xticks(np.arange(len(keys)))
    axes[2].set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylabel("|corr| vs VICON")
    axes[2].set_ylim(0, 1)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_xlabel("video time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_debug(frames: list[tuple[int, np.ndarray]], rois: dict[str, tuple[float, float, float, float]], path: Path) -> None:
    panels = []
    for idx, frame in frames:
        draw = frame.copy()
        h, w = draw.shape[:2]
        colors = {"chest": (0, 255, 255), "abdomen": (0, 180, 255), "static_table": (255, 180, 0)}
        for name, roi in rois.items():
            x0, y0, x1, y1 = roi
            p0 = (int(x0 * w), int(y0 * h))
            p1 = (int(x1 * w), int(y1 * h))
            cv2.rectangle(draw, p0, p1, colors.get(name, (255, 255, 255)), 2)
            cv2.putText(draw, name, (p0[0], max(20, p0[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors.get(name, (255, 255, 255)), 1, cv2.LINE_AA)
        cv2.putText(draw, f"sample {idx}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(draw)
    if not panels:
        return
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    ph, pw = panels[0].shape[:2]
    sheet = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
    for i, img in enumerate(panels):
        sheet[(i // cols) * ph : (i // cols + 1) * ph, (i % cols) * pw : (i % cols + 1) * pw] = img
    cv2.imwrite(str(path), sheet)


if __name__ == "__main__":
    main()
