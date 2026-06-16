#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_monocular_breathing_roi_trace import DEFAULT_ROIS, detrend_norm, infer_camera, roi_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sparse KLT monocular breathing trace from torso ROIs.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/DB/MMC17_DB_T6.mov"))
    parser.add_argument("--vicon-window", type=Path, default=Path("outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/breathing_trial/monocular_klt_T6"))
    parser.add_argument("--camera", default=None)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--sample-fps", type=float, default=15.0)
    parser.add_argument("--max-points", type=int, default=260)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    camera = args.camera or infer_camera(args.video)
    rois = DEFAULT_ROIS[camera]
    df, debug, actual_fps = run_klt(args.video, rois, args.max_width, args.sample_fps, args.max_points)
    df.to_csv(args.out / "monocular_klt_trace.csv", index=False)
    vicon = pd.read_csv(args.vicon_window)
    metrics = compare_with_lag(df, vicon)
    summary = {
        "video": str(args.video),
        "camera": camera,
        "rois": rois,
        "sample_fps_actual": actual_fps,
        "max_points": args.max_points,
        "metrics": metrics,
        "method": "Shi-Tomasi features initialized in torso/static ROIs, tracked by pyramidal Lucas-Kanade optical flow; median ROI displacement compared with VICON chest-grid PCA trace.",
    }
    (args.out / "monocular_klt_summary.json").write_text(json.dumps(summary, indent=2))
    plot(df, vicon, metrics, args.out / "monocular_klt_vs_vicon.png")
    save_debug(debug, rois, args.out / "monocular_klt_debug_frames.jpg")
    print(json.dumps(summary, indent=2))


def run_klt(video: Path, rois: dict[str, tuple[float, float, float, float]], max_width: int, sample_fps: float, max_points: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    stride = max(1, int(round(src_fps / sample_fps)))
    actual_fps = src_fps / stride

    frame_i = -1
    sample_i = -1
    first_gray = None
    prev_gray = None
    points = {}
    initial = {}
    prev_pts = {}
    rows = []
    debug = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        if frame_i % stride != 0:
            continue
        sample_i += 1
        if max_width and frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if first_gray is None:
            first_gray = gray
            prev_gray = gray
            for name, roi in rois.items():
                mask = roi_mask(gray.shape, roi).astype(np.uint8) * 255
                pts = cv2.goodFeaturesToTrack(gray, maxCorners=max_points, qualityLevel=0.004, minDistance=8, blockSize=7, mask=mask)
                if pts is None:
                    pts = np.empty((0, 1, 2), dtype=np.float32)
                points[name] = pts.astype(np.float32)
                initial[name] = pts.reshape(-1, 2).copy()
                prev_pts[name] = pts.astype(np.float32)
        else:
            for name in rois:
                pts = prev_pts[name]
                if len(pts) == 0:
                    continue
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                good = st.reshape(-1).astype(bool) if st is not None else np.zeros(len(pts), dtype=bool)
                prev_pts[name] = nxt[good].reshape(-1, 1, 2).astype(np.float32)
                initial[name] = initial[name][good]
            prev_gray = gray

        row = {"sample": sample_i, "video_frame": frame_i, "time_s": frame_i / src_fps}
        for name in rois:
            cur = prev_pts[name].reshape(-1, 2)
            init = initial[name]
            if len(cur) == 0:
                dx = dy = np.nan
            else:
                delta = cur - init
                dx = float(np.nanmedian(delta[:, 0]))
                dy = float(np.nanmedian(delta[:, 1]))
            row[f"{name}_klt_dx_px"] = dx
            row[f"{name}_klt_dy_px"] = dy
            row[f"{name}_valid_points"] = int(len(cur))
        for name in ["chest", "abdomen"]:
            row[f"{name}_klt_dx_tablecorr_px"] = row[f"{name}_klt_dx_px"] - row["static_table_klt_dx_px"]
            row[f"{name}_klt_dy_tablecorr_px"] = row[f"{name}_klt_dy_px"] - row["static_table_klt_dy_px"]
        row["torso_mean_klt_dx_tablecorr_px"] = 0.5 * (row["chest_klt_dx_tablecorr_px"] + row["abdomen_klt_dx_tablecorr_px"])
        row["torso_mean_klt_dy_tablecorr_px"] = 0.5 * (row["chest_klt_dy_tablecorr_px"] + row["abdomen_klt_dy_tablecorr_px"])
        rows.append(row)
        if sample_i in [0, 30, 100, 180, 300, 500]:
            debug.append((sample_i, frame.copy(), {k: prev_pts[k].reshape(-1, 2).copy() for k in rois}))
    cap.release()
    return pd.DataFrame(rows), debug, actual_fps


def compare_with_lag(df: pd.DataFrame, vicon: pd.DataFrame) -> dict:
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    t = df["time_s"].to_numpy()
    out = {}
    for key in ["chest_klt_dy_tablecorr_px", "abdomen_klt_dy_tablecorr_px", "torso_mean_klt_dy_tablecorr_px", "torso_mean_klt_dx_tablecorr_px"]:
        y = detrend_norm(df[key].to_numpy())
        best = {"corr": -np.inf, "lag_s": 0.0, "sign": 1}
        for lag in np.linspace(-3.0, 3.0, 121):
            ref = np.interp(t + lag, vt, vy)
            for sign in [1, -1]:
                corr = float(np.corrcoef(sign * y, ref)[0, 1])
                if np.isfinite(corr) and corr > best["corr"]:
                    best = {"corr": corr, "lag_s": float(lag), "sign": sign}
        out[key] = best
    return out


def plot(df: pd.DataFrame, vicon: pd.DataFrame, metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    axes[0].plot(vt, vy, color="k", lw=1.0, label="VICON PC1")
    for key in ["chest_klt_dy_tablecorr_px", "abdomen_klt_dy_tablecorr_px", "torso_mean_klt_dy_tablecorr_px"]:
        m = metrics[key]
        y = detrend_norm(df[key].to_numpy())
        axes[0].plot(df["time_s"] + m["lag_s"], m["sign"] * y, lw=0.8, label=f"{key} corr={m['corr']:.2f}, lag={m['lag_s']:.2f}s")
    axes[0].set_title("Sparse KLT monocular breathing traces vs VICON")
    axes[0].set_ylabel("normalized")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(df["time_s"], df["chest_valid_points"], label="chest")
    axes[1].plot(df["time_s"], df["abdomen_valid_points"], label="abdomen")
    axes[1].plot(df["time_s"], df["static_table_valid_points"], label="static")
    axes[1].set_ylabel("valid KLT points")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    keys = list(metrics.keys())
    axes[2].bar(np.arange(len(keys)), [metrics[k]["corr"] for k in keys])
    axes[2].set_xticks(np.arange(len(keys)))
    axes[2].set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("best lagged corr")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_xlabel("video time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_debug(debug, rois, path: Path) -> None:
    panels = []
    for idx, frame, pts_by_roi in debug:
        draw = frame.copy()
        h, w = draw.shape[:2]
        for name, roi in rois.items():
            x0, y0, x1, y1 = roi
            color = {"chest": (0, 255, 255), "abdomen": (0, 180, 255), "static_table": (255, 180, 0)}.get(name, (255, 255, 255))
            cv2.rectangle(draw, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), color, 2)
            for x, y in pts_by_roi.get(name, []):
                cv2.circle(draw, (int(x), int(y)), 2, color, -1)
            cv2.putText(draw, f"sample {idx}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(draw)
    if not panels:
        return
    cols = 2
    ph, pw = panels[0].shape[:2]
    rows = (len(panels) + cols - 1) // cols
    sheet = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
    for i, panel in enumerate(panels):
        sheet[(i // cols) * ph : (i // cols + 1) * ph, (i % cols) * pw : (i % cols + 1) * pw] = panel
    cv2.imwrite(str(path), sheet)


if __name__ == "__main__":
    main()
