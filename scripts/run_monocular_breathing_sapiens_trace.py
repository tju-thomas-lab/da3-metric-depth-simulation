#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_monocular_breathing_roi_trace import detrend_norm


SAPIENS_REPO = Path("/mnt/d/_PROJECTS/Sapiens2/repo")
SAPIENS_PYTHON = Path("/home/dave/.venvs/sapiens2/bin/python")
SAPIENS_DENSE = SAPIENS_REPO / "sapiens/dense"
SAPIENS_CONFIG = SAPIENS_DENSE / "configs/seg/shutterstock_goliath/sapiens2_0.4b_seg_shutterstock_goliath-1024x768.py"
SAPIENS_CHECKPOINT = Path("/home/dave/sapiens2_host/seg/sapiens2_0.4b_seg.safetensors")

REGION_LABELS = {
    "sapiens_torso_core": {22, 23},
    "sapiens_upper_body": {1, 3, 11, 16, 20, 22, 23},
    "sapiens_body_all": set(range(1, 29)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monocular breathing trace using Sapiens segmentation labels.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/DB/MMC17_DB_T4.mov"))
    parser.add_argument("--vicon-window", type=Path, default=Path("outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/breathing_trial/monocular_sapiens_T4"))
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--max-points", type=int, default=300)
    parser.add_argument("--refresh-interval", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--skip-sapiens", action="store_true", help="Use existing *_seg.npy labels in the output folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out / "frames"
    seg_dir = args.out / "sapiens_seg"
    frame_table, actual_fps = extract_frames(args.video, frames_dir, args.max_width, args.sample_fps, args.max_seconds)
    frame_table.to_csv(args.out / "sampled_frames.csv", index=False)
    if not args.skip_sapiens:
        run_sapiens(frames_dir, seg_dir)
    df, debug = run_trace_from_labels(frames_dir, seg_dir, frame_table, args.max_points, args.refresh_interval)
    df.to_csv(args.out / "sapiens_trace.csv", index=False)

    vicon = pd.read_csv(args.vicon_window)
    metrics = compare_with_lag(df, vicon)
    summary = {
        "video": str(args.video),
        "sapiens_config": str(SAPIENS_CONFIG),
        "sapiens_checkpoint": str(SAPIENS_CHECKPOINT),
        "sample_fps_requested": args.sample_fps,
        "sample_fps_actual": actual_fps,
        "regions": {k: sorted(v) for k, v in REGION_LABELS.items()},
        "label_meaning": {"22": "Torso", "23": "Upper_Clothing"},
        "metrics": metrics,
        "method": "Sapiens segmentation labels define torso/upper-body masks. KLT features are initialized and refreshed only inside those masks, then median displacement is compared to the VICON chest-grid PCA breathing trace.",
    }
    (args.out / "sapiens_summary.json").write_text(json.dumps(summary, indent=2))
    plot(df, vicon, metrics, args.out / "sapiens_vs_vicon.png")
    save_debug(debug, args.out / "sapiens_debug_frames.jpg")
    print(json.dumps(summary, indent=2))


def extract_frames(video: Path, frames_dir: Path, max_width: int, sample_fps: float, max_seconds: float | None) -> tuple[pd.DataFrame, float]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    stride = max(1, int(round(src_fps / sample_fps)))
    actual_fps = src_fps / stride
    max_frames = int(max_seconds * src_fps) if max_seconds else None
    rows = []
    frame_i = -1
    sample_i = -1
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
        name = f"frame_{sample_i:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), frame)
        rows.append({"sample": sample_i, "video_frame": frame_i, "time_s": frame_i / src_fps, "image": name})
    cap.release()
    return pd.DataFrame(rows), actual_fps


def run_sapiens(frames_dir: Path, seg_dir: Path) -> None:
    seg_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(SAPIENS_PYTHON),
        "tools/vis/vis_seg.py",
        str(SAPIENS_CONFIG.relative_to(SAPIENS_DENSE)),
        str(SAPIENS_CHECKPOINT),
        "--input",
        str(frames_dir.resolve()),
        "--output",
        str(seg_dir.resolve()),
        "--save_pred",
        "--device",
        "cuda:0",
    ]
    subprocess.run(cmd, cwd=SAPIENS_DENSE, check=True)


def run_trace_from_labels(frames_dir: Path, seg_dir: Path, frame_table: pd.DataFrame, max_points: int, refresh_interval: int):
    prev_gray = None
    tracks: dict[str, np.ndarray] = {}
    initial: dict[str, np.ndarray] = {}
    rows = []
    debug = []
    for _, rec in frame_table.iterrows():
        sample_i = int(rec["sample"])
        frame = cv2.imread(str(frames_dir / rec["image"]))
        if frame is None:
            raise RuntimeError(frames_dir / rec["image"])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        labels = np.load(seg_dir / rec["image"].replace(".jpg", "_seg.npy"))
        regions = make_regions(labels)

        if prev_gray is None:
            for name, region in regions.items():
                pts = init_points(gray, region, max_points)
                tracks[name] = pts
                initial[name] = pts.reshape(-1, 2).copy()
        else:
            for name, pts in list(tracks.items()):
                if len(pts) > 0:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev_gray,
                        gray,
                        pts,
                        None,
                        winSize=(31, 31),
                        maxLevel=4,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                    )
                    good = st.reshape(-1).astype(bool) if st is not None else np.zeros(len(pts), dtype=bool)
                    cur = nxt[good].reshape(-1, 2).astype(np.float32) if nxt is not None else np.empty((0, 2), np.float32)
                    init = initial[name][good]
                    if len(cur):
                        inside = sample_mask(regions[name], cur)
                        cur = cur[inside]
                        init = init[inside]
                    tracks[name] = cur.reshape(-1, 1, 2)
                    initial[name] = init
                if sample_i % refresh_interval == 0 or len(tracks[name]) < max(25, max_points // 8):
                    add = init_points(gray, regions[name], max_points)
                    existing = tracks.get(name, np.empty((0, 1, 2), np.float32)).reshape(-1, 2)
                    add_xy = add.reshape(-1, 2)
                    if len(existing) and len(add_xy):
                        add_xy = add_xy[min_distance_filter(add_xy, existing, 8.0)]
                    room = max(0, max_points - len(existing))
                    if room and len(add_xy):
                        add_xy = add_xy[:room]
                        tracks[name] = np.concatenate([existing, add_xy], axis=0).reshape(-1, 1, 2).astype(np.float32)
                        initial[name] = np.concatenate([initial[name], add_xy], axis=0).astype(np.float32)

        row = {"sample": sample_i, "video_frame": int(rec["video_frame"]), "time_s": float(rec["time_s"])}
        for name in sorted(regions):
            cur = tracks.get(name, np.empty((0, 1, 2), np.float32)).reshape(-1, 2)
            init = initial.get(name, np.empty((0, 2), np.float32))
            delta = cur - init if len(cur) else np.empty((0, 2))
            row[f"{name}_area_px"] = int(regions[name].sum())
            row[f"{name}_valid_points"] = int(len(cur))
            row[f"{name}_klt_dx_px"] = float(np.nanmedian(delta[:, 0])) if len(delta) else np.nan
            row[f"{name}_klt_dy_px"] = float(np.nanmedian(delta[:, 1])) if len(delta) else np.nan
        rows.append(row)

        if sample_i in [0, 10, 40, 80, 130, 170]:
            debug.append((sample_i, frame.copy(), labels.copy(), {k: v.reshape(-1, 2).copy() for k, v in tracks.items()}))
        prev_gray = gray
    return pd.DataFrame(rows), debug


def make_regions(labels: np.ndarray) -> dict[str, np.ndarray]:
    regions = {}
    kernel = np.ones((5, 5), np.uint8)
    for name, ids in REGION_LABELS.items():
        mask = np.isin(labels, list(ids))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        regions[name] = mask
    return regions


def init_points(gray: np.ndarray, mask: np.ndarray, max_points: int) -> np.ndarray:
    if not mask.any():
        return np.empty((0, 1, 2), dtype=np.float32)
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_points,
        qualityLevel=0.003,
        minDistance=7,
        blockSize=7,
        mask=(mask.astype(np.uint8) * 255),
    )
    return pts.astype(np.float32) if pts is not None else np.empty((0, 1, 2), dtype=np.float32)


def sample_mask(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    xy = np.rint(pts).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = np.zeros(len(pts), dtype=bool)
    keep[inside] = mask[xy[inside, 1], xy[inside, 0]]
    return keep


def min_distance_filter(candidates: np.ndarray, existing: np.ndarray, min_dist: float) -> np.ndarray:
    keep = np.ones(len(candidates), dtype=bool)
    for i, pt in enumerate(candidates):
        if np.min(np.sum((existing - pt) ** 2, axis=1)) < min_dist**2:
            keep[i] = False
    return keep


def compare_with_lag(df: pd.DataFrame, vicon: pd.DataFrame) -> dict:
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    t = df["time_s"].to_numpy()
    out = {}
    keys = []
    for region in sorted(REGION_LABELS):
        keys.extend([f"{region}_klt_dx_px", f"{region}_klt_dy_px", f"{region}_area_px"])
    for key in keys:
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
    best_keys = sorted(metrics, key=lambda k: metrics[k]["corr"], reverse=True)[:5]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    axes[0].plot(vt, vy, color="k", lw=1.0, label="VICON chest-grid PC1")
    for key in best_keys[:4]:
        m = metrics[key]
        y = detrend_norm(df[key].to_numpy())
        axes[0].plot(df["time_s"] + m["lag_s"], m["sign"] * y, lw=0.9, label=f"{key} corr={m['corr']:.2f}, lag={m['lag_s']:.2f}s")
    axes[0].set_title("Sapiens-mask monocular breathing traces against VICON reference")
    axes[0].set_ylabel("normalized")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    for key in ["sapiens_torso_core_valid_points", "sapiens_upper_body_valid_points", "sapiens_body_all_valid_points"]:
        axes[1].plot(df["time_s"], df[key], label=key.replace("_valid_points", ""))
    axes[1].set_ylabel("valid KLT points")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    keys = list(metrics.keys())
    axes[2].bar(np.arange(len(keys)), [metrics[k]["corr"] for k in keys])
    axes[2].set_xticks(np.arange(len(keys)))
    axes[2].set_xticklabels(keys, rotation=25, ha="right", fontsize=8)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("best lagged corr")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_xlabel("video time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_debug(debug, path: Path) -> None:
    panels = []
    colors = {
        "sapiens_torso_core": (0, 255, 0),
        "sapiens_upper_body": (0, 180, 255),
        "sapiens_body_all": (255, 180, 0),
    }
    for idx, frame, labels, pts_by_region in debug:
        draw = frame.copy()
        torso = np.isin(labels, list(REGION_LABELS["sapiens_torso_core"]))
        upper = np.isin(labels, list(REGION_LABELS["sapiens_upper_body"]))
        overlay = draw.copy()
        overlay[upper] = (0.65 * overlay[upper] + 0.35 * np.array([0, 180, 255])).astype(np.uint8)
        overlay[torso] = (0.55 * overlay[torso] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        draw = cv2.addWeighted(overlay, 0.75, draw, 0.25, 0)
        for name, pts in pts_by_region.items():
            color = colors.get(name, (255, 255, 255))
            for x, y in pts[:160]:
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
