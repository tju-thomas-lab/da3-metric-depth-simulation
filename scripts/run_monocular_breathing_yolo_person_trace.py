#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from run_monocular_breathing_roi_trace import detrend_norm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monocular breathing trace from detector-derived person masks.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/Breathing/Trial/MMC17/DB/MMC17_DB_T6.mov"))
    parser.add_argument("--vicon-window", type=Path, default=Path("outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/breathing_trial/monocular_yolo_person_T6"))
    parser.add_argument("--model", type=Path, default=Path("yolo11n-seg.pt"))
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-points", type=int, default=350)
    parser.add_argument("--refresh-interval", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))
    df, debug, actual_fps = run_trace(
        video=args.video,
        model=model,
        device=device,
        max_width=args.max_width,
        sample_fps=args.sample_fps,
        imgsz=args.imgsz,
        conf=args.conf,
        max_points=args.max_points,
        refresh_interval=args.refresh_interval,
        max_seconds=args.max_seconds,
    )
    df.to_csv(args.out / "person_mask_trace.csv", index=False)

    vicon = pd.read_csv(args.vicon_window)
    metrics = compare_with_lag(df, vicon)
    summary = {
        "video": str(args.video),
        "model": str(args.model),
        "detector": "Ultralytics YOLO person instance segmentation, COCO class 0",
        "device": str(device),
        "sample_fps_requested": args.sample_fps,
        "sample_fps_actual": actual_fps,
        "max_points": args.max_points,
        "refresh_interval_samples": args.refresh_interval,
        "metrics": metrics,
        "method": (
            "Largest/most-central person mask is segmented in each sampled frame. "
            "Shi-Tomasi points are initialized only inside eroded person-mask regions "
            "and tracked by pyramidal Lucas-Kanade optical flow. Signals are median "
            "feature displacement in detector-derived person regions, then compared "
            "with the VICON chest-grid PCA breathing trace over a lag search."
        ),
        "note": "This replaces the rejected fixed image ROI baseline. It is still not Sapiens body parsing; it is a detector-mask minimum viable segmentation.",
    }
    (args.out / "person_mask_summary.json").write_text(json.dumps(summary, indent=2))
    plot(df, vicon, metrics, args.out / "person_mask_vs_vicon.png")
    save_debug(debug, args.out / "person_mask_debug_frames.jpg")
    print(json.dumps(summary, indent=2))


def run_trace(
    video: Path,
    model: YOLO,
    device,
    max_width: int,
    sample_fps: float,
    imgsz: int,
    conf: float,
    max_points: int,
    refresh_interval: int,
    max_seconds: float | None,
):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    stride = max(1, int(round(src_fps / sample_fps)))
    actual_fps = src_fps / stride
    max_frames = int(max_seconds * src_fps) if max_seconds else None

    prev_gray = None
    tracks: dict[str, np.ndarray] = {}
    initial: dict[str, np.ndarray] = {}
    rows = []
    debug = []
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
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        mask, bbox, det_conf = person_mask(model, frame, imgsz=imgsz, conf=conf, device=device)
        regions = person_regions(mask, bbox)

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
                    if name in regions and len(cur):
                        inside = sample_mask(regions[name], cur)
                        cur = cur[inside]
                        init = init[inside]
                    tracks[name] = cur.reshape(-1, 1, 2)
                    initial[name] = init

                if sample_i % refresh_interval == 0 or len(tracks[name]) < max(25, max_points // 8):
                    add = init_points(gray, regions.get(name, np.zeros_like(gray, dtype=bool)), max_points)
                    if len(add):
                        existing = tracks.get(name, np.empty((0, 1, 2), np.float32)).reshape(-1, 2)
                        add_xy = add.reshape(-1, 2)
                        if len(existing):
                            keep = min_distance_filter(add_xy, existing, min_dist=8.0)
                            add_xy = add_xy[keep]
                        room = max(0, max_points - len(existing))
                        if room and len(add_xy):
                            add_xy = add_xy[:room]
                            tracks[name] = np.concatenate([existing, add_xy], axis=0).reshape(-1, 1, 2).astype(np.float32)
                            initial[name] = np.concatenate([initial[name], add_xy], axis=0).astype(np.float32)

        row = {
            "sample": sample_i,
            "video_frame": frame_i,
            "time_s": frame_i / src_fps,
            "person_detected": bool(mask.any()),
            "person_conf": float(det_conf) if np.isfinite(det_conf) else np.nan,
        }
        if bbox is None:
            row.update({"person_bbox_x0": np.nan, "person_bbox_y0": np.nan, "person_bbox_x1": np.nan, "person_bbox_y1": np.nan, "person_mask_area_px": 0})
        else:
            x0, y0, x1, y1 = bbox
            row.update(
                {
                    "person_bbox_x0": float(x0),
                    "person_bbox_y0": float(y0),
                    "person_bbox_x1": float(x1),
                    "person_bbox_y1": float(y1),
                    "person_mask_area_px": int(mask.sum()),
                    "person_bbox_cx_px": float(0.5 * (x0 + x1)),
                    "person_bbox_cy_px": float(0.5 * (y0 + y1)),
                }
            )
        for name in sorted(regions):
            cur = tracks.get(name, np.empty((0, 1, 2), np.float32)).reshape(-1, 2)
            init = initial.get(name, np.empty((0, 2), np.float32))
            if len(cur) == 0:
                dx = dy = np.nan
            else:
                delta = cur - init
                dx = float(np.nanmedian(delta[:, 0]))
                dy = float(np.nanmedian(delta[:, 1]))
            row[f"{name}_klt_dx_px"] = dx
            row[f"{name}_klt_dy_px"] = dy
            row[f"{name}_valid_points"] = int(len(cur))
        rows.append(row)

        if sample_i in [0, 20, 80, 160, 260, 360, 520]:
            debug.append((sample_i, frame.copy(), mask.copy(), bbox, {k: v.reshape(-1, 2).copy() for k, v in tracks.items()}))
        prev_gray = gray
    cap.release()
    return pd.DataFrame(rows), debug, actual_fps


def person_mask(model: YOLO, frame: np.ndarray, imgsz: int, conf: float, device) -> tuple[np.ndarray, tuple[int, int, int, int] | None, float]:
    results = model.predict(frame, imgsz=imgsz, conf=conf, device=device, verbose=False)
    result = results[0]
    h, w = frame.shape[:2]
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return np.zeros((h, w), dtype=bool), None, np.nan
    masks = result.masks.data.detach().cpu().numpy()
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    frame_center = np.array([w * 0.5, h * 0.5])
    best_idx = None
    best_score = -np.inf
    for i, raw in enumerate(masks):
        if classes[i] != 0:
            continue
        m = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        area = float(m.sum())
        x0, y0, x1, y1 = boxes[i]
        center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
        center_penalty = np.linalg.norm((center - frame_center) / np.array([w, h]))
        score = area * float(confs[i]) - 0.05 * area * center_penalty
        if score > best_score:
            best_score = score
            best_idx = i
    if best_idx is None:
        return np.zeros((h, w), dtype=bool), None, np.nan
    raw = masks[best_idx]
    m = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    x0, y0, x1, y1 = boxes[best_idx]
    bbox = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
    return m, bbox, float(confs[best_idx])


def person_regions(mask: np.ndarray, bbox: tuple[int, int, int, int] | None) -> dict[str, np.ndarray]:
    if bbox is None or not mask.any():
        empty = np.zeros_like(mask, dtype=bool)
        return {"person_all": empty, "person_upper_band": empty, "person_mid_band": empty}
    h, w = mask.shape
    x0, y0, x1, y1 = bbox
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    bh = max(1, y1 - y0)
    bands = {
        "person_all": mask.copy(),
        "person_upper_band": mask & band_mask(mask.shape, x0, y0 + int(0.18 * bh), x1, y0 + int(0.62 * bh)),
        "person_mid_band": mask & band_mask(mask.shape, x0, y0 + int(0.32 * bh), x1, y0 + int(0.78 * bh)),
    }
    erode = np.ones((5, 5), np.uint8)
    return {name: cv2.erode(region.astype(np.uint8), erode, iterations=1).astype(bool) for name, region in bands.items()}


def band_mask(shape: tuple[int, int], x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    out[max(0, y0) : min(shape[0], y1), max(0, x0) : min(shape[1], x1)] = True
    return out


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
    if pts is None:
        return np.empty((0, 1, 2), dtype=np.float32)
    return pts.astype(np.float32)


def sample_mask(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    xy = np.rint(pts).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = np.zeros(len(pts), dtype=bool)
    keep[inside] = mask[xy[inside, 1], xy[inside, 0]]
    return keep


def min_distance_filter(candidates: np.ndarray, existing: np.ndarray, min_dist: float) -> np.ndarray:
    keep = np.ones(len(candidates), dtype=bool)
    if len(candidates) == 0 or len(existing) == 0:
        return keep
    for i, pt in enumerate(candidates):
        d2 = np.sum((existing - pt) ** 2, axis=1)
        if np.min(d2) < min_dist**2:
            keep[i] = False
    return keep


def compare_with_lag(df: pd.DataFrame, vicon: pd.DataFrame) -> dict:
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    t = df["time_s"].to_numpy()
    keys = []
    for region in ["person_all", "person_upper_band", "person_mid_band"]:
        keys.extend([f"{region}_klt_dx_px", f"{region}_klt_dy_px"])
    keys.extend(["person_bbox_cx_px", "person_bbox_cy_px", "person_mask_area_px"])
    out = {}
    for key in keys:
        if key not in df:
            continue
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
    axes[0].set_title("Person-mask monocular breathing traces against VICON reference")
    axes[0].set_ylabel("normalized")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    for key in ["person_all_valid_points", "person_upper_band_valid_points", "person_mid_band_valid_points"]:
        if key in df:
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
    colors = {"person_all": (0, 255, 255), "person_upper_band": (0, 180, 255), "person_mid_band": (255, 180, 0)}
    for idx, frame, mask, bbox, pts_by_region in debug:
        draw = frame.copy()
        if mask.any():
            overlay = draw.copy()
            overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([0, 255, 255])).astype(np.uint8)
            draw = cv2.addWeighted(overlay, 0.75, draw, 0.25, 0)
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            cv2.rectangle(draw, (x0, y0), (x1, y1), (0, 255, 255), 2)
        for name, pts in pts_by_region.items():
            color = colors.get(name, (255, 255, 255))
            for x, y in pts[:180]:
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
