#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_monocular_breathing_roi_trace import detrend_norm
from run_monocular_breathing_sapiens_trace import REGION_LABELS


TORso_LABELS = REGION_LABELS["sapiens_torso_core"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synchronize DB video to VICON from visible torso marker motion.")
    parser.add_argument("--sapiens-out", type=Path, required=True, help="Output folder from run_monocular_breathing_sapiens_trace.py")
    parser.add_argument("--vicon-window", type=Path, default=Path("outputs/breathing_trial/vicon/clin_db_vicon_breathing_reference_video_window.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-markers", type=int, default=16)
    parser.add_argument("--search-lag-s", type=float, default=4.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(args.sapiens_out / "sampled_frames.csv")
    marker_df, debug = detect_and_track_markers(args.sapiens_out, frames, args.max_markers)
    marker_df.to_csv(args.out / "torso_marker_trace.csv", index=False)

    vicon = pd.read_csv(args.vicon_window)
    marker_metrics = compare_marker_lags(marker_df, vicon, args.search_lag_s)
    best_key, best_metric = max(marker_metrics.items(), key=lambda item: item[1]["corr"])
    sapiens = pd.read_csv(args.sapiens_out / "sapiens_trace.csv")
    sapiens_metrics = compare_sapiens_with_marker_sync(sapiens, vicon, fixed_lag_s=best_metric["lag_s"], search_lag_s=args.search_lag_s)

    synced_vicon = vicon.copy()
    synced_vicon["video_time_s_marker_synced"] = synced_vicon["video_time_s"] - best_metric["lag_s"]
    synced_vicon.to_csv(args.out / "vicon_window_marker_synced.csv", index=False)

    summary = {
        "sapiens_out": str(args.sapiens_out),
        "vicon_window": str(args.vicon_window),
        "torso_marker_labels": sorted(TORso_LABELS),
        "detected_markers_initial": int(marker_df.attrs.get("detected_markers_initial", 0)),
        "visible_marker_tracks_used": int(marker_df["marker_valid_count"].max()) if len(marker_df) else 0,
        "marker_metrics": marker_metrics,
        "selected_sync_signal": best_key,
        "selected_lag_s": best_metric["lag_s"],
        "selected_corr": best_metric["corr"],
        "estimated_vicon_start_frame_delta": best_metric["lag_s"] * 100.0,
        "interpretation": (
            "The selected lag uses the same convention as earlier plots: video signal at time t is compared with VICON at t + lag. "
            "To build a corrected VICON video-time axis, use video_time_s_marker_synced = video_time_s - lag."
        ),
        "sapiens_metrics_at_marker_sync": sapiens_metrics,
    }
    (args.out / "marker_sync_summary.json").write_text(json.dumps(summary, indent=2))
    plot_sync(marker_df, vicon, marker_metrics, best_key, sapiens, sapiens_metrics, args.out / "marker_sync_and_sapiens_comparison.png")
    save_debug(debug, args.out / "torso_marker_debug_frames.jpg")
    print(json.dumps(summary, indent=2))


def detect_and_track_markers(sapiens_out: Path, frames: pd.DataFrame, max_markers: int):
    frame0 = cv2.imread(str(sapiens_out / "frames" / frames.iloc[0]["image"]))
    labels0 = np.load(sapiens_out / "sapiens_seg" / frames.iloc[0]["image"].replace(".jpg", "_seg.npy"))
    mask0 = torso_mask(labels0)
    candidates = detect_marker_candidates(frame0, mask0)
    candidates = merge_candidates(candidates, min_dist=7.0)
    candidates = rank_grid_candidates(candidates, max_markers=max_markers)
    pts = np.asarray([[c["x"], c["y"]] for c in candidates], dtype=np.float32).reshape(-1, 1, 2)
    initial = pts.reshape(-1, 2).copy()

    rows = []
    debug = []
    prev_gray = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    for row_i, rec in frames.iterrows():
        frame = cv2.imread(str(sapiens_out / "frames" / rec["image"]))
        labels = np.load(sapiens_out / "sapiens_seg" / rec["image"].replace(".jpg", "_seg.npy"))
        mask = torso_mask(labels)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if row_i > 0 and len(pts):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                gray,
                pts,
                None,
                winSize=(25, 25),
                maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            good = st.reshape(-1).astype(bool) if st is not None else np.zeros(len(pts), dtype=bool)
            cur = nxt[good].reshape(-1, 2).astype(np.float32) if nxt is not None else np.empty((0, 2), np.float32)
            init = initial[good]
            if len(cur):
                inside = sample_mask(mask, cur)
                cur = cur[inside]
                init = init[inside]
            pts = cur.reshape(-1, 1, 2)
            initial = init
        cur = pts.reshape(-1, 2)
        disp = cur - initial if len(cur) else np.empty((0, 2), dtype=np.float32)
        out = {
            "sample": int(rec["sample"]),
            "video_frame": int(rec["video_frame"]),
            "time_s": float(rec["time_s"]),
            "marker_valid_count": int(len(cur)),
            "marker_median_x_px": float(np.nanmedian(cur[:, 0])) if len(cur) else np.nan,
            "marker_median_y_px": float(np.nanmedian(cur[:, 1])) if len(cur) else np.nan,
            "marker_median_dx_px": float(np.nanmedian(disp[:, 0])) if len(disp) else np.nan,
            "marker_median_dy_px": float(np.nanmedian(disp[:, 1])) if len(disp) else np.nan,
        }
        if len(disp) >= 3:
            flat = disp.reshape(1, -1)
            out["marker_grid_norm_px"] = float(np.sqrt(np.nanmean(disp[:, 0] ** 2 + disp[:, 1] ** 2)))
        else:
            out["marker_grid_norm_px"] = np.nan
        rows.append(out)
        if int(rec["sample"]) in [0, 10, 40, 80, 130, 170]:
            debug.append((int(rec["sample"]), frame.copy(), mask.copy(), cur.copy()))
        prev_gray = gray

    df = pd.DataFrame(rows)
    df.attrs["detected_markers_initial"] = len(candidates)
    add_marker_pc1(df)
    return df, debug


def torso_mask(labels: np.ndarray) -> np.ndarray:
    mask = np.isin(labels, list(TORso_LABELS))
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)


def detect_marker_candidates(frame: np.ndarray, mask: np.ndarray) -> list[dict]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for kind, op in [("bright", cv2.MORPH_TOPHAT), ("dark", cv2.MORPH_BLACKHAT)]:
        response = cv2.morphologyEx(gray, op, kernel)
        response[~mask] = 0
        vals = response[response > 0]
        if len(vals) == 0:
            continue
        threshold = max(6.0, float(np.percentile(vals, 97.5)))
        binary = (response >= threshold).astype(np.uint8) * 255
        num, _, stats, cents = cv2.connectedComponentsWithStats(binary)
        for i in range(1, num):
            x, y, w, h, area = stats[i]
            if not (4 <= area <= 160 and 2 <= w <= 16 and 2 <= h <= 16):
                continue
            aspect = w / max(h, 1)
            if not (0.25 <= aspect <= 4.0):
                continue
            cx, cy = cents[i]
            candidates.append({"x": float(cx), "y": float(cy), "score": float(response[int(round(cy)), int(round(cx))]), "kind": kind})
    return candidates


def merge_candidates(candidates: list[dict], min_dist: float) -> list[dict]:
    merged = []
    for cand in sorted(candidates, key=lambda c: c["score"], reverse=True):
        if all((cand["x"] - old["x"]) ** 2 + (cand["y"] - old["y"]) ** 2 >= min_dist**2 for old in merged):
            merged.append(cand)
    return merged


def rank_grid_candidates(candidates: list[dict], max_markers: int) -> list[dict]:
    if len(candidates) <= max_markers:
        return candidates
    xy = np.asarray([[c["x"], c["y"]] for c in candidates], dtype=np.float64)
    center = np.median(xy, axis=0)
    dist = np.sqrt(np.sum((xy - center) ** 2, axis=1))
    scores = np.asarray([c["score"] for c in candidates], dtype=np.float64)
    rank = scores / max(scores.max(), 1e-9) - 0.15 * dist / max(dist.max(), 1e-9)
    keep = np.argsort(rank)[-max_markers:]
    return [candidates[i] for i in sorted(keep)]


def sample_mask(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    xy = np.rint(pts).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = np.zeros(len(pts), dtype=bool)
    keep[inside] = mask[xy[inside, 1], xy[inside, 0]]
    return keep


def add_marker_pc1(df: pd.DataFrame) -> None:
    keys = ["marker_median_dx_px", "marker_median_dy_px", "marker_median_x_px", "marker_median_y_px"]
    x = df[keys].to_numpy(dtype=np.float64)
    good = np.isfinite(x).all(axis=1)
    pc = np.full(len(df), np.nan)
    if good.sum() >= 4:
        z = x[good]
        z -= z.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(z, full_matrices=False)
        pc[good] = z @ vh[0]
    df["marker_motion_pc1_px_like"] = pc


def compare_marker_lags(df: pd.DataFrame, vicon: pd.DataFrame, search_lag_s: float) -> dict:
    keys = ["marker_median_dx_px", "marker_median_dy_px", "marker_grid_norm_px", "marker_motion_pc1_px_like"]
    return compare_keys_with_lags(df, vicon, keys, search_lag_s)


def compare_keys_with_lags(df: pd.DataFrame, vicon: pd.DataFrame, keys: list[str], search_lag_s: float) -> dict:
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    t = df["time_s"].to_numpy()
    out = {}
    for key in keys:
        y = detrend_norm(df[key].to_numpy())
        best = {"corr": -np.inf, "lag_s": 0.0, "sign": 1}
        for lag in np.linspace(-search_lag_s, search_lag_s, int(search_lag_s * 40) * 2 + 1):
            ref = np.interp(t + lag, vt, vy)
            for sign in [1, -1]:
                corr = float(np.corrcoef(sign * y, ref)[0, 1])
                if np.isfinite(corr) and corr > best["corr"]:
                    best = {"corr": corr, "lag_s": float(lag), "sign": sign}
        out[key] = best
    return out


def compare_sapiens_with_marker_sync(sapiens: pd.DataFrame, vicon: pd.DataFrame, fixed_lag_s: float, search_lag_s: float) -> dict:
    keys = [
        "sapiens_torso_core_klt_dx_px",
        "sapiens_torso_core_klt_dy_px",
        "sapiens_torso_core_area_px",
        "sapiens_upper_body_klt_dx_px",
        "sapiens_upper_body_klt_dy_px",
        "sapiens_upper_body_area_px",
    ]
    free = compare_keys_with_lags(sapiens, vicon, keys, search_lag_s)
    fixed = {}
    zero = {}
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    t = sapiens["time_s"].to_numpy()
    for key in keys:
        y = detrend_norm(sapiens[key].to_numpy())
        fixed[key] = best_corr_at_lag(y, t, vt, vy, fixed_lag_s)
        zero[key] = best_corr_at_lag(y, t, vt, vy, 0.0)
    return {key: {"zero_lag": zero[key], "marker_sync": fixed[key], "free_lag_upper_bound": free[key]} for key in keys}


def best_corr_at_lag(y: np.ndarray, t: np.ndarray, vt: np.ndarray, vy: np.ndarray, lag: float) -> dict:
    ref = np.interp(t + lag, vt, vy)
    vals = []
    for sign in [1, -1]:
        corr = float(np.corrcoef(sign * y, ref)[0, 1])
        vals.append((corr, sign))
    corr, sign = max(vals, key=lambda x: x[0] if np.isfinite(x[0]) else -np.inf)
    return {"corr": corr, "lag_s": float(lag), "sign": int(sign)}


def plot_sync(marker_df, vicon, marker_metrics, best_key, sapiens, sapiens_metrics, path: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=False)
    vt = vicon["video_time_s"].to_numpy()
    vy = detrend_norm(vicon["breathing_pc1_mm_like"].to_numpy())
    best = marker_metrics[best_key]
    axes[0].plot(vt, vy, color="k", lw=1.0, label="VICON chest-grid PC1")
    for key, metric in sorted(marker_metrics.items(), key=lambda item: item[1]["corr"], reverse=True):
        y = detrend_norm(marker_df[key].to_numpy())
        axes[0].plot(marker_df["time_s"] + metric["lag_s"], metric["sign"] * y, lw=0.9, label=f"{key} corr={metric['corr']:.2f}, lag={metric['lag_s']:.2f}s")
    axes[0].set_title("Video/VICON synchronization from detected torso marker-grid motion")
    axes[0].set_ylabel("normalized")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(marker_df["time_s"], marker_df["marker_valid_count"], lw=1.0)
    axes[1].set_title("Visible tracked torso markers")
    axes[1].set_ylabel("count")
    axes[1].grid(alpha=0.25)

    top_sapiens = sorted(sapiens_metrics, key=lambda k: sapiens_metrics[k]["marker_sync"]["corr"], reverse=True)[:4]
    axes[2].plot(vt, vy, color="k", lw=1.0, label="VICON current metadata time")
    for key in top_sapiens:
        m = sapiens_metrics[key]["marker_sync"]
        y = detrend_norm(sapiens[key].to_numpy())
        axes[2].plot(sapiens["time_s"] + best["lag_s"], m["sign"] * y, lw=0.9, label=f"{key} marker-sync corr={m['corr']:.2f}")
    axes[2].set_title(f"Sapiens traces using marker-derived lag from {best_key}: {best['lag_s']:.2f}s")
    axes[2].set_ylabel("normalized")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    keys = list(sapiens_metrics.keys())
    x = np.arange(len(keys))
    axes[3].bar(x - 0.25, [sapiens_metrics[k]["zero_lag"]["corr"] for k in keys], width=0.25, label="metadata zero lag")
    axes[3].bar(x, [sapiens_metrics[k]["marker_sync"]["corr"] for k in keys], width=0.25, label="marker-synced")
    axes[3].bar(x + 0.25, [sapiens_metrics[k]["free_lag_upper_bound"]["corr"] for k in keys], width=0.25, label="free-lag upper bound")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(keys, rotation=25, ha="right", fontsize=8)
    axes[3].set_ylim(0, 1)
    axes[3].set_ylabel("corr vs VICON")
    axes[3].grid(axis="y", alpha=0.25)
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_debug(debug, path: Path) -> None:
    panels = []
    for idx, frame, mask, pts in debug:
        draw = frame.copy()
        overlay = draw.copy()
        overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
        draw = cv2.addWeighted(overlay, 0.65, draw, 0.35, 0)
        for n, (x, y) in enumerate(pts):
            cv2.circle(draw, (int(x), int(y)), 5, (0, 0, 255), 1)
            cv2.putText(draw, str(n + 1), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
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
