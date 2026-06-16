#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FoundationStereo metric depth against simulated rectified GT.")
    parser.add_argument("--pairs-dir", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True, help="Root containing one output subdir per pair with depth_meter.npy.")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    rows = []
    for pair in meta["pairs"]:
        pair_dir = Path(pair["pair_dir"])
        pred_depth_path = args.pred_root / pair["name"] / "depth_meter.npy"
        if not pred_depth_path.exists():
            rows.append({"name": pair["name"], "status": "missing_prediction", "pred_depth_path": str(pred_depth_path)})
            continue
        gt = np.load(pair_dir / "gt_left_rect_depth_m.npy")
        pred = np.load(pred_depth_path)
        mask = np.asarray(Image.open(pair_dir / "gt_left_rect_mask.png").convert("L")) > 0
        if pred.shape != gt.shape:
            pred = _resize_nearest(pred, gt.shape)
        valid = mask & np.isfinite(gt) & np.isfinite(pred) & (gt > 0) & (pred > 0)
        err_mm = (pred - gt) * 1000.0
        row = {
            "name": pair["name"],
            "status": "ok",
            "left_angle_deg": pair["left_angle_deg"],
            "right_angle_deg": pair["right_angle_deg"],
            "baseline_m": pair["baseline_m"],
            "valid_pixels": int(valid.sum()),
            "depth_mae_mm": float(np.mean(np.abs(err_mm[valid]))),
            "depth_rmse_mm": float(np.sqrt(np.mean(err_mm[valid] ** 2))),
            "depth_median_error_mm": float(np.median(err_mm[valid])),
            "depth_p95_abs_error_mm": float(np.percentile(np.abs(err_mm[valid]), 95)),
        }
        rows.append(row)
        _save_error_vis(args.out / f"{pair['name']}_depth_error.png", err_mm, valid, row["depth_mae_mm"])
    summary = {
        "pairs_dir": str(args.pairs_dir),
        "pred_root": str(args.pred_root),
        "rows": rows,
    }
    (args.out / "foundation_stereo_depth_eval.json").write_text(json.dumps(summary, indent=2))
    _plot_summary([r for r in rows if r["status"] == "ok"], args.out / "foundation_stereo_depth_error_summary.png")
    print(json.dumps(summary, indent=2))


def _resize_nearest(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(arr.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def _save_error_vis(path: Path, err_mm: np.ndarray, mask: np.ndarray, mae: float) -> None:
    visible = np.where(mask, err_mm, np.nan)
    vmax = np.nanpercentile(np.abs(visible), 99)
    vmax = max(float(vmax), 1.0)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    im = ax.imshow(visible, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_title(f"Depth error (mm), MAE {mae:.1f} mm")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_summary(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    labels = [f"{r['left_angle_deg']:.0f}-{r['right_angle_deg']:.0f}" for r in rows]
    x = np.arange(len(rows))
    mae = [r["depth_mae_mm"] for r in rows]
    p95 = [r["depth_p95_abs_error_mm"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 4.5), dpi=150)
    ax.bar(x - 0.18, mae, 0.36, label="MAE")
    ax.bar(x + 0.18, p95, 0.36, label="P95 abs")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Stereo pair angles (deg)")
    ax.set_ylabel("Masked cube depth error (mm)")
    ax.set_title("FoundationStereo depth error on rectified simulated pairs")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
