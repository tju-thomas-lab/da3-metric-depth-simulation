from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image


@dataclass(frozen=True)
class DepthMetrics:
    mae_mm: float
    rmse_mm: float
    bias_mm: float
    p95_abs_mm: float
    valid_pixels: int


def load_depth_m(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    else:
        arr = np.asarray(Image.open(path))
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float64) / 1000.0
    return arr.astype(np.float64)


def compare_depths(
    gt_depth_m: np.ndarray,
    pred_depth_m: np.ndarray,
    mask: np.ndarray,
    affine_calibrate: bool = False,
) -> tuple[DepthMetrics, np.ndarray]:
    valid = mask & np.isfinite(gt_depth_m) & np.isfinite(pred_depth_m) & (pred_depth_m > 0)
    if not np.any(valid):
        raise ValueError("No valid pixels for depth comparison.")

    pred = pred_depth_m.copy()
    if affine_calibrate:
        x = pred_depth_m[valid].reshape(-1, 1)
        a = np.concatenate([x, np.ones_like(x)], axis=1)
        scale, offset = np.linalg.lstsq(a, gt_depth_m[valid], rcond=None)[0]
        pred = pred * scale + offset

    err_mm = (pred - gt_depth_m) * 1000.0
    err_valid = err_mm[valid]
    metrics = DepthMetrics(
        mae_mm=float(np.mean(np.abs(err_valid))),
        rmse_mm=float(np.sqrt(np.mean(err_valid**2))),
        bias_mm=float(np.mean(err_valid)),
        p95_abs_mm=float(np.percentile(np.abs(err_valid), 95)),
        valid_pixels=int(np.sum(valid)),
    )
    return metrics, err_mm


def resize_depth_to_shape(depth_m: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    if depth_m.shape == shape_hw:
        return depth_m
    return cv2.resize(
        depth_m.astype(np.float32),
        (shape_hw[1], shape_hw[0]),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float64)


def save_error_debug(out_path: Path, error_mm: np.ndarray, mask: np.ndarray, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    visible = np.where(mask, error_mm, np.nan)
    vmax = np.nanpercentile(np.abs(visible), 99)
    vmax = max(float(vmax), 1e-6)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    im = ax.imshow(visible, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Error (mm)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
