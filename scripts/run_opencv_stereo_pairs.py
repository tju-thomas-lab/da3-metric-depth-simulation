#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenCV SGBM on prepared rectified stereo pairs as a stereo sanity check.")
    parser.add_argument("--pairs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-disparities", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    rows = []
    for pair in meta["pairs"]:
        if pair.get("valid_mask_pixels", 0) <= 0:
            rows.append({"name": pair["name"], "status": "skipped_no_valid_gt_mask"})
            continue
        pair_dir = Path(pair["pair_dir"])
        out_dir = args.out / pair["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        row = _run_pair(pair_dir, out_dir, args.num_disparities, args.block_size)
        rows.append({"name": pair["name"], **row})
    summary = {"pairs_dir": str(args.pairs_dir), "out": str(args.out), "rows": rows}
    (args.out / "opencv_stereo_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _run_pair(pair_dir: Path, out_dir: Path, num_disparities: int, block_size: int) -> dict:
    left = np.asarray(Image.open(pair_dir / "left.png").convert("L"))
    right = np.asarray(Image.open(pair_dir / "right.png").convert("L"))
    k, baseline = _read_k(pair_dir / "K.txt")
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=int(np.ceil(num_disparities / 16) * 16),
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        uniquenessRatio=5,
        speckleWindowSize=80,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(left, right).astype(np.float32) / 16.0
    valid = disp > 0
    depth = np.full_like(disp, np.nan, dtype=np.float32)
    depth[valid] = float(k[0, 0] * baseline) / disp[valid]
    np.save(out_dir / "depth_meter.npy", depth)
    np.save(out_dir / "disparity.npy", disp)
    _save_vis(out_dir / "disparity_vis.png", disp, valid, "SGBM disparity")
    return {"status": "ok", "depth_file": str(out_dir / "depth_meter.npy"), "valid_disparity_pixels": int(valid.sum())}


def _read_k(path: Path) -> tuple[np.ndarray, float]:
    lines = path.read_text().splitlines()
    k = np.asarray([float(v) for v in lines[0].split()], dtype=np.float64).reshape(3, 3)
    baseline = float(lines[1])
    return k, baseline


def _save_vis(path: Path, arr: np.ndarray, mask: np.ndarray, title: str) -> None:
    visible = np.where(mask, arr, np.nan)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    im = ax.imshow(visible, cmap="magma")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
