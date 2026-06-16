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
    parser = argparse.ArgumentParser(description="Run qualitative OpenCV disparity on uncalibrated rectified real pairs.")
    parser.add_argument("--pairs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-inliers", type=int, default=80)
    parser.add_argument("--num-disparities", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    rows = []
    for pair in meta["pairs"]:
        if int(pair.get("fundamental_inliers", 0)) < args.min_inliers:
            rows.append({"name": pair["name"], "status": "skipped_low_inliers", "fundamental_inliers": pair.get("fundamental_inliers")})
            continue
        out_dir = args.out / pair["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        row = _run_pair(pair, out_dir, args.num_disparities, args.block_size)
        rows.append({"name": pair["name"], **row})
    summary = {
        "pairs_dir": str(args.pairs_dir),
        "out": str(args.out),
        "note": "Uncalibrated rectification. Disparity is qualitative, not metric depth.",
        "rows": rows,
    }
    (args.out / "opencv_real_disparity_summary.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(args.out, rows)
    print(json.dumps(summary, indent=2))


def _run_pair(pair: dict, out_dir: Path, num_disparities: int, block_size: int) -> dict:
    left = np.asarray(Image.open(pair["left_file"]).convert("L"))
    right = np.asarray(Image.open(pair["right_file"]).convert("L"))
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=int(np.ceil(num_disparities / 16) * 16),
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        uniquenessRatio=8,
        speckleWindowSize=120,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(left, right).astype(np.float32) / 16.0
    valid = disp > 0
    np.save(out_dir / "disparity_px.npy", disp)
    _save_panel(out_dir, pair, disp, valid)
    return {
        "status": "ok",
        "fundamental_inliers": pair.get("fundamental_inliers"),
        "ratio_matches": pair.get("ratio_matches"),
        "valid_disparity_pixels": int(valid.sum()),
        "disparity_file": str(out_dir / "disparity_px.npy"),
        "debug_panel": str(out_dir / "debug_panel.png"),
    }


def _save_panel(out_dir: Path, pair: dict, disp: np.ndarray, valid: np.ndarray) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), dpi=140)
    axs[0].imshow(Image.open(pair["left_file"]).convert("RGB"))
    axs[0].set_title("Rectified left")
    axs[1].imshow(Image.open(pair["right_file"]).convert("RGB"))
    axs[1].set_title("Rectified right")
    visible = np.where(valid, disp, np.nan)
    axs[2].imshow(visible, cmap="magma")
    axs[2].set_title("OpenCV disparity px")
    for ax in axs:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "debug_panel.png")
    plt.close(fig)


def _contact_sheet(out_dir: Path, rows: list[dict]) -> None:
    ok = [row for row in rows if row.get("status") == "ok"]
    if not ok:
        return
    images = [Image.open(row["debug_panel"]).convert("RGB") for row in ok]
    w, h = images[0].size
    sheet = Image.new("RGB", (w, h * len(images)), color=(24, 24, 24))
    for i, image in enumerate(images):
        sheet.paste(image, (0, i * h))
    sheet.save(out_dir / "contact_sheet_debug_panel.png")


if __name__ == "__main__":
    main()
