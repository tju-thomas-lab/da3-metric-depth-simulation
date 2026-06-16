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
    parser = argparse.ArgumentParser(description="Prepare exploratory uncalibrated rectified real rotating-camera stereo pairs.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", default=["0036,0103", "0771,0840", "1513,1577"])
    parser.add_argument("--scale", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.pairs:
        left_id, right_id = spec.split(",")
        left_path = _frame_path(args.image_dir, left_id)
        right_path = _frame_path(args.image_dir, right_id)
        name = f"real_left_{left_id}_right_{right_id}"
        pair_dir = args.out / name
        pair_dir.mkdir(parents=True, exist_ok=True)
        row = _rectify_uncalibrated(left_path, right_path, pair_dir, args.scale)
        rows.append({"name": name, "left_file_source": str(left_path), "right_file_source": str(right_path), **row})
    summary = {
        "image_dir": str(args.image_dir),
        "scale": args.scale,
        "note": "Uncalibrated rectification is qualitative only. No metric depth is possible without camera intrinsics and baseline/poses.",
        "pairs": rows,
    }
    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(args.out, rows)
    print(json.dumps(summary, indent=2))


def _frame_path(image_dir: Path, frame_id: str) -> Path:
    p = image_dir / f"frame_{int(frame_id):04d}.jpg"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def _rectify_uncalibrated(left_path: Path, right_path: Path, pair_dir: Path, scale: float) -> dict:
    left = np.asarray(Image.open(left_path).convert("RGB"))
    right = np.asarray(Image.open(right_path).convert("RGB"))
    if scale != 1.0:
        left = cv2.resize(left, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray_l = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=8000)
    kp1, des1 = sift.detectAndCompute(gray_l, None)
    kp2, des2 = sift.detectAndCompute(gray_r, None)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    fmat, inliers = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.999)
    if fmat is None or inliers is None:
        raise RuntimeError(f"Could not estimate fundamental matrix for {left_path} {right_path}")
    inliers = inliers.ravel().astype(bool)
    h, w = gray_l.shape
    ok, h1, h2 = cv2.stereoRectifyUncalibrated(pts1[inliers], pts2[inliers], fmat, imgSize=(w, h))
    if not ok:
        raise RuntimeError(f"stereoRectifyUncalibrated failed for {left_path} {right_path}")
    left_rect = cv2.warpPerspective(left, h1, (w, h))
    right_rect = cv2.warpPerspective(right, h2, (w, h))
    Image.fromarray(left_rect).save(pair_dir / "left.png")
    Image.fromarray(right_rect).save(pair_dir / "right.png")
    _debug_panel(pair_dir, left, right, left_rect, right_rect)
    return {
        "pair_dir": str(pair_dir),
        "left_file": str(pair_dir / "left.png"),
        "right_file": str(pair_dir / "right.png"),
        "keypoints_left": len(kp1),
        "keypoints_right": len(kp2),
        "ratio_matches": len(good),
        "fundamental_inliers": int(inliers.sum()),
        "metric_ready": False,
    }


def _debug_panel(pair_dir: Path, left: np.ndarray, right: np.ndarray, left_rect: np.ndarray, right_rect: np.ndarray) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), dpi=130)
    for ax, img, title in [
        (axs[0, 0], left, "Source left"),
        (axs[0, 1], right, "Source right"),
        (axs[1, 0], left_rect, "Uncalibrated rectified left"),
        (axs[1, 1], right_rect, "Uncalibrated rectified right"),
    ]:
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    for y in np.linspace(0.58, 0.92, 6):
        fig.lines.append(plt.Line2D([0.08, 0.92], [y, y], transform=fig.transFigure, color="yellow", lw=0.7, alpha=0.6))
    fig.tight_layout()
    fig.savefig(pair_dir / "debug_panel.png")
    plt.close(fig)


def _contact_sheet(out_dir: Path, rows: list[dict]) -> None:
    images = [Image.open(Path(row["pair_dir"]) / "debug_panel.png").convert("RGB") for row in rows]
    if not images:
        return
    w, h = images[0].size
    sheet = Image.new("RGB", (w, h * len(images)), color=(24, 24, 24))
    for i, img in enumerate(images):
        sheet.paste(img, (0, i * h))
    sheet.save(out_dir / "contact_sheet_debug_panel.png")


if __name__ == "__main__":
    main()
