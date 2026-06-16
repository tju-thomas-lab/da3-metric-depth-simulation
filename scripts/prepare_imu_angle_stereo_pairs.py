#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare rotating-camera stereo pairs selected by IMU-derived angle separation.")
    parser.add_argument("--video", type=Path, default=Path("David_face_T5.mp4"))
    parser.add_argument("--angle-csv", type=Path, default=Path("outputs/gpmf/G_camera_1_David_face_T5_imu_angle_estimate.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/foundation_stereo_imu_angle_pairs_T5"))
    parser.add_argument("--angle-separations-deg", type=float, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--signs", type=int, nargs="+", default=[1, -1], help="Signed angle directions to test.")
    parser.add_argument("--min-dt-s", type=float, default=0.35)
    parser.add_argument("--max-dt-s", type=float, default=12.0)
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--max-pairs", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    angle = pd.read_csv(args.angle_csv).sort_values("t_clip_s")
    angle = angle[["t_clip_s", "relative_angle_deg"]].drop_duplicates("t_clip_s")
    fps = _video_fps(args.video)
    angle = _sample_video_frames(angle, fps)

    specs = _select_pair_specs(
        angle,
        separations=args.angle_separations_deg,
        signs=args.signs,
        min_dt=args.min_dt_s,
        max_dt=args.max_dt_s,
        max_pairs=args.max_pairs,
    )
    rows = []
    for spec in specs:
        pair_dir = args.out / spec["name"]
        pair_dir.mkdir(parents=True, exist_ok=True)
        left, right = _read_pair_frames(args.video, spec["left_time_s"], spec["right_time_s"], args.frame_width)
        row = _rectify_uncalibrated(left, right, pair_dir)
        _write_dummy_intrinsic(pair_dir / "K.txt", left.shape[1], left.shape[0])
        rows.append(
            {
                **spec,
                **row,
                "left_file": str(pair_dir / "left.png"),
                "right_file": str(pair_dir / "right.png"),
                "intrinsic_file": str(pair_dir / "K.txt"),
                "valid_mask_pixels": 1,
                "metric_ready": False,
            }
        )

    summary = {
        "video": str(args.video),
        "angle_csv": str(args.angle_csv),
        "note": (
            "Pairs are selected by bias-corrected relative GoPro IMU angle. "
            "Rectification is OpenCV uncalibrated rectification, so FoundationStereo output is qualitative disparity only."
        ),
        "frame_width": args.frame_width,
        "pairs": rows,
    }
    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(args.out, rows)
    _plot_pair_selection(args.out / "imu_angle_pair_selection.png", angle, rows)
    print(json.dumps(summary, indent=2))


def _video_fps(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    cap.release()
    return float(fps)


def _sample_video_frames(angle: pd.DataFrame, fps: float) -> pd.DataFrame:
    max_t = float(angle["t_clip_s"].max())
    frame_ids = np.arange(0, int(np.floor(max_t * fps)) + 1)
    frame_t = frame_ids / fps
    frame_angle = np.interp(frame_t, angle["t_clip_s"], angle["relative_angle_deg"])
    return pd.DataFrame({"frame_id": frame_ids, "t_clip_s": frame_t, "relative_angle_deg": frame_angle})


def _select_pair_specs(
    frame_angle: pd.DataFrame,
    separations: list[float],
    signs: list[int],
    min_dt: float,
    max_dt: float,
    max_pairs: int,
) -> list[dict]:
    t = frame_angle["t_clip_s"].to_numpy()
    a = frame_angle["relative_angle_deg"].to_numpy()
    f = frame_angle["frame_id"].to_numpy()
    specs: list[dict] = []
    for sep in separations:
        for sign in signs:
            target = sign * sep
            best = None
            for i in range(0, len(t), 3):
                j0 = np.searchsorted(t, t[i] + min_dt)
                j1 = np.searchsorted(t, t[i] + max_dt)
                if j1 <= j0:
                    continue
                deltas = a[j0:j1] - a[i]
                k = int(np.argmin(np.abs(deltas - target)))
                j = j0 + k
                err = float(abs((a[j] - a[i]) - target))
                # Prefer accurate angle separation, then shorter time separation.
                score = err + 0.01 * float(t[j] - t[i])
                if best is None or score < best["score"]:
                    best = {
                        "score": score,
                        "target_delta_angle_deg": target,
                        "actual_delta_angle_deg": float(a[j] - a[i]),
                        "angle_error_deg": err,
                        "left_frame": int(f[i]),
                        "right_frame": int(f[j]),
                        "left_time_s": float(t[i]),
                        "right_time_s": float(t[j]),
                        "left_angle_deg": float(a[i]),
                        "right_angle_deg": float(a[j]),
                        "dt_s": float(t[j] - t[i]),
                    }
            if best is not None:
                name = (
                    f"imu_delta_{target:+06.1f}deg_"
                    f"f{best['left_frame']:04d}_f{best['right_frame']:04d}"
                )
                name = name.replace("+", "p").replace("-", "m").replace(".", "p")
                best["name"] = name
                specs.append(best)
    specs = sorted(specs, key=lambda r: (r["angle_error_deg"], abs(r["target_delta_angle_deg"]), r["dt_s"]))
    return specs[:max_pairs]


def _read_pair_frames(video: Path, t0: float, t1: float, width: int) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    frames = []
    for t in [t0, t1]:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame at {t:.3f}s from {video}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if width and rgb.shape[1] != width:
            scale = width / float(rgb.shape[1])
            rgb = cv2.resize(rgb, (width, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    cap.release()
    return frames[0], frames[1]


def _rectify_uncalibrated(left: np.ndarray, right: np.ndarray, pair_dir: Path) -> dict:
    gray_l = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=10000)
    kp1, des1 = sift.detectAndCompute(gray_l, None)
    kp2, des2 = sift.detectAndCompute(gray_r, None)
    if des1 is None or des2 is None:
        raise RuntimeError("No SIFT descriptors found.")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    if len(good) < 12:
        raise RuntimeError(f"Too few feature matches: {len(good)}")
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    fmat, inliers = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.999)
    if fmat is None or inliers is None:
        raise RuntimeError("Could not estimate fundamental matrix.")
    inliers = inliers.ravel().astype(bool)
    h, w = gray_l.shape
    ok, h1, h2 = cv2.stereoRectifyUncalibrated(pts1[inliers], pts2[inliers], fmat, imgSize=(w, h))
    if not ok:
        raise RuntimeError("stereoRectifyUncalibrated failed.")
    left_rect = cv2.warpPerspective(left, h1, (w, h))
    right_rect = cv2.warpPerspective(right, h2, (w, h))
    Image.fromarray(left).save(pair_dir / "left_source.png")
    Image.fromarray(right).save(pair_dir / "right_source.png")
    Image.fromarray(left_rect).save(pair_dir / "left.png")
    Image.fromarray(right_rect).save(pair_dir / "right.png")
    _debug_panel(pair_dir, left, right, left_rect, right_rect)
    return {
        "pair_dir": str(pair_dir),
        "keypoints_left": len(kp1),
        "keypoints_right": len(kp2),
        "ratio_matches": len(good),
        "fundamental_inliers": int(inliers.sum()),
    }


def _write_dummy_intrinsic(path: Path, w: int, h: int) -> None:
    # Only used if point-cloud/depth export is enabled. For the current real
    # rotating-camera pairs this is a placeholder because intrinsics/baseline
    # have not been calibrated yet.
    f = 0.9 * w
    k = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    path.write_text(" ".join(f"{v:.8f}" for v in k.reshape(-1)) + "\n0.10000000\n")


def _debug_panel(pair_dir: Path, left: np.ndarray, right: np.ndarray, left_rect: np.ndarray, right_rect: np.ndarray) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), dpi=130)
    for ax, img, title in [
        (axs[0, 0], left, "Source left"),
        (axs[0, 1], right, "Source right"),
        (axs[1, 0], left_rect, "IMU-selected rectified left"),
        (axs[1, 1], right_rect, "IMU-selected rectified right"),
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


def _plot_pair_selection(path: Path, frame_angle: pd.DataFrame, rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frame_angle["t_clip_s"], frame_angle["relative_angle_deg"], color="#156082", lw=1.0)
    for row in rows:
        ax.plot([row["left_time_s"], row["right_time_s"]], [row["left_angle_deg"], row["right_angle_deg"]], marker="o", lw=1.2, label=f"{row['actual_delta_angle_deg']:+.1f} deg")
    ax.set_xlabel("clip time (s)")
    ax.set_ylabel("relative IMU angle (deg)")
    ax.set_title("Stereo pairs selected by IMU angle separation")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
