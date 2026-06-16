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
    parser = argparse.ArgumentParser(description="Prepare rectified stereo pairs from simulated calibrated gantry views.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion-mm", type=float, default=0.0)
    parser.add_argument("--pairs", nargs="+", default=["80,95", "95,110", "110,125", "80,125"])
    parser.add_argument("--alpha", type=float, default=0.0, help="OpenCV stereoRectify alpha. 0 crops invalid regions; 1 keeps all pixels.")
    parser.add_argument("--rotate-vertical", action="store_true", help="Rotate vertical stereo rectifications into horizontal pairs for FoundationStereo.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    frames = [f for f in meta["frames"] if abs(float(f["motion_mm"]) - args.motion_mm) < 1e-6]
    by_angle = {round(float(f["angle_deg"]), 6): f for f in frames}
    width = int(meta["intrinsics"]["width"])
    height = int(meta["intrinsics"]["height"])
    k = np.asarray(meta["intrinsics"]["matrix"], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    rows = []
    for pair_spec in args.pairs:
        left_angle, right_angle = [float(v) for v in pair_spec.split(",")]
        left = _get_by_angle(by_angle, left_angle)
        right = _get_by_angle(by_angle, right_angle)
        pair_name = f"motion_{args.motion_mm:+07.2f}mm_left_{left_angle:06.2f}_right_{right_angle:06.2f}".replace("+", "p").replace("-", "m").replace(".", "p")
        pair_dir = args.out / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)
        result = _rectify_pair(args.sequence_dir, pair_dir, left, right, k, dist, width, height, args.alpha, args.rotate_vertical)
        rows.append({"name": pair_name, "left_angle_deg": left_angle, "right_angle_deg": right_angle, **result})
    summary = {
        "source_sequence_dir": str(args.sequence_dir),
        "motion_mm": args.motion_mm,
        "alpha": args.alpha,
        "note": "Images are rectified/undistorted for FoundationStereo. K.txt contains rectified P1 intrinsics and positive baseline in meters.",
        "pairs": rows,
    }
    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(args.out, rows)
    print(json.dumps(summary, indent=2))


def _get_by_angle(by_angle: dict[float, dict], angle: float) -> dict:
    key = round(angle, 6)
    if key not in by_angle:
        available = ", ".join(str(k) for k in sorted(by_angle))
        raise KeyError(f"Angle {angle} not available. Available: {available}")
    return by_angle[key]


def _rectify_pair(sequence_dir: Path, pair_dir: Path, left: dict, right: dict, k: np.ndarray, dist: np.ndarray, width: int, height: int, alpha: float, rotate_vertical: bool) -> dict:
    left_w2c = np.asarray(left["world_to_camera"], dtype=np.float64)
    right_w2c = np.asarray(right["world_to_camera"], dtype=np.float64)
    left_c2w = np.asarray(left["camera_to_world"], dtype=np.float64)
    right_c2w = np.asarray(right["camera_to_world"], dtype=np.float64)
    t_left_to_right = right_w2c @ left_c2w
    r_lr = t_left_to_right[:3, :3]
    t_lr = t_left_to_right[:3, 3]

    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        k,
        dist,
        k,
        dist,
        (width, height),
        r_lr,
        t_lr,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )
    stereo_axis = "x" if abs(float(p2[0, 3])) >= abs(float(p2[1, 3])) else "y"
    if stereo_axis == "x":
        baseline = abs(float(p2[0, 3] / p2[0, 0]))
    else:
        baseline = abs(float(p2[1, 3] / p2[1, 1]))
    map1x, map1y = cv2.initUndistortRectifyMap(k, dist, r1, p1, (width, height), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(k, dist, r2, p2, (width, height), cv2.CV_32FC1)
    left_rgb = np.asarray(Image.open(sequence_dir / left["rgb_path"]).convert("RGB"))
    right_rgb = np.asarray(Image.open(sequence_dir / right["rgb_path"]).convert("RGB"))
    left_rect = cv2.remap(left_rgb, map1x, map1y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    right_rect = cv2.remap(right_rgb, map2x, map2y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    left_depth = np.load(sequence_dir / left["depth_m_path"]).astype(np.float64)
    left_mask = np.asarray(Image.open(sequence_dir / left["mask_path"]).convert("L")) > 0
    cam_xyz = _camera_xyz_from_depth(left_depth, k)
    rect_depth = _rectified_depth_from_cam_xyz(cam_xyz, r1, map1x, map1y)
    rect_mask = cv2.remap(left_mask.astype(np.uint8), map1x, map1y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    rect_valid = rect_mask & np.isfinite(rect_depth) & (rect_depth > 0)

    k_rect = p1[:3, :3].copy()
    output_orientation = "native_horizontal"
    if stereo_axis == "y":
        if not rotate_vertical:
            output_orientation = "native_vertical_not_foundationstereo_ready"
        else:
            # Rotate clockwise: u' = H - 1 - v, v' = u. This converts vertical disparity
            # into horizontal disparity while preserving the rectified correspondence.
            left_rect = np.rot90(left_rect, k=3)
            right_rect = np.rot90(right_rect, k=3)
            rect_depth = np.rot90(rect_depth, k=3)
            rect_mask = np.rot90(rect_mask, k=3)
            rect_valid = np.rot90(rect_valid, k=3)
            old_k = k_rect.copy()
            old_h, old_w = height, width
            k_rect = np.array(
                [
                    [old_k[1, 1], 0.0, old_h - 1.0 - old_k[1, 2]],
                    [0.0, old_k[0, 0], old_k[0, 2]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            output_orientation = "vertical_rotated_clockwise_to_horizontal"

    Image.fromarray(left_rect).save(pair_dir / "left.png")
    Image.fromarray(right_rect).save(pair_dir / "right.png")
    np.save(pair_dir / "gt_left_rect_depth_m.npy", rect_depth.astype(np.float32))
    Image.fromarray((rect_valid.astype(np.uint8) * 255)).save(pair_dir / "gt_left_rect_mask.png")
    _save_depth_vis(pair_dir / "gt_left_rect_depth_vis.png", rect_depth, rect_valid)

    (pair_dir / "K.txt").write_text(" ".join(f"{v:.10g}" for v in k_rect.reshape(-1)) + f"\n{baseline:.10g}\n")
    calib = {
        "left_stem": left["stem"],
        "right_stem": right["stem"],
        "left_angle_deg": left["angle_deg"],
        "right_angle_deg": right["angle_deg"],
        "baseline_m": baseline,
        "native_stereo_axis": stereo_axis,
        "output_orientation": output_orientation,
        "rectified_K": k_rect.tolist(),
        "P1": p1.tolist(),
        "P2": p2.tolist(),
        "Q": q.tolist(),
        "R1": r1.tolist(),
        "R2": r2.tolist(),
        "roi1": list(map(int, roi1)),
        "roi2": list(map(int, roi2)),
        "valid_mask_pixels": int(rect_valid.sum()),
    }
    (pair_dir / "calibration.json").write_text(json.dumps(calib, indent=2))
    _debug_panel(pair_dir)
    return {
        "pair_dir": str(pair_dir),
        "left_file": str(pair_dir / "left.png"),
        "right_file": str(pair_dir / "right.png"),
        "intrinsic_file": str(pair_dir / "K.txt"),
        "gt_depth_file": str(pair_dir / "gt_left_rect_depth_m.npy"),
        "gt_mask_file": str(pair_dir / "gt_left_rect_mask.png"),
        "baseline_m": baseline,
        "valid_mask_pixels": int(rect_valid.sum()),
    }


def _camera_xyz_from_depth(depth: np.ndarray, k: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    x = (xx.astype(np.float64) - k[0, 2]) / k[0, 0] * depth
    y = (yy.astype(np.float64) - k[1, 2]) / k[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def _rectified_depth_from_cam_xyz(cam_xyz: np.ndarray, r1: np.ndarray, mapx: np.ndarray, mapy: np.ndarray) -> np.ndarray:
    channels = []
    for ch in range(3):
        channels.append(cv2.remap(cam_xyz[..., ch].astype(np.float32), mapx, mapy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan))
    sampled = np.stack(channels, axis=-1).astype(np.float64)
    rect = sampled @ r1.T
    return rect[..., 2]


def _save_depth_vis(path: Path, depth: np.ndarray, mask: np.ndarray) -> None:
    valid = mask & np.isfinite(depth) & (depth > 0)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if np.any(valid):
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
        rgb[~valid] = np.array([30, 30, 30], dtype=np.uint8)
    Image.fromarray(rgb).save(path)


def _debug_panel(pair_dir: Path) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(12, 3), dpi=140)
    for ax, name, title in [
        (axs[0], "left.png", "Rectified left"),
        (axs[1], "right.png", "Rectified right"),
        (axs[2], "gt_left_rect_mask.png", "GT cube mask"),
        (axs[3], "gt_left_rect_depth_vis.png", "GT rect depth"),
    ]:
        ax.imshow(Image.open(pair_dir / name))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(pair_dir / "debug_panel.png")
    plt.close(fig)


def _contact_sheet(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    images = [Image.open(Path(row["pair_dir"]) / "debug_panel.png").convert("RGB") for row in rows]
    width, height = images[0].size
    sheet = Image.new("RGB", (width, height * len(images)), color=(24, 24, 24))
    for idx, image in enumerate(images):
        sheet.paste(image, (0, idx * height))
    sheet.save(out_dir / "contact_sheet_debug_panel.png")


if __name__ == "__main__":
    main()
