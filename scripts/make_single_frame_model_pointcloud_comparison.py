#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from make_single_frame_pointcloud_comparison import extract_frame, make_composite, make_stylized, run_da3, run_sapiens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2x2 comparison with DA3/Sapiens rendered as point clouds.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/_PROJECTS/Monocular-PointCloud/David_face_T5.mp4"))
    parser.add_argument("--time-s", type=float, default=3.0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/monocular_pointcloud_ref/single_frame_model_pointcloud_comparison"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--da3-process-res", type=int, default=504)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-point-bloom", type=float, default=0.10)
    parser.add_argument("--da3-density", type=float, default=0.48)
    parser.add_argument("--sapiens-density", type=float, default=0.62)
    parser.add_argument("--model-color-gain", type=float, default=1.45)
    parser.add_argument("--model-color-bias", type=float, default=10.0)
    parser.add_argument("--model-saturation-gain", type=float, default=2.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = extract_frame(args.video, args.time_s, args.width)
    raw_path = args.out_dir / "raw_input.jpg"
    cv2.imwrite(str(raw_path), raw)

    stylized = make_stylized(raw)
    cv2.imwrite(str(args.out_dir / "stylized_image_space_pointcloud.jpg"), stylized)

    _, da3_meta = run_da3(raw_path, args.out_dir, "depth-anything/DA3METRIC-LARGE", args.da3_process_res, args.device)
    _, sapiens_meta = run_sapiens(raw_path, args.out_dir)

    da3_depth = np.load(args.out_dir / "da3_metric_depth.npy").astype(np.float32)
    sapiens_depth = np.load(args.out_dir / "sapiens_pointmap" / "frame_depth.npy").astype(np.float32)
    sapiens_labels = np.load(args.out_dir / "sapiens_seg" / "frame_seg.npy")

    da3_cloud = render_depth_as_rgb_pointcloud(
        raw,
        da3_depth,
        mask=None,
        out_shape=raw.shape[:2],
        sample_step=2,
        density=args.da3_density,
        point_size=1,
        bloom=args.model_point_bloom,
        color_gain=args.model_color_gain,
        color_bias=args.model_color_bias,
        saturation_gain=args.model_saturation_gain,
        viewpoint="same",
    )
    sapiens_cloud = render_depth_as_rgb_pointcloud(
        raw,
        sapiens_depth,
        mask=sapiens_labels > 0,
        out_shape=raw.shape[:2],
        sample_step=2,
        density=args.sapiens_density,
        point_size=1,
        bloom=args.model_point_bloom,
        color_gain=args.model_color_gain,
        color_bias=args.model_color_bias,
        saturation_gain=args.model_saturation_gain,
        viewpoint="same",
    )
    cv2.imwrite(str(args.out_dir / "da3_metric_rgb_pointcloud.jpg"), da3_cloud)
    cv2.imwrite(str(args.out_dir / "sapiens_pointmap_rgb_pointcloud.jpg"), sapiens_cloud)

    composite = make_composite(
        [
            ("Raw monocular frame", raw),
            ("Stylized image-space point cloud", stylized),
            ("DA3 point cloud from metric depth", da3_cloud),
            ("Sapiens2 point cloud from pointmap", sapiens_cloud),
        ],
        panel_size=(640, 360),
    )
    composite_path = args.out_dir / "single_frame_2x2_pointcloud_outputs.jpg"
    cv2.imwrite(str(composite_path), composite)
    summary = {
        "video": str(args.video),
        "time_s": args.time_s,
        "raw_frame": str(raw_path),
        "stylized": str(args.out_dir / "stylized_image_space_pointcloud.jpg"),
        "da3_pointcloud": str(args.out_dir / "da3_metric_rgb_pointcloud.jpg"),
        "sapiens_pointcloud": str(args.out_dir / "sapiens_pointmap_rgb_pointcloud.jpg"),
        "composite": str(composite_path),
        "da3": da3_meta,
        "sapiens": sapiens_meta,
        "note": (
            "DA3 produces metric depth, which is back-projected/rendered here as an RGB point cloud. "
            "Sapiens produces a pointmap/depth output; the rendered panel uses the Sapiens foreground mask and RGB samples from the input image."
        ),
        "render_settings": {
            "model_point_bloom": args.model_point_bloom,
            "da3_density": args.da3_density,
            "sapiens_density": args.sapiens_density,
            "model_color_gain": args.model_color_gain,
            "model_color_bias": args.model_color_bias,
            "model_saturation_gain": args.model_saturation_gain,
        },
    }
    (args.out_dir / "single_frame_model_pointcloud_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def render_depth_as_rgb_pointcloud(
    rgb_bgr: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray | None,
    out_shape: tuple[int, int],
    sample_step: int,
    density: float,
    point_size: int,
    bloom: float,
    color_gain: float = 1.45,
    color_bias: float = 10.0,
    saturation_gain: float = 2.2,
    viewpoint: str = "same",
) -> np.ndarray:
    out_h, out_w = out_shape
    depth_resized = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    valid = np.isfinite(depth_resized) & (depth_resized > 0)
    if mask is not None:
        mask_r = cv2.resize(mask.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        valid &= mask_r

    yy, xx = np.mgrid[0:out_h:sample_step, 0:out_w:sample_step]
    d = depth_resized[yy, xx]
    v = valid[yy, xx]

    rng = np.random.default_rng(31)
    keep = v & (rng.random(v.shape) < density)
    xs = xx[keep].astype(np.float32)
    ys = yy[keep].astype(np.float32)
    zs = d[keep].astype(np.float32)

    if viewpoint == "slight_yaw":
        xs, ys = reproject_slight_yaw(xs, ys, zs, out_w, out_h)

    inside = (xs >= 0) & (xs < out_w) & (ys >= 0) & (ys < out_h)
    xs_i = np.rint(xs[inside]).astype(np.int32)
    ys_i = np.rint(ys[inside]).astype(np.int32)

    colors = rgb_bgr[np.clip(np.rint(yy[keep][inside]).astype(np.int32), 0, out_h - 1), np.clip(np.rint(xx[keep][inside]).astype(np.int32), 0, out_w - 1)]
    colors = boost_point_colors(colors, color_gain=color_gain, color_bias=color_bias, saturation_gain=saturation_gain)

    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    z_valid = zs[inside]
    order = np.argsort(z_valid)[::-1]  # far to near painter's algorithm
    scatter(canvas, xs_i[order], ys_i[order], colors[order], point_size)
    if bloom <= 0:
        return canvas
    glow = cv2.GaussianBlur(canvas, (0, 0), 0.45)
    return cv2.addWeighted(canvas, 1.0, glow, bloom, 0)


def reproject_slight_yaw(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, w: int, h: int):
    f = max(w, h) * 0.9
    cx = w / 2.0
    cy = h / 2.0
    x = (xs - cx) / f * z
    y = (ys - cy) / f * z
    theta = np.deg2rad(7.0)
    xr = np.cos(theta) * x + np.sin(theta) * z
    zr = -np.sin(theta) * x + np.cos(theta) * z
    u = f * xr / np.clip(zr, 1e-3, None) + cx
    vv = f * y / np.clip(zr, 1e-3, None) + cy
    return u, vv


def boost_point_colors(colors: np.ndarray, color_gain: float, color_bias: float, saturation_gain: float) -> np.ndarray:
    colors = colors.astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(colors, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation_gain, 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).reshape(-1, 3).astype(np.float32)
    return np.clip(bgr * color_gain + color_bias, 0, 255).astype(np.uint8)


def scatter(canvas: np.ndarray, xs: np.ndarray, ys: np.ndarray, colors: np.ndarray, point_size: int) -> None:
    h, w = canvas.shape[:2]
    canvas[ys, xs] = colors
    if point_size <= 1:
        return
    for dy in range(point_size):
        for dx in range(point_size):
            if dx == 0 and dy == 0:
                continue
            canvas[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = colors


if __name__ == "__main__":
    main()
