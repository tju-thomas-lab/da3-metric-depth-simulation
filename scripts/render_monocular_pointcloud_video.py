#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a monocular video as a projected RGB point cloud.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--point-step", type=int, default=2)
    parser.add_argument("--base-density", type=float, default=0.10)
    parser.add_argument("--edge-density", type=float, default=0.70)
    parser.add_argument("--luma-density", type=float, default=0.18)
    parser.add_argument("--point-size", type=int, default=1)
    parser.add_argument("--color-gain", type=float, default=1.75)
    parser.add_argument("--color-bias", type=float, default=24.0)
    parser.add_argument("--saturation-gain", type=float, default=1.8)
    parser.add_argument("--bloom", type=float, default=0.45)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sample-frame", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {args.input}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    out_w = args.width
    out_h = int(round(src_h * out_w / max(src_w, 1)))
    out_w += out_w % 2
    out_h += out_h % 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.output), fourcc, args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer for {args.output}")

    rng = np.random.default_rng(args.seed)
    yy, xx = np.mgrid[0:out_h:args.point_step, 0:out_w:args.point_step]
    # Stable spatial dither pattern keeps the point cloud coherent instead of
    # randomly re-sampling every frame.
    dither = rng.random(xx.shape, dtype=np.float32)
    phase = rng.random(xx.shape, dtype=np.float32)

    max_src_frame = int(args.max_seconds * src_fps) if args.max_seconds else None
    next_out_t = 0.0
    src_i = -1
    out_i = 0
    sample_saved = False
    sample_frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        src_i += 1
        if max_src_frame is not None and src_i >= max_src_frame:
            break
        t = src_i / src_fps
        if t + 1e-9 < next_out_t:
            continue
        next_out_t += 1.0 / args.fps

        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        cloud = render_frame(frame, xx, yy, dither, phase, out_i, args)
        writer.write(cloud)
        if not sample_saved and args.sample_frame is not None and out_i >= max(1, int(args.fps * 3)):
            args.sample_frame.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.sample_frame), cloud)
            sample_saved = True
            sample_frame = str(args.sample_frame)
        out_i += 1

    cap.release()
    writer.release()
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "source_width": src_w,
        "source_height": src_h,
        "source_fps": src_fps,
        "source_frames": src_frames,
        "output_width": out_w,
        "output_height": out_h,
        "output_fps": args.fps,
        "output_frames": out_i,
        "point_step": args.point_step,
        "base_density": args.base_density,
        "edge_density": args.edge_density,
        "luma_density": args.luma_density,
        "point_size": args.point_size,
        "color_gain": args.color_gain,
        "color_bias": args.color_bias,
        "saturation_gain": args.saturation_gain,
        "bloom": args.bloom,
        "sample_frame": sample_frame,
        "method": "Projected monocular RGB point cloud: image-space points sampled from the video frame with edge/detail-biased density and rendered on black from the original camera POV.",
    }
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def render_frame(frame: np.ndarray, xx: np.ndarray, yy: np.ndarray, dither: np.ndarray, phase: np.ndarray, frame_i: int, args: argparse.Namespace) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad = grad / max(float(np.percentile(grad, 99.5)), 1e-6)
    grad = np.clip(grad, 0.0, 1.0)
    luma = gray.astype(np.float32) / 255.0

    g = grad[yy, xx]
    l = luma[yy, xx]
    prob = args.base_density + args.edge_density * g + args.luma_density * np.sqrt(l)
    prob = np.clip(prob, 0.0, 0.97)

    # A very small temporal wave gives the points a living/sparkling point-cloud
    # quality while the base dither pattern remains spatially stable.
    temporal = (dither * 0.82 + 0.18 * ((phase + frame_i * 0.031) % 1.0)).astype(np.float32)
    keep = temporal < prob

    jx = (np.floor(phase * 3.0).astype(np.int16) - 1)
    jy = (np.floor(((phase * 7.0) % 1.0) * 3.0).astype(np.int16) - 1)
    xs = np.clip(xx[keep] + jx[keep], 0, frame.shape[1] - 1)
    ys = np.clip(yy[keep] + jy[keep], 0, frame.shape[0] - 1)
    color_source = boost_saturation(frame, args.saturation_gain)
    colors = color_source[ys, xs].astype(np.float32)
    colors = np.clip(colors * args.color_gain + args.color_bias, 0, 255).astype(np.uint8)

    out = np.zeros_like(frame)
    scatter_points(out, xs, ys, colors, args.point_size)

    # Light bloom keeps the points legible after video compression while still
    # preserving a black, sparse point cloud look.
    bloom = cv2.GaussianBlur(out, (0, 0), 0.55)
    out = cv2.addWeighted(out, 0.92, bloom, args.bloom, 0)
    return out


def boost_saturation(frame: np.ndarray, saturation_gain: float) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation_gain, 0, 255)
    # Keep the black background from becoming pastel by lifting value only
    # through the point colors later, not inside HSV.
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def scatter_points(out: np.ndarray, xs: np.ndarray, ys: np.ndarray, colors: np.ndarray, point_size: int) -> None:
    h, w = out.shape[:2]
    out[ys, xs] = colors
    if point_size <= 1:
        return
    for dy in range(point_size):
        for dx in range(point_size):
            if dx == 0 and dy == 0:
                continue
            xx = np.clip(xs + dx, 0, w - 1)
            yy = np.clip(ys + dy, 0, h - 1)
            out[yy, xx] = colors


if __name__ == "__main__":
    main()
