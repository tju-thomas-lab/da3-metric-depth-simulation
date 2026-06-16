#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from render_monocular_pointcloud_video import render_frame


DA3_SRC = Path("/mnt/d/_PROJECTS/Depth-Anything-3/src")
if DA3_SRC.exists():
    sys.path.insert(0, str(DA3_SRC))

SAPIENS_DENSE = Path("/mnt/d/_PROJECTS/Sapiens2/repo/sapiens/dense")
SAPIENS_PYTHON = Path("/home/dave/.venvs/sapiens2/bin/python")
SAPIENS_SEG_CONFIG = "configs/seg/shutterstock_goliath/sapiens2_0.4b_seg_shutterstock_goliath-1024x768.py"
SAPIENS_POINTMAP_CONFIG = "configs/pointmap/render_people/sapiens2_0.4b_pointmap_render_people-1024x768.py"
SAPIENS_SEG_CKPT = Path("/home/dave/sapiens2_host/seg/sapiens2_0.4b_seg.safetensors")
SAPIENS_POINTMAP_CKPT = Path("/home/dave/sapiens2_host/pointmap/sapiens2_0.4b_pointmap.safetensors")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-frame comparison: raw, stylized, DA3, Sapiens.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/_PROJECTS/Monocular-PointCloud/David_face_T5.mp4"))
    parser.add_argument("--time-s", type=float, default=3.0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/monocular_pointcloud_ref/single_frame_comparison"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--da3-model", default="depth-anything/DA3METRIC-LARGE")
    parser.add_argument("--da3-process-res", type=int, default=504)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-da3", action="store_true")
    parser.add_argument("--skip-sapiens", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = extract_frame(args.video, args.time_s, args.width)
    raw_path = args.out_dir / "raw_input.jpg"
    cv2.imwrite(str(raw_path), frame)

    stylized = make_stylized(frame)
    cv2.imwrite(str(args.out_dir / "stylized_image_space_pointcloud.jpg"), stylized)

    if not args.skip_da3:
        da3_vis, da3_meta = run_da3(raw_path, args.out_dir, args.da3_model, args.da3_process_res, args.device)
    else:
        da3_vis = placeholder(frame, "DA3 skipped")
        da3_meta = {"skipped": True}

    if not args.skip_sapiens:
        sapiens_vis, sapiens_meta = run_sapiens(raw_path, args.out_dir)
    else:
        sapiens_vis = placeholder(frame, "Sapiens skipped")
        sapiens_meta = {"skipped": True}

    composite = make_composite(
        [
            ("Raw monocular frame", frame),
            ("Stylized image-space point cloud", stylized),
            ("DA3METRIC-LARGE depth", da3_vis),
            ("Sapiens2 pointmap depth", sapiens_vis),
        ],
        panel_size=(640, 360),
    )
    composite_path = args.out_dir / "single_frame_2x2_raw_stylized_da3_sapiens.jpg"
    cv2.imwrite(str(composite_path), composite)

    summary = {
        "video": str(args.video),
        "time_s": args.time_s,
        "raw_frame": str(raw_path),
        "stylized": str(args.out_dir / "stylized_image_space_pointcloud.jpg"),
        "da3": da3_meta,
        "sapiens": sapiens_meta,
        "composite": str(composite_path),
        "note": "Stylized panel is not model depth. DA3 and Sapiens panels are real model outputs for the same frame.",
    }
    (args.out_dir / "single_frame_comparison_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def extract_frame(video: Path, time_s: float, width: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {time_s}s from {video}")
    h, w = frame.shape[:2]
    out_h = int(round(h * width / w))
    return cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)


def make_stylized(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h:2, 0:w:2]
    rng = np.random.default_rng(17)
    dither = rng.random(xx.shape, dtype=np.float32)
    phase = rng.random(xx.shape, dtype=np.float32)
    opts = SimpleNamespace(
        point_step=2,
        base_density=0.08,
        edge_density=0.75,
        luma_density=0.20,
        point_size=1,
        color_gain=1.55,
        color_bias=12.0,
        saturation_gain=2.4,
        bloom=0.42,
    )
    return render_frame(frame, xx, yy, dither, phase, 45, opts)


def run_da3(image_path: Path, out_dir: Path, model_name: str, process_res: int, device_name: str):
    from depth_anything_3.api import DepthAnything3

    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    model = DepthAnything3.from_pretrained(model_name).to(device=device).eval()
    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]
    # Approximate intrinsics for visualization only. This is not a calibrated GoPro model.
    f = float(max(w, h))
    intrinsics = np.asarray([[[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]]], dtype=np.float32)
    with torch.inference_mode():
        pred = model.inference(
            [str(image_path)],
            intrinsics=intrinsics,
            process_res=process_res,
            process_res_method="upper_bound_resize",
            export_dir=None,
        )
    depth = pred.depth[0].astype(np.float32)
    np.save(out_dir / "da3_metric_depth.npy", depth)
    vis = colorize_depth(depth, cmap_name="viridis")
    cv2.imwrite(str(out_dir / "da3_metric_depth_vis.jpg"), vis)
    return vis, {
        "model": model_name,
        "process_res": process_res,
        "device": str(device),
        "depth_shape": list(depth.shape),
        "depth_npy": str(out_dir / "da3_metric_depth.npy"),
        "depth_vis": str(out_dir / "da3_metric_depth_vis.jpg"),
        "intrinsics_note": "Approximate pinhole intrinsics used for visualization only.",
    }


def run_sapiens(image_path: Path, out_dir: Path):
    frames_dir = out_dir / "sapiens_frame"
    seg_dir = out_dir / "sapiens_seg"
    pointmap_dir = out_dir / "sapiens_pointmap"
    frames_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    pointmap_dir.mkdir(parents=True, exist_ok=True)
    local_image = frames_dir / "frame.jpg"
    image = cv2.imread(str(image_path))
    cv2.imwrite(str(local_image), image)

    subprocess.run(
        [
            str(SAPIENS_PYTHON),
            "tools/vis/vis_seg.py",
            SAPIENS_SEG_CONFIG,
            str(SAPIENS_SEG_CKPT),
            "--input",
            str(frames_dir.resolve()),
            "--output",
            str(seg_dir.resolve()),
            "--save_pred",
            "--device",
            "cuda:0",
        ],
        cwd=SAPIENS_DENSE,
        check=True,
    )
    subprocess.run(
        [
            str(SAPIENS_PYTHON),
            "tools/vis/vis_pointmap.py",
            SAPIENS_POINTMAP_CONFIG,
            str(SAPIENS_POINTMAP_CKPT),
            "--input",
            str(frames_dir.resolve()),
            "--output",
            str(pointmap_dir.resolve()),
            "--seg_dir",
            str(seg_dir.resolve()),
            "--no-save-predictions",
            "--device",
            "cuda:0",
        ],
        cwd=SAPIENS_DENSE,
        check=True,
    )
    depth_path = pointmap_dir / "frame_depth.npy"
    depth = np.load(depth_path).astype(np.float32)
    labels = np.load(seg_dir / "frame_seg.npy")
    mask = labels > 0
    vis = colorize_depth(depth, mask=mask, cmap_name="turbo", background=(0, 0, 0))
    cv2.imwrite(str(out_dir / "sapiens_pointmap_depth_vis.jpg"), vis)
    return vis, {
        "seg_model": str(SAPIENS_SEG_CKPT),
        "pointmap_model": str(SAPIENS_POINTMAP_CKPT),
        "depth_shape": list(depth.shape),
        "depth_npy": str(depth_path),
        "depth_vis": str(out_dir / "sapiens_pointmap_depth_vis.jpg"),
        "seg_npy": str(seg_dir / "frame_seg.npy"),
    }


def colorize_depth(depth: np.ndarray, mask: np.ndarray | None = None, cmap_name: str = "viridis", background=(0, 0, 0)) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(depth[valid], [1, 99])
    norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (plt.get_cmap(cmap_name)(norm)[..., :3] * 255).astype(np.uint8)
    bgr = rgb[..., ::-1]
    bgr[~valid] = background
    return bgr


def make_composite(panels: list[tuple[str, np.ndarray]], panel_size: tuple[int, int]) -> np.ndarray:
    pw, ph = panel_size
    tiles = []
    for title, image in panels:
        tile = cv2.resize(image, (pw, ph), interpolation=cv2.INTER_AREA)
        tile = add_title(tile, title)
        tiles.append(tile)
    top = np.concatenate(tiles[:2], axis=1)
    bottom = np.concatenate(tiles[2:], axis=1)
    return np.concatenate([top, bottom], axis=0)


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 38), (0, 0, 0), -1)
    cv2.putText(out, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def placeholder(frame: np.ndarray, text: str) -> np.ndarray:
    out = np.zeros_like(frame)
    cv2.putText(out, text, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    main()
