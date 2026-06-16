#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from make_single_frame_model_pointcloud_comparison import render_depth_as_rgb_pointcloud
from make_single_frame_pointcloud_comparison import make_composite, make_stylized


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
    parser = argparse.ArgumentParser(description="Make a 2x2 video with raw/stylized/DA3/Sapiens point clouds.")
    parser.add_argument("--video", type=Path, default=Path("/mnt/d/_PROJECTS/Monocular-PointCloud/David_face_T5.mp4"))
    parser.add_argument("--start-s", type=float, default=3.0)
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/d/_PROJECTS/DA/outputs/monocular_pointcloud_ref/model_pointcloud_2x2_video_5s"))
    parser.add_argument("--output", type=Path, default=Path("/mnt/d/_PROJECTS/DA/outputs/monocular_pointcloud_ref/model_pointcloud_2x2_video_5s/model_pointcloud_2x2_5s.mp4"))
    parser.add_argument("--da3-process-res", type=int, default=504)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-point-bloom", type=float, default=0.04)
    parser.add_argument("--da3-density", type=float, default=0.38)
    parser.add_argument("--sapiens-density", type=float, default=0.48)
    parser.add_argument("--model-color-gain", type=float, default=1.45)
    parser.add_argument("--model-color-bias", type=float, default=10.0)
    parser.add_argument("--model-saturation-gain", type=float, default=2.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"
    da3_dir = args.out_dir / "da3"
    sapiens_seg_dir = args.out_dir / "sapiens_seg"
    sapiens_pointmap_dir = args.out_dir / "sapiens_pointmap"
    composites_dir = args.out_dir / "composite_frames"
    for d in [frames_dir, da3_dir, sapiens_seg_dir, sapiens_pointmap_dir, composites_dir]:
        d.mkdir(parents=True, exist_ok=True)

    frame_rows = extract_frames(args.video, frames_dir, args.start_s, args.duration_s, args.fps, args.width)
    image_paths = [frames_dir / row["image"] for row in frame_rows]
    run_da3_batch(image_paths, da3_dir, args.da3_process_res, args.device)
    run_sapiens_batch(frames_dir, sapiens_seg_dir, sapiens_pointmap_dir)

    writer = None
    composite_paths = []
    for row in frame_rows:
        image_path = frames_dir / row["image"]
        raw = cv2.imread(str(image_path))
        stylized = make_stylized(raw)
        stem = image_path.stem
        da3_depth = np.load(da3_dir / f"{stem}_depth.npy").astype(np.float32)
        sapiens_depth = np.load(sapiens_pointmap_dir / f"{stem}_depth.npy").astype(np.float32)
        sapiens_labels = np.load(sapiens_seg_dir / f"{stem}_seg.npy")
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
        )
        composite = make_composite(
            [
                ("Raw monocular frame", raw),
                ("Stylized image-space point cloud", stylized),
                ("DA3 point cloud from metric depth", da3_cloud),
                ("Sapiens2 point cloud from pointmap", sapiens_cloud),
            ],
            panel_size=(640, 360),
        )
        comp_path = composites_dir / f"{stem}_2x2.jpg"
        cv2.imwrite(str(comp_path), composite)
        composite_paths.append(str(comp_path))
        if writer is None:
            h, w = composite.shape[:2]
            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open writer for {args.output}")
        writer.write(composite)
    if writer is not None:
        writer.release()

    sample_frame = args.out_dir / "model_pointcloud_2x2_5s_sample.jpg"
    if composite_paths:
        cv2.imwrite(str(sample_frame), cv2.imread(composite_paths[min(len(composite_paths) // 2, len(composite_paths) - 1)]))
    summary = {
        "video": str(args.video),
        "start_s": args.start_s,
        "duration_s": args.duration_s,
        "fps": args.fps,
        "frames": frame_rows,
        "output": str(args.output),
        "sample_frame": str(sample_frame),
        "frames_dir": str(frames_dir),
        "da3_dir": str(da3_dir),
        "sapiens_seg_dir": str(sapiens_seg_dir),
        "sapiens_pointmap_dir": str(sapiens_pointmap_dir),
        "composites_dir": str(composites_dir),
        "render_settings": {
            "model_point_bloom": args.model_point_bloom,
            "da3_density": args.da3_density,
            "sapiens_density": args.sapiens_density,
            "model_color_gain": args.model_color_gain,
            "model_color_bias": args.model_color_bias,
            "model_saturation_gain": args.model_saturation_gain,
        },
    }
    (args.out_dir / "model_pointcloud_2x2_5s_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def extract_frames(video: Path, out_dir: Path, start_s: float, duration_s: float, fps: float, width: int) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997002997
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 3840)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 2160)
    out_h = int(round(src_h * width / src_w))
    rows = []
    frame_count = int(round(duration_s * fps))
    for i in range(frame_count):
        t = start_s + i / fps
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)
        name = f"frame_{i:04d}.jpg"
        cv2.imwrite(str(out_dir / name), frame)
        rows.append({"index": i, "time_s": t, "image": name})
    cap.release()
    return rows


def run_da3_batch(image_paths: list[Path], out_dir: Path, process_res: int, device_name: str) -> None:
    from depth_anything_3.api import DepthAnything3

    if not image_paths:
        return
    image = cv2.imread(str(image_paths[0]))
    h, w = image.shape[:2]
    f = float(max(w, h))
    intrinsics = np.asarray([[[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]]] * len(image_paths), dtype=np.float32)
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    model = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to(device=device).eval()
    with torch.inference_mode():
        pred = model.inference(
            [str(p) for p in image_paths],
            intrinsics=intrinsics,
            process_res=process_res,
            process_res_method="upper_bound_resize",
            export_dir=None,
        )
    for idx, path in enumerate(image_paths):
        np.save(out_dir / f"{path.stem}_depth.npy", pred.depth[idx].astype(np.float32))


def run_sapiens_batch(frames_dir: Path, seg_dir: Path, pointmap_dir: Path) -> None:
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


if __name__ == "__main__":
    main()
