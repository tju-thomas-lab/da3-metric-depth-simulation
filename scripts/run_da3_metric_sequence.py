#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


DA3_SRC = Path("/mnt/d/_PROJECTS/Depth-Anything-3/src")
if DA3_SRC.exists():
    sys.path.insert(0, str(DA3_SRC))

from depth_anything_3.api import DepthAnything3  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DA3 metric depth on simulated cube RGB frames.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--out", type=Path, default=Path("outputs/da3_metric_cube"))
    parser.add_argument("--model-dir", default="depth-anything/DA3METRIC-LARGE")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--process-res-method", default="upper_bound_resize")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Run only the first N frames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    frames = metadata["frames"][: args.limit]
    image_paths = [str(args.sequence_dir / frame["rgb_path"]) for frame in frames]

    k = np.asarray(metadata["intrinsics"]["matrix"], dtype=np.float32)
    intrinsics = np.repeat(k[None, :, :], len(frames), axis=0)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    print(f"Running DA3 on {len(frames)} frame(s)...", flush=True)
    with torch.inference_mode():
        prediction = model.inference(
            image_paths,
            intrinsics=intrinsics,
            process_res=args.process_res,
            process_res_method=args.process_res_method,
            export_dir=None,
        )

    summary = {
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "process_res_method": args.process_res_method,
        "prediction_depth_shape": list(prediction.depth.shape),
        "prediction_is_metric": _json_safe(prediction.is_metric),
        "frames": [],
    }

    for idx, frame in enumerate(frames):
        stem = frame["stem"]
        depth = prediction.depth[idx].astype(np.float32)
        conf = None if prediction.conf is None else prediction.conf[idx].astype(np.float32)

        np.save(args.out / f"{stem}.npy", depth)
        Image.fromarray(np.rint(np.clip(depth, 0, 65.535) * 1000.0).astype(np.uint16)).save(
            args.out / f"{stem}_depth_mm.png"
        )
        save_depth_vis(args.out / f"{stem}_depth_vis.png", depth)
        if conf is not None:
            np.save(args.out / f"{stem}_conf.npy", conf)
            save_conf_vis(args.out / f"{stem}_conf_vis.png", conf)

        summary["frames"].append(
            {
                "stem": stem,
                "source_rgb_path": frame["rgb_path"],
                "pred_depth_m_path": f"{stem}.npy",
                "pred_depth_mm_path": f"{stem}_depth_mm.png",
                "pred_depth_vis_path": f"{stem}_depth_vis.png",
                "pred_conf_path": None if conf is None else f"{stem}_conf.npy",
            }
        )

    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote DA3 predictions to {args.out}", flush=True)


def save_depth_vis(path: Path, depth: np.ndarray) -> None:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def save_conf_vis(path: Path, conf: np.ndarray) -> None:
    valid = np.isfinite(conf)
    lo, hi = np.percentile(conf[valid], [1, 99]) if np.any(valid) else (0, 1)
    norm = np.clip((conf - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (plt.get_cmap("magma")(norm)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


if __name__ == "__main__":
    main()
