#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


DA3_SRC = Path("/mnt/d/_PROJECTS/Depth-Anything-3/src")
if DA3_SRC.exists():
    sys.path.insert(0, str(DA3_SRC))

from depth_anything_3.api import DepthAnything3  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DA3Nested causal sliding windows on a live gantry sequence.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--model-dir", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=392)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-targets", type=int, help="Optional cap for smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    frames = seq_meta["frames"][: args.max_targets] if args.max_targets else seq_meta["frames"]
    intrinsics_matrix = np.asarray(seq_meta["intrinsics"]["matrix"], dtype=np.float32)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    summary = {
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "sequence_dir": str(args.sequence_dir),
        "mode": "causal sliding window; target is last frame in each window",
        "runs": [],
    }

    for window_size in args.window_sizes:
        for target_idx in range(window_size - 1, len(frames)):
            selected = frames[target_idx - window_size + 1 : target_idx + 1]
            target = selected[-1]
            run_name = f"win_{window_size:02d}_target_{target['index']:03d}"
            run_dir = args.out / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            image_paths = [str(args.sequence_dir / frame["rgb_path"]) for frame in selected]
            intrinsics = np.repeat(intrinsics_matrix[None, :, :], len(selected), axis=0)
            extrinsics = np.asarray([frame["world_to_camera"] for frame in selected], dtype=np.float32)
            print(f"Running {run_name}: {window_size} frames, target motion {target['motion_mm']:.2f} mm", flush=True)
            with torch.inference_mode():
                prediction = model.inference(
                    image_paths,
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    align_to_input_ext_scale=True,
                    process_res=args.process_res,
                    process_res_method="upper_bound_resize",
                    export_dir=None,
                )
            run_frames = []
            for idx, frame in enumerate(selected):
                stem = frame["stem"]
                depth = prediction.depth[idx].astype(np.float32)
                np.save(run_dir / f"{stem}.npy", depth)
                _save_depth_vis(run_dir / f"{stem}_depth_vis.png", depth)
                run_frames.append(
                    {
                        "stem": stem,
                        "index": frame["index"],
                        "angle_deg": frame["angle_deg"],
                        "motion_mm": frame["motion_mm"],
                        "pred_depth_m_path": f"{stem}.npy",
                        "pred_depth_vis_path": f"{stem}_depth_vis.png",
                        "is_target": idx == len(selected) - 1,
                    }
                )
            summary["runs"].append(
                {
                    "name": f"window_{window_size:02d}",
                    "window_size": window_size,
                    "target_index": target["index"],
                    "target_stem": target["stem"],
                    "target_motion_mm": target["motion_mm"],
                    "target_angle_deg": target["angle_deg"],
                    "run_dir": str(run_dir),
                    "frames": run_frames,
                    "prediction_depth_shape": list(prediction.depth.shape),
                }
            )

    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote live DA3 windows to {args.out}", flush=True)


def _save_depth_vis(path: Path, depth: np.ndarray) -> None:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
    from PIL import Image

    Image.fromarray(rgb).save(path)


if __name__ == "__main__":
    main()
