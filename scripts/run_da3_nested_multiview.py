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
    parser = argparse.ArgumentParser(description="Run DA3 nested multi-view inference grouped by cube motion.")
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--out", type=Path, default=Path("outputs/da3_nested_cube"))
    parser.add_argument("--model-dir", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=392)
    parser.add_argument("--process-res-method", default="upper_bound_resize")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--view-counts", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--motion-limit", type=int, help="Limit number of motion groups for smoke tests.")
    parser.add_argument("--use-ray-pose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    groups = _group_by_motion(metadata["frames"])
    if args.motion_limit:
        groups = dict(list(groups.items())[: args.motion_limit])

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    summary = {
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "process_res_method": args.process_res_method,
        "use_ray_pose": args.use_ray_pose,
        "runs": [],
    }

    for motion_mm, frames in groups.items():
        frames = sorted(frames, key=lambda f: f["angle_deg"])
        for view_count in args.view_counts:
            selected = frames[:view_count]
            if len(selected) < view_count:
                continue
            run_name = f"motion_{motion_mm:+07.2f}mm_views_{view_count}".replace(".", "p").replace("+", "p").replace("-", "m")
            run_dir = args.out / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            image_paths = [str(args.sequence_dir / frame["rgb_path"]) for frame in selected]
            intrinsics = np.asarray([metadata["intrinsics"]["matrix"] for _ in selected], dtype=np.float32)
            extrinsics = np.asarray([frame["world_to_camera"] for frame in selected], dtype=np.float32)
            api_extrinsics = extrinsics if view_count >= 4 else None

            print(f"Running {run_name} with {view_count} view(s)...", flush=True)
            with torch.inference_mode():
                prediction = model.inference(
                    image_paths,
                    extrinsics=api_extrinsics,
                    intrinsics=intrinsics,
                    align_to_input_ext_scale=api_extrinsics is not None,
                    process_res=args.process_res,
                    process_res_method=args.process_res_method,
                    use_ray_pose=args.use_ray_pose,
                    export_dir=None,
                )

            run_frames = []
            for idx, frame in enumerate(selected):
                stem = frame["stem"]
                depth = prediction.depth[idx].astype(np.float32)
                np.save(run_dir / f"{stem}.npy", depth)
                Image.fromarray(np.rint(np.clip(depth, 0, 65.535) * 1000.0).astype(np.uint16)).save(
                    run_dir / f"{stem}_depth_mm.png"
                )
                _save_depth_vis(run_dir / f"{stem}_depth_vis.png", depth)
                run_frames.append(
                    {
                        "stem": stem,
                        "angle_deg": frame["angle_deg"],
                        "pred_depth_m_path": f"{stem}.npy",
                        "pred_depth_vis_path": f"{stem}_depth_vis.png",
                    }
                )

            summary["runs"].append(
                {
                    "run_name": run_name,
                    "motion_mm": motion_mm,
                    "view_count": view_count,
                    "run_dir": str(run_dir),
                    "prediction_depth_shape": list(prediction.depth.shape),
                    "frames": run_frames,
                }
            )

    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote nested DA3 outputs to {args.out}", flush=True)


def _group_by_motion(frames: list[dict]) -> dict[float, list[dict]]:
    grouped: dict[float, list[dict]] = {}
    for frame in frames:
        grouped.setdefault(float(frame["motion_mm"]), []).append(frame)
    return dict(sorted(grouped.items()))


def _save_depth_vis(path: Path, depth: np.ndarray) -> None:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


if __name__ == "__main__":
    main()
