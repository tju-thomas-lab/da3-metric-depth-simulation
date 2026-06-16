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


SUBSET_SPECS = [
    ("01_single_050", [50]),
    ("01_single_130", [130]),
    ("02_adjacent_120_130", [120, 130]),
    ("02_adjacent_050_060", [50, 60]),
    ("03_adjacent_120_140", [120, 130, 140]),
    ("03_adjacent_040_060", [40, 50, 60]),
    ("04_best_120_150", [120, 130, 140, 150]),
    ("04_even_000_180", [0, 60, 120, 180]),
    ("06_adjacent_120_170", [120, 130, 140, 150, 160, 170]),
    ("06_even_000_180", [0, 40, 70, 110, 140, 180]),
    ("08_adjacent_080_150", [80, 90, 100, 110, 120, 130, 140, 150]),
    ("08_gantry_020_125", [20, 35, 50, 65, 80, 95, 110, 125]),
    ("08_maxspan", [0, 10, 20, 30, 40, 50, 60, 180]),
    ("12_maxspan", [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 180]),
    ("19_all_000_180", list(range(0, 181, 10))),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nested DA3 on representative view subsets across motion states.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include", nargs="+", help="Optional subset names to run.")
    parser.add_argument(
        "--pose-mode",
        choices=["auto", "known", "predicted"],
        default="auto",
        help="auto: known poses for >=4 views; known: pass poses for all runs; predicted: never pass extrinsics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    groups = _group_by_motion_and_angle(metadata["frames"])
    intrinsics_matrix = np.asarray(metadata["intrinsics"]["matrix"], dtype=np.float32)

    specs = [(name, angles) for name, angles in SUBSET_SPECS if args.include is None or name in args.include]
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    summary = {
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "pose_mode": args.pose_mode,
        "sequence_dir": str(args.sequence_dir),
        "runs": [],
    }

    for subset_name, angles in specs:
        view_count = len(angles)
        for motion_mm, frame_by_angle in groups.items():
            selected = [frame_by_angle[float(angle)] for angle in angles]
            run_name = f"{subset_name}_motion_{motion_mm:+07.2f}mm".replace(".", "p").replace("+", "p").replace("-", "m")
            run_dir = args.out / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            image_paths = [str(args.sequence_dir / frame["rgb_path"]) for frame in selected]
            intrinsics = np.repeat(intrinsics_matrix[None, :, :], view_count, axis=0)
            extrinsics = np.asarray([frame["world_to_camera"] for frame in selected], dtype=np.float32)
            if args.pose_mode == "known":
                use_known_poses = True
            elif args.pose_mode == "predicted":
                use_known_poses = False
            else:
                use_known_poses = view_count >= 4

            print(f"Running {run_name}: {view_count} view(s), motion {motion_mm:g} mm", flush=True)
            with torch.inference_mode():
                prediction = model.inference(
                    image_paths,
                    extrinsics=extrinsics if use_known_poses else None,
                    intrinsics=intrinsics,
                    align_to_input_ext_scale=use_known_poses,
                    process_res=args.process_res,
                    process_res_method="upper_bound_resize",
                    export_dir=None,
                )

            run_frames = []
            pred_extrinsics_path = None
            pred_intrinsics_path = None
            if prediction.extrinsics is not None:
                pred_extrinsics_path = "pred_extrinsics_w2c.npy"
                np.save(run_dir / pred_extrinsics_path, prediction.extrinsics.astype(np.float32))
            if prediction.intrinsics is not None:
                pred_intrinsics_path = "pred_intrinsics.npy"
                np.save(run_dir / pred_intrinsics_path, prediction.intrinsics.astype(np.float32))
            for idx, frame in enumerate(selected):
                stem = frame["stem"]
                depth = prediction.depth[idx].astype(np.float32)
                np.save(run_dir / f"{stem}.npy", depth)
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
                    "name": subset_name,
                    "view_count": view_count,
                    "angles_deg": angles,
                    "motion_mm": motion_mm,
                    "run_dir": str(run_dir),
                    "use_known_poses": use_known_poses,
                    "pred_extrinsics_w2c_path": pred_extrinsics_path,
                    "pred_intrinsics_path": pred_intrinsics_path,
                    "prediction_depth_shape": list(prediction.depth.shape),
                    "frames": run_frames,
                }
            )

    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote motion subset outputs to {args.out}", flush=True)


def _group_by_motion_and_angle(frames: list[dict]) -> dict[float, dict[float, dict]]:
    groups: dict[float, dict[float, dict]] = {}
    for frame in frames:
        groups.setdefault(float(frame["motion_mm"]), {})[float(frame["angle_deg"])] = frame
    return dict(sorted(groups.items()))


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
