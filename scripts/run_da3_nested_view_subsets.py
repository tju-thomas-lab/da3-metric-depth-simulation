#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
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
    parser = argparse.ArgumentParser(description="Run nested DA3 on selected view subsets from one static sequence.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--view-counts", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 19])
    parser.add_argument("--subset-strategies", nargs="+", default=["even", "adjacent", "maxspan"])
    parser.add_argument("--sample-combos", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.sequence_dir / "metadata.json").read_text())
    frames = sorted(metadata["frames"], key=lambda f: f["angle_deg"])
    intrinsics_matrix = np.asarray(metadata["intrinsics"]["matrix"], dtype=np.float32)
    subsets = _build_subsets(frames, args.view_counts, args.subset_strategies, args.sample_combos)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    summary = {
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "sequence_dir": str(args.sequence_dir),
        "runs": [],
    }

    for subset in subsets:
        selected = [frames[i] for i in subset["indices"]]
        run_name = subset["name"]
        run_dir = args.out / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        image_paths = [str(args.sequence_dir / frame["rgb_path"]) for frame in selected]
        intrinsics = np.repeat(intrinsics_matrix[None, :, :], len(selected), axis=0)
        extrinsics = np.asarray([frame["world_to_camera"] for frame in selected], dtype=np.float32)
        use_known_poses = len(selected) >= 4

        print(f"Running {run_name}: {len(selected)} views {subset['angles_deg']}", flush=True)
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
                **subset,
                "run_dir": str(run_dir),
                "use_known_poses": use_known_poses,
                "prediction_depth_shape": list(prediction.depth.shape),
                "frames": run_frames,
            }
        )

    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote nested subset outputs to {args.out}", flush=True)


def _build_subsets(frames: list[dict], view_counts: list[int], strategies: list[str], sample_combos: int) -> list[dict]:
    n = len(frames)
    seen = set()
    subsets = []
    for k in view_counts:
        if k > n:
            continue
        candidates: list[tuple[str, tuple[int, ...]]] = []
        if k == 1:
            for idx in range(n):
                candidates.append((f"single_{idx:02d}", (idx,)))
        if k == 2:
            candidates.extend(
                [
                    ("pair_near_start", (0, 1)),
                    ("pair_mid", (n // 2 - 1, n // 2)),
                    ("pair_near_end", (n - 2, n - 1)),
                    ("pair_wide", (0, n - 1)),
                ]
            )
        if "even" in strategies:
            idx = tuple(np.rint(np.linspace(0, n - 1, k)).astype(int).tolist())
            candidates.append(("even", idx))
        if "adjacent" in strategies:
            for start in range(0, n - k + 1, max(1, k)):
                candidates.append((f"adjacent_{start:02d}", tuple(range(start, start + k))))
        if "maxspan" in strategies:
            candidates.append(("maxspan", tuple(list(range(k - 1)) + [n - 1]) if k > 1 else (0,)))
        if "sample" in strategies:
            all_combos = list(combinations(range(n), k))
            step = max(1, len(all_combos) // max(sample_combos, 1))
            for combo_idx, combo in enumerate(all_combos[::step][:sample_combos]):
                candidates.append((f"sample_{combo_idx:02d}", combo))
        for strategy, idx in candidates:
            idx = tuple(dict.fromkeys(idx))
            if len(idx) != k:
                continue
            key = (k, idx)
            if key in seen:
                continue
            seen.add(key)
            angles = [float(frames[i]["angle_deg"]) for i in idx]
            span = max(angles) - min(angles)
            gaps = np.diff(sorted(angles))
            subsets.append(
                {
                    "name": f"views_{k:02d}_{strategy}",
                    "view_count": k,
                    "strategy": strategy,
                    "indices": list(idx),
                    "angles_deg": angles,
                    "angle_span_deg": float(span),
                    "mean_angle_gap_deg": float(np.mean(gaps)) if gaps.size else 0.0,
                    "min_angle_gap_deg": float(np.min(gaps)) if gaps.size else 0.0,
                    "max_angle_gap_deg": float(np.max(gaps)) if gaps.size else 0.0,
                }
            )
    return subsets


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
