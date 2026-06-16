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
    parser = argparse.ArgumentParser(description="Run DA3Nested predicted intrinsics/extrinsics on real cube stereo pairs.")
    parser.add_argument("--pairs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=392)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-inliers", type=int, default=80)
    parser.add_argument("--image-mode", choices=["source", "rectified"], default="source")
    parser.add_argument("--include", nargs="+", help="Optional pair names to include.")
    parser.add_argument("--use-ray-pose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs_meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    pairs = []
    for pair in pairs_meta["pairs"]:
        if args.include and pair["name"] not in args.include:
            continue
        if int(pair.get("fundamental_inliers", 0)) < args.min_inliers:
            continue
        pairs.append(pair)
    if not pairs:
        raise RuntimeError("No pairs selected. Lower --min-inliers or pass --include.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model_dir} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model_dir)
    model = model.to(device=device).eval()

    rows = []
    for pair in pairs:
        run_dir = args.out / pair["name"]
        run_dir.mkdir(parents=True, exist_ok=True)
        if args.image_mode == "source":
            image_paths = [pair["left_file_source"], pair["right_file_source"]]
            image_labels = ["source_left", "source_right"]
        else:
            image_paths = [pair["left_file"], pair["right_file"]]
            image_labels = ["rectified_left", "rectified_right"]
        print(f"Running {pair['name']} ({args.image_mode})...", flush=True)
        with torch.inference_mode():
            prediction = model.inference(
                image_paths,
                extrinsics=None,
                intrinsics=None,
                align_to_input_ext_scale=False,
                process_res=args.process_res,
                process_res_method="upper_bound_resize",
                use_ray_pose=args.use_ray_pose,
                export_dir=None,
            )
        pred_intrinsics = prediction.intrinsics
        pred_extrinsics = prediction.extrinsics
        if pred_intrinsics is not None:
            np.save(run_dir / "pred_intrinsics.npy", pred_intrinsics.astype(np.float32))
        if pred_extrinsics is not None:
            np.save(run_dir / "pred_extrinsics_w2c.npy", pred_extrinsics.astype(np.float32))
        frame_rows = []
        for idx, label in enumerate(image_labels):
            depth = prediction.depth[idx].astype(np.float32)
            np.save(run_dir / f"{label}_depth.npy", depth)
            _save_depth_vis(run_dir / f"{label}_depth_vis.png", depth)
            frame_rows.append(
                {
                    "label": label,
                    "image_path": image_paths[idx],
                    "pred_depth_path": f"{label}_depth.npy",
                    "pred_depth_vis_path": f"{label}_depth_vis.png",
                    "pred_intrinsics": pred_intrinsics[idx].tolist() if pred_intrinsics is not None else None,
                    "pred_extrinsics_w2c": pred_extrinsics[idx].tolist() if pred_extrinsics is not None else None,
                }
            )
        pose_metrics = _pose_metrics(pred_extrinsics) if pred_extrinsics is not None else {}
        intr_metrics = _intrinsic_metrics(pred_intrinsics) if pred_intrinsics is not None else {}
        _save_debug_panel(run_dir, image_paths, image_labels)
        rows.append(
            {
                "name": pair["name"],
                "image_mode": args.image_mode,
                "fundamental_inliers": pair.get("fundamental_inliers"),
                "ratio_matches": pair.get("ratio_matches"),
                "pair_dir": pair.get("pair_dir"),
                "run_dir": str(run_dir),
                "prediction_depth_shape": list(prediction.depth.shape),
                **pose_metrics,
                **intr_metrics,
                "frames": frame_rows,
            }
        )

    summary = {
        "pairs_dir": str(args.pairs_dir),
        "model_dir": args.model_dir,
        "device": str(device),
        "process_res": args.process_res,
        "image_mode": args.image_mode,
        "use_ray_pose": args.use_ray_pose,
        "selection": {
            "min_inliers": args.min_inliers,
            "selected_pair_count": len(rows),
            "note": "Extrinsics are model-derived and only defined up to arbitrary similarity scale/orientation.",
        },
        "rows": rows,
    }
    (args.out / "da3_real_stereo_pair_pose_summary.json").write_text(json.dumps(summary, indent=2))
    _plot_pose_summary(rows, args.out / "da3_real_stereo_pair_pose_summary.png")
    print(json.dumps({**summary, "rows": [{k: v for k, v in row.items() if k != "frames"} for row in rows]}, indent=2))


def _pose_metrics(extrinsics: np.ndarray) -> dict:
    ext = np.asarray(extrinsics, dtype=np.float64)
    if ext.shape[-2:] == (3, 4):
        mats = np.repeat(np.eye(4)[None], ext.shape[0], axis=0)
        mats[:, :3, :4] = ext
    elif ext.shape[-2:] == (4, 4):
        mats = ext
    else:
        return {"pose_metric_error": f"Unexpected extrinsics shape {ext.shape}"}
    centers = []
    rotations = []
    for w2c in mats:
        r = w2c[:3, :3]
        t = w2c[:3, 3]
        centers.append((-r.T @ t).tolist())
        rotations.append(r)
    centers_arr = np.asarray(centers, dtype=np.float64)
    rel = mats[1] @ np.linalg.inv(mats[0])
    trace = np.clip((np.trace(rel[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return {
        "pred_camera_centers": centers,
        "pred_baseline_units": float(np.linalg.norm(centers_arr[1] - centers_arr[0])),
        "pred_relative_rotation_deg": float(np.degrees(np.arccos(trace))),
        "pred_left_to_right_w2c": rel[:3, :4].tolist(),
    }


def _intrinsic_metrics(intrinsics: np.ndarray) -> dict:
    intr = np.asarray(intrinsics, dtype=np.float64)
    rows = []
    for k in intr:
        rows.append(
            {
                "fx": float(k[0, 0]),
                "fy": float(k[1, 1]),
                "cx": float(k[0, 2]),
                "cy": float(k[1, 2]),
            }
        )
    return {
        "pred_intrinsic_summary": rows,
        "pred_fx_mean": float(np.mean([r["fx"] for r in rows])),
        "pred_fy_mean": float(np.mean([r["fy"] for r in rows])),
    }


def _save_depth_vis(path: Path, depth: np.ndarray) -> None:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def _save_debug_panel(run_dir: Path, image_paths: list[str], labels: list[str]) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), dpi=130)
    for idx, (image_path, label) in enumerate(zip(image_paths, labels)):
        axs[0, idx].imshow(Image.open(image_path).convert("RGB"))
        axs[0, idx].set_title(label)
        axs[0, idx].axis("off")
        axs[1, idx].imshow(Image.open(run_dir / f"{label}_depth_vis.png").convert("RGB"))
        axs[1, idx].set_title(f"{label} DA3 depth")
        axs[1, idx].axis("off")
    fig.tight_layout()
    fig.savefig(run_dir / "debug_panel.png")
    plt.close(fig)


def _plot_pose_summary(rows: list[dict], path: Path) -> None:
    labels = [row["name"].replace("real_left_", "").replace("_right_", "-") for row in rows]
    x = np.arange(len(rows))
    baselines = [row.get("pred_baseline_units", np.nan) for row in rows]
    rotations = [row.get("pred_relative_rotation_deg", np.nan) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=150)
    axes[0].bar(x, baselines)
    axes[0].set_title("Predicted baseline")
    axes[0].set_ylabel("DA3 arbitrary units")
    axes[1].bar(x, rotations)
    axes[1].set_title("Predicted relative rotation")
    axes[1].set_ylabel("degrees")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
