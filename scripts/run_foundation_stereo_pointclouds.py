#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from omegaconf import OmegaConf


FOUNDATION_DIR = Path("/mnt/d/_PROJECTS/FoundationStereo")
sys.path.insert(0, str(FOUNDATION_DIR))

from core.foundation_stereo import FoundationStereo  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from Utils import depth2xyzmap, set_seed, toOpen3dCloud, vis_disparity  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create bootstrap point clouds from IMU-selected FoundationStereo pairs.")
    parser.add_argument("--pairs-dir", type=Path, default=Path("outputs/foundation_stereo_imu_angle_pairs_T5_close"))
    parser.add_argument("--da3-summary", type=Path, default=Path("outputs/da3_imu_angle_close_intrinsics_T5_source_all/da3_real_stereo_pair_pose_summary.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/foundation_stereo_imu_angle_pointclouds_T5_close"))
    parser.add_argument("--ckpt", type=Path, default=Path("/mnt/d/_PROJECTS/FoundationStereo/pretrained_models/11-33-40/model_best_bp2.pth"))
    parser.add_argument("--include", nargs="+", default=["imu_delta_p001p0deg_f2439_f2452", "imu_delta_p003p0deg_f2355_f2373", "imu_delta_p005p0deg_f2409_f2439"])
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--valid-iters", type=int, default=8)
    parser.add_argument("--camera-radius-m", type=float, default=1.0, help="Assumed camera orbit radius for baseline = 2Rsin(delta/2).")
    parser.add_argument("--z-min", type=float, default=0.15)
    parser.add_argument("--z-max", type=float, default=5.0)
    parser.add_argument("--max-points", type=int, default=350000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs_meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    da3_rows = {row["name"]: row for row in json.loads(args.da3_summary.read_text())["rows"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.ckpt, device, args.valid_iters)

    rows = []
    for pair in pairs_meta["pairs"]:
        if args.include and pair["name"] not in args.include:
            continue
        if pair["name"] not in da3_rows:
            print(f"Skipping {pair['name']}: no DA3 intrinsics row", flush=True)
            continue
        print(f"Pointcloud {pair['name']}...", flush=True)
        row = _run_pair(args, pair, da3_rows[pair["name"]], model, device)
        rows.append(row)

    summary = {
        "pairs_dir": str(args.pairs_dir),
        "da3_summary": str(args.da3_summary),
        "ckpt": str(args.ckpt),
        "scale": args.scale,
        "valid_iters": args.valid_iters,
        "camera_radius_m_assumed": args.camera_radius_m,
        "baseline_model": "baseline_m = 2 * camera_radius_m * sin(abs(delta_angle_deg)/2)",
        "warning": "Bootstrap point clouds. DA3 intrinsics, uncalibrated rectification, and assumed camera radius are not physical calibration.",
        "rows": rows,
    }
    (args.out / "pointcloud_summary.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(args.out, rows)
    print(json.dumps(summary, indent=2))


def _load_model(ckpt: Path, device: torch.device, valid_iters: int) -> FoundationStereo:
    set_seed(0)
    cfg = OmegaConf.load(ckpt.parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = valid_iters
    model = FoundationStereo(cfg)
    data = torch.load(ckpt, map_location=device)
    model.load_state_dict(data["model"])
    model.to(device).eval()
    torch.set_grad_enabled(False)
    return model


def _run_pair(args: argparse.Namespace, pair: dict, da3_row: dict, model: FoundationStereo, device: torch.device) -> dict:
    out_dir = args.out / pair["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    left = imageio.imread(pair["left_file"])
    right = imageio.imread(pair["right_file"])
    if args.scale != 1.0:
        left = cv2.resize(left, dsize=None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, dsize=None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
    h, w = left.shape[:2]

    img0 = torch.as_tensor(left).to(device).float()[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(right).to(device).float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0, img1 = padder.pad(img0, img1)
    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        disp = model.forward(img0, img1, iters=args.valid_iters, test_mode=True)
    disp = padder.unpad(disp.float()).detach().cpu().numpy().reshape(h, w).astype(np.float32)

    # FoundationStereo's point-cloud conversion needs K at the disparity output resolution.
    k = _da3_intrinsic_for_rectified_resolution(da3_row, output_w=w, output_h=h)
    baseline_m = 2.0 * args.camera_radius_m * np.sin(np.deg2rad(abs(float(pair["actual_delta_angle_deg"]))) / 2.0)
    valid_disp = np.isfinite(disp) & (disp > 0.05)
    depth = np.full_like(disp, np.nan, dtype=np.float32)
    depth[valid_disp] = (k[0, 0] * baseline_m / disp[valid_disp]).astype(np.float32)
    valid_depth = np.isfinite(depth) & (depth >= args.z_min) & (depth <= args.z_max)

    np.save(out_dir / "disparity_px.npy", disp)
    np.save(out_dir / "depth_meter_bootstrap.npy", depth)
    np.savetxt(out_dir / "K_da3_bootstrap_scaled.txt", k)
    (out_dir / "calibration_bootstrap.json").write_text(
        json.dumps(
            {
                "actual_delta_angle_deg": pair["actual_delta_angle_deg"],
                "camera_radius_m_assumed": args.camera_radius_m,
                "baseline_m": float(baseline_m),
                "K_output_resolution": k.tolist(),
                "output_resolution_wh": [w, h],
                "source": "DA3 intrinsics scaled to FoundationStereo output resolution; baseline from IMU angle and assumed radius.",
            },
            indent=2,
        )
    )

    xyz = depth2xyzmap(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), k, zmin=args.z_min)
    points = xyz[valid_depth]
    colors = left[valid_depth]
    if len(points) > args.max_points:
        idx = np.linspace(0, len(points) - 1, args.max_points).astype(np.int64)
        points = points[idx]
        colors = colors[idx]
    cloud = toOpen3dCloud(points, colors)
    o3d.io.write_point_cloud(str(out_dir / "cloud_bootstrap.ply"), cloud)

    disp_vis = vis_disparity(disp, invalid_thres=np.inf)
    imageio.imwrite(out_dir / "disparity_vis.png", disp_vis)
    _save_depth_vis(out_dir / "depth_vis.png", depth, valid_depth)
    _save_panel(out_dir / "debug_panel.png", left, disp_vis, depth, valid_depth)

    return {
        "name": pair["name"],
        "actual_delta_angle_deg": float(pair["actual_delta_angle_deg"]),
        "camera_radius_m_assumed": args.camera_radius_m,
        "baseline_m": float(baseline_m),
        "fundamental_inliers": int(pair["fundamental_inliers"]),
        "da3_pred_rotation_deg": float(da3_row["pred_relative_rotation_deg"]),
        "da3_fx_output": float(k[0, 0]),
        "da3_fy_output": float(k[1, 1]),
        "valid_depth_pixels": int(valid_depth.sum()),
        "point_count_saved": int(len(points)),
        "median_depth_m": float(np.nanmedian(depth[valid_depth])) if np.any(valid_depth) else None,
        "p05_depth_m": float(np.nanpercentile(depth[valid_depth], 5)) if np.any(valid_depth) else None,
        "p95_depth_m": float(np.nanpercentile(depth[valid_depth], 95)) if np.any(valid_depth) else None,
        "out_dir": str(out_dir),
        "cloud_path": str(out_dir / "cloud_bootstrap.ply"),
    }


def _da3_intrinsic_for_rectified_resolution(da3_row: dict, output_w: int, output_h: int) -> np.ndarray:
    ks = []
    for frame in da3_row["frames"]:
        ks.append(np.asarray(frame["pred_intrinsics"], dtype=np.float64))
    k = np.mean(np.stack(ks, axis=0), axis=0)
    # DA3 processed these real frames at 392x224. Scale to current rectified output.
    k[0, :] *= output_w / 392.0
    k[1, :] *= output_h / 224.0
    return k


def _save_depth_vis(path: Path, depth: np.ndarray, valid: np.ndarray) -> None:
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if np.any(valid):
        lo, hi = np.nanpercentile(depth[valid], [2, 98])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = (plt.get_cmap("viridis")(norm)[..., :3] * 255).astype(np.uint8)
        rgb[~valid] = 0
    imageio.imwrite(path, rgb)


def _save_panel(path: Path, left: np.ndarray, disp_vis: np.ndarray, depth: np.ndarray, valid: np.ndarray) -> None:
    depth_vis_path = path.parent / "_tmp_depth_vis.png"
    _save_depth_vis(depth_vis_path, depth, valid)
    depth_vis = imageio.imread(depth_vis_path)
    depth_vis_path.unlink(missing_ok=True)
    panel = np.concatenate([left, disp_vis, depth_vis], axis=1)
    imageio.imwrite(path, panel)


def _contact_sheet(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    images = [imageio.imread(Path(r["out_dir"]) / "debug_panel.png") for r in rows]
    max_w = max(img.shape[1] for img in images)
    padded = []
    for img in images:
        if img.shape[1] < max_w:
            pad = np.zeros((img.shape[0], max_w - img.shape[1], 3), dtype=img.dtype)
            img = np.concatenate([img, pad], axis=1)
        padded.append(img)
    imageio.imwrite(out_dir / "pointcloud_contact_sheet.png", np.concatenate(padded, axis=0))


if __name__ == "__main__":
    main()
