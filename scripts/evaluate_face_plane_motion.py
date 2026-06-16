#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from da3_metric_sim.geometry import intrinsics_from_metadata, pose_from_metadata_frame
from da3_metric_sim.metrics import load_depth_m, resize_depth_to_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cube-face plane motion from DA3 predicted depth.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--motion-subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subset", default="08_gantry_020_125")
    parser.add_argument("--face", choices=["z+", "z-", "x+", "x-", "y+", "y-"], default="z+")
    parser.add_argument("--min-pixels", type=int, default=80)
    parser.add_argument("--center-x-m", type=float, default=0.0)
    parser.add_argument("--center-y-m", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    run_meta = json.loads((args.motion_subset_dir / "metadata.json").read_text())
    intrinsics = intrinsics_from_metadata(seq_meta)
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}
    face_axis, face_sign = _parse_face(args.face)

    points = []
    debug_rows = []
    for run in run_meta["runs"]:
        if run["name"] != args.subset:
            continue
        per_view = []
        for pred_frame in run["frames"]:
            frame = frame_by_stem[pred_frame["stem"]]
            mask = np.asarray(Image.open(args.sequence_dir / frame["mask_path"]).convert("L")) > 0
            face_mask = mask & _normal_face_mask(args.sequence_dir / f"{frame['stem']}_normal.png", face_axis, face_sign)
            if int(face_mask.sum()) < args.min_pixels:
                continue
            depth = load_depth_m(Path(run["run_dir"]) / pred_frame["pred_depth_m_path"])
            depth = resize_depth_to_shape(depth, mask.shape)
            world = _masked_depth_to_world(depth, face_mask, intrinsics, pose_from_metadata_frame(frame))
            if len(world) < args.min_pixels:
                continue
            plane = _fit_z_plane(world)
            z_at_center = float(plane[0] * args.center_x_m + plane[1] * args.center_y_m + plane[2])
            residual_mm = float(np.sqrt(np.mean((world[:, 2] - (world[:, :2] @ plane[:2] + plane[2])) ** 2)) * 1000.0)
            per_view.append(z_at_center)
            debug_rows.append(
                {
                    "motion_mm": float(run["motion_mm"]),
                    "stem": pred_frame["stem"],
                    "angle_deg": float(pred_frame["angle_deg"]),
                    "face_pixels": int(face_mask.sum()),
                    "fit_points": int(len(world)),
                    "plane_z_at_center_m": z_at_center,
                    "plane_rms_residual_mm": residual_mm,
                }
            )
        if per_view:
            points.append(
                {
                    "motion_mm": float(run["motion_mm"]),
                    "estimated_axis_m": float(np.median(per_view)),
                    "per_view_axis_m": [float(v) for v in per_view],
                    "used_view_count": len(per_view),
                }
            )

    points = sorted(points, key=lambda p: p["motion_mm"])
    scored = _score_points(points)
    summary = {
        "sequence_dir": str(args.sequence_dir),
        "motion_subset_dir": str(args.motion_subset_dir),
        "subset": args.subset,
        "face": args.face,
        "method": "oracle simulator-normal face mask; fit z = ax + by + c to DA3 backprojected face points; estimate z at cube x/y center; median across usable views",
        "min_pixels": args.min_pixels,
        **scored,
        "debug_rows": debug_rows,
    }
    (args.out / "face_plane_motion.json").write_text(json.dumps(summary, indent=2))
    _plot_curve(scored, args.out / "face_plane_motion_curve.png", args.face)
    _plot_used_views(points, args.out / "face_plane_used_views.png", args.face)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"points", "debug_rows"}}, indent=2))


def _parse_face(face: str) -> tuple[int, int]:
    return "xyz".index(face[0]), 1 if face[1] == "+" else -1


def _normal_face_mask(path: Path, axis: int, sign: int) -> np.ndarray:
    normal_rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    normal = normal_rgb / 127.5 - 1.0
    return normal[..., axis] * sign > 0.85


def _masked_depth_to_world(depth_m, mask, intrinsics, pose) -> np.ndarray:
    ys, xs = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0))
    z = depth_m[ys, xs].astype(np.float64)
    camera = np.stack(
        [
            (xs.astype(np.float64) - intrinsics.cx) / intrinsics.fx * z,
            (ys.astype(np.float64) - intrinsics.cy) / intrinsics.fy * z,
            z,
            np.ones_like(z),
        ],
        axis=1,
    )
    world = camera @ pose.camera_to_world.T
    return world[:, :3]


def _fit_z_plane(world: np.ndarray) -> np.ndarray:
    a = np.column_stack([world[:, 0], world[:, 1], np.ones(len(world))])
    coeff, *_ = np.linalg.lstsq(a, world[:, 2], rcond=None)
    return coeff


def _score_points(points: list[dict]) -> dict:
    baseline = next(p["estimated_axis_m"] for p in points if abs(p["motion_mm"]) < 1e-9)
    true = []
    measured = []
    errors = []
    for point in points:
        y = (point["estimated_axis_m"] - baseline) * 1000.0
        err = y - point["motion_mm"]
        point["measured_motion_mm"] = float(y)
        point["motion_error_mm"] = float(err)
        true.append(point["motion_mm"])
        measured.append(y)
        if abs(point["motion_mm"]) > 1e-9:
            errors.append(err)
    true_arr = np.asarray(true, dtype=np.float64)
    meas_arr = np.asarray(measured, dtype=np.float64)
    slope, intercept = np.polyfit(true_arr, meas_arr, 1)
    fitted = (meas_arr - intercept) / slope
    residual = fitted - true_arr
    nonzero = np.abs(true_arr) > 1e-9
    loo = _loocv_residual(true_arr, meas_arr)
    ss_res = float(np.sum((meas_arr - (slope * true_arr + intercept)) ** 2))
    ss_tot = float(np.sum((meas_arr - np.mean(meas_arr)) ** 2))
    return {
        "point_count": len(points),
        "raw_nonzero_mae_mm": float(np.mean(np.abs(np.asarray(errors, dtype=np.float64)))),
        "slope": float(slope),
        "intercept_mm": float(intercept),
        "r2": float(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0),
        "calibrated_nonzero_mae_mm": float(np.mean(np.abs(residual[nonzero]))),
        "loocv_calibrated_nonzero_mae_mm": float(np.mean(np.abs(loo[nonzero]))),
        "points": points,
    }


def _loocv_residual(true_arr: np.ndarray, meas_arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(true_arr)
    for idx in range(len(true_arr)):
        keep = np.ones(len(true_arr), dtype=bool)
        keep[idx] = False
        slope, intercept = np.polyfit(true_arr[keep], meas_arr[keep], 1)
        out[idx] = (meas_arr[idx] - intercept) / slope - true_arr[idx]
    return out


def _plot_curve(scored: dict, path: Path, face: str) -> None:
    pts = scored["points"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    ax.plot([-10, 10], [-10, 10], color="black", linewidth=1.1, label="Ideal")
    ax.plot(
        [p["motion_mm"] for p in pts],
        [p["measured_motion_mm"] for p in pts],
        marker="o",
        label=f"{face} plane",
    )
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Measured world-z motion (mm)")
    ax.set_title("Oracle face-plane motion estimator")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_used_views(points: list[dict], path: Path, face: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    ax.plot([p["motion_mm"] for p in points], [p["used_view_count"] for p in points], marker="o")
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Views used")
    ax.set_title(f"Usable {face} face views per motion state")
    ax.set_ylim(0, max([p["used_view_count"] for p in points] + [1]) + 1)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
