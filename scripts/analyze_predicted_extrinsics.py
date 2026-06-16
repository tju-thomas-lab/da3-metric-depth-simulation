#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze DA3 model-derived extrinsics against known simulator extrinsics.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--motion-subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    run_meta = json.loads((args.motion_subset_dir / "metadata.json").read_text())
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}

    rows = []
    for run in run_meta["runs"]:
        pred_path = run.get("pred_extrinsics_w2c_path")
        if not pred_path:
            continue
        pred_w2c = _as_4x4(np.load(Path(run["run_dir"]) / pred_path))
        true_w2c = _as_4x4(np.asarray([frame_by_stem[f["stem"]]["world_to_camera"] for f in run["frames"]], dtype=np.float64))
        row = _analyze_run(run, pred_w2c, true_w2c)
        rows.append(row)

    by_subset = _summarize_by_subset(rows)
    summary = {
        "sequence_dir": str(args.sequence_dir),
        "motion_subset_dir": str(args.motion_subset_dir),
        "analysis_note": (
            "Predicted extrinsics are arbitrary up to a global similarity transform. "
            "Each run is therefore aligned to simulator camera centers with Umeyama before residual errors are measured."
        ),
        "by_subset": by_subset,
        "runs": rows,
    }
    (args.out / "predicted_extrinsics_analysis.json").write_text(json.dumps(summary, indent=2))
    _plot_scale_stability(by_subset, args.out / "predicted_pose_scale_vs_motion.png")
    _plot_residuals(by_subset, args.out / "predicted_pose_residuals_by_subset.png")
    _plot_angle_errors(rows, args.out / "predicted_pose_angle_errors.png")
    print(json.dumps({"by_subset": by_subset}, indent=2))


def _as_4x4(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics
    if extrinsics.shape[-2:] == (3, 4):
        pad_shape = (*extrinsics.shape[:-2], 1, 4)
        pad = np.zeros(pad_shape, dtype=extrinsics.dtype)
        pad[..., 0, 3] = 1.0
        return np.concatenate([extrinsics, pad], axis=-2)
    raise ValueError(f"Expected extrinsics ending in 3x4 or 4x4, got {extrinsics.shape}")


def _analyze_run(run: dict, pred_w2c: np.ndarray, true_w2c: np.ndarray) -> dict:
    pred_c2w = np.linalg.inv(pred_w2c)
    true_c2w = np.linalg.inv(true_w2c)
    pred_centers = pred_c2w[:, :3, 3]
    true_centers = true_c2w[:, :3, 3]
    pred_forward = pred_c2w[:, :3, 2]
    true_forward = true_c2w[:, :3, 2]

    scale, rotation, translation = _umeyama(pred_centers, true_centers)
    aligned_centers = (scale * (rotation @ pred_centers.T)).T + translation
    aligned_forward = (rotation @ pred_forward.T).T

    center_errors_m = np.linalg.norm(aligned_centers - true_centers, axis=1)
    forward_errors_deg = _vector_angle_deg(aligned_forward, true_forward)
    angle_errors_deg = _orbit_angle_error(aligned_centers, true_centers)
    baseline_rel_errors_pct = _baseline_relative_errors_pct(pred_centers, true_centers, scale)

    return {
        "name": run["name"],
        "view_count": run["view_count"],
        "angles_deg": run["angles_deg"],
        "motion_mm": run["motion_mm"],
        "similarity_scale_m_per_pred_unit": float(scale),
        "similarity_translation_m": translation.tolist(),
        "center_rmse_mm": float(np.sqrt(np.mean(center_errors_m**2)) * 1000.0),
        "center_mean_abs_error_mm": float(np.mean(center_errors_m) * 1000.0),
        "center_max_error_mm": float(np.max(center_errors_m) * 1000.0),
        "orbit_angle_rmse_deg": float(np.sqrt(np.mean(angle_errors_deg**2))),
        "orbit_angle_mean_abs_error_deg": float(np.mean(np.abs(angle_errors_deg))),
        "forward_axis_rmse_deg": float(np.sqrt(np.mean(forward_errors_deg**2))),
        "forward_axis_mean_abs_error_deg": float(np.mean(np.abs(forward_errors_deg))),
        "baseline_mean_abs_relative_error_pct": float(np.mean(np.abs(baseline_rel_errors_pct))),
        "per_view": [
            {
                "angle_deg": float(angle),
                "center_error_mm": float(center_err * 1000.0),
                "orbit_angle_error_deg": float(angle_err),
                "forward_axis_error_deg": float(forward_err),
            }
            for angle, center_err, angle_err, forward_err in zip(
                run["angles_deg"],
                center_errors_m,
                angle_errors_deg,
                forward_errors_deg,
            )
        ],
    }


def _umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mu_source = source.mean(axis=0)
    mu_target = target.mean(axis=0)
    src = source - mu_source
    tgt = target - mu_target
    cov = (tgt.T @ src) / len(source)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1
    rotation = u @ np.diag(d) @ vt
    var_source = np.mean(np.sum(src**2, axis=1))
    scale = float(np.sum(s * d) / max(var_source, 1e-12))
    translation = mu_target - scale * (rotation @ mu_source)
    return scale, rotation, translation


def _vector_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    dot = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return np.rad2deg(np.arccos(dot))


def _orbit_angle_error(aligned_centers: np.ndarray, true_centers: np.ndarray) -> np.ndarray:
    pred_angle = np.rad2deg(np.arctan2(aligned_centers[:, 1], aligned_centers[:, 0]))
    true_angle = np.rad2deg(np.arctan2(true_centers[:, 1], true_centers[:, 0]))
    return ((pred_angle - true_angle + 180.0) % 360.0) - 180.0


def _baseline_relative_errors_pct(pred_centers: np.ndarray, true_centers: np.ndarray, scale: float) -> np.ndarray:
    errors = []
    for i in range(len(pred_centers)):
        for j in range(i + 1, len(pred_centers)):
            pred_d = np.linalg.norm(pred_centers[i] - pred_centers[j]) * scale
            true_d = np.linalg.norm(true_centers[i] - true_centers[j])
            if true_d > 1e-9:
                errors.append((pred_d - true_d) / true_d * 100.0)
    return np.asarray(errors, dtype=np.float64)


def _summarize_by_subset(rows: list[dict]) -> dict:
    out = {}
    for name in sorted({row["name"] for row in rows}):
        vals = sorted([row for row in rows if row["name"] == name], key=lambda r: r["motion_mm"])
        scales = np.asarray([row["similarity_scale_m_per_pred_unit"] for row in vals], dtype=np.float64)
        center_rmse = np.asarray([row["center_rmse_mm"] for row in vals], dtype=np.float64)
        angle_rmse = np.asarray([row["orbit_angle_rmse_deg"] for row in vals], dtype=np.float64)
        forward_rmse = np.asarray([row["forward_axis_rmse_deg"] for row in vals], dtype=np.float64)
        baseline = np.asarray([row["baseline_mean_abs_relative_error_pct"] for row in vals], dtype=np.float64)
        out[name] = {
            "view_count": vals[0]["view_count"],
            "angles_deg": vals[0]["angles_deg"],
            "motions_mm": [row["motion_mm"] for row in vals],
            "scale_mean_m_per_pred_unit": float(np.mean(scales)),
            "scale_sd_m_per_pred_unit": float(np.std(scales, ddof=0)),
            "scale_cv_pct": float(np.std(scales, ddof=0) / max(abs(np.mean(scales)), 1e-12) * 100.0),
            "center_rmse_mean_mm": float(np.mean(center_rmse)),
            "center_rmse_sd_mm": float(np.std(center_rmse, ddof=0)),
            "orbit_angle_rmse_mean_deg": float(np.mean(angle_rmse)),
            "forward_axis_rmse_mean_deg": float(np.mean(forward_rmse)),
            "baseline_mean_abs_relative_error_pct": float(np.mean(baseline)),
            "runs": vals,
        }
    return out


def _plot_scale_stability(by_subset: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for name, row in by_subset.items():
        motions = [run["motion_mm"] for run in row["runs"]]
        scales = [run["similarity_scale_m_per_pred_unit"] for run in row["runs"]]
        ax.plot(motions, scales, marker="o", label=f"{row['view_count']}v {name}")
    ax.set_xlabel("Commanded world-z motion (mm)")
    ax.set_ylabel("Similarity scale to simulator frame")
    ax.set_title("Model-derived extrinsic scale stability")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_residuals(by_subset: dict, path: Path) -> None:
    names = list(by_subset)
    x = np.arange(len(names))
    labels = [f"{by_subset[name]['view_count']}v\n{name.split('_', 1)[1]}" for name in names]
    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax1.bar(x - 0.18, [by_subset[name]["center_rmse_mean_mm"] for name in names], 0.36, label="Center RMSE (mm)")
    ax1.set_ylabel("Aligned center RMSE (mm)")
    ax1.grid(True, axis="y", alpha=0.25)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, [by_subset[name]["orbit_angle_rmse_mean_deg"] for name in names], 0.36, label="Orbit angle RMSE (deg)", color="#c15a2c")
    ax2.set_ylabel("Orbit angle RMSE (deg)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_title("Residual predicted-extrinsic errors after best similarity alignment")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_angle_errors(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    for row in sorted(rows, key=lambda r: (r["view_count"], r["motion_mm"])):
        if abs(row["motion_mm"]) > 1e-9:
            continue
        angles = [v["angle_deg"] for v in row["per_view"]]
        errors = [v["orbit_angle_error_deg"] for v in row["per_view"]]
        ax.plot(angles, errors, marker="o", label=f"{row['view_count']}v {row['name']}")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("True camera orbit angle (deg)")
    ax.set_ylabel("Aligned predicted orbit-angle error (deg)")
    ax.set_title("Per-view orbit angle error at 0 mm motion")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
