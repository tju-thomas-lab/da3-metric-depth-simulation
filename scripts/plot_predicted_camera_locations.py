#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot DA3 predicted camera centers against simulator ground truth.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--motion-subset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subset", default="08_gantry_020_125")
    parser.add_argument("--motion-mm", type=float, default=0.0)
    parser.add_argument("--title", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seq_meta = json.loads((args.sequence_dir / "metadata.json").read_text())
    run_meta = json.loads((args.motion_subset_dir / "metadata.json").read_text())
    frame_by_stem = {frame["stem"]: frame for frame in seq_meta["frames"]}

    run = _select_run(run_meta["runs"], args.subset, args.motion_mm)
    pred_path = run.get("pred_extrinsics_w2c_path")
    if not pred_path:
        raise ValueError(f"Run {run['name']} motion {run['motion_mm']} has no predicted extrinsics path")

    pred_w2c = _as_4x4(np.load(Path(run["run_dir"]) / pred_path))
    true_w2c = _as_4x4(np.asarray([frame_by_stem[f["stem"]]["world_to_camera"] for f in run["frames"]], dtype=np.float64))
    pred_c2w = np.linalg.inv(pred_w2c)
    true_c2w = np.linalg.inv(true_w2c)
    pred_centers = pred_c2w[:, :3, 3]
    true_centers = true_c2w[:, :3, 3]
    pred_forward = pred_c2w[:, :3, 2]
    true_forward = true_c2w[:, :3, 2]

    scale, rotation, translation = _umeyama(pred_centers, true_centers)
    aligned_centers = (scale * (rotation @ pred_centers.T)).T + translation
    aligned_forward = (rotation @ pred_forward.T).T

    center_errors_mm = np.linalg.norm(aligned_centers - true_centers, axis=1) * 1000.0
    forward_errors_deg = _vector_angle_deg(aligned_forward, true_forward)
    summary = {
        "subset": run["name"],
        "motion_mm": run["motion_mm"],
        "angles_deg": run["angles_deg"],
        "scale_m_per_pred_unit": scale,
        "center_rmse_mm": float(np.sqrt(np.mean(center_errors_mm**2))),
        "center_mean_abs_error_mm": float(np.mean(center_errors_mm)),
        "center_max_error_mm": float(np.max(center_errors_mm)),
        "forward_axis_rmse_deg": float(np.sqrt(np.mean(forward_errors_deg**2))),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    _plot(args.out, true_centers, aligned_centers, run["angles_deg"], center_errors_mm, args.title, run["motion_mm"])
    print(json.dumps(summary, indent=2))


def _select_run(runs: list[dict], subset: str, motion_mm: float) -> dict:
    candidates = [run for run in runs if run["name"] == subset and abs(float(run["motion_mm"]) - motion_mm) < 1e-9]
    if not candidates:
        raise ValueError(f"No run found for subset={subset!r}, motion_mm={motion_mm}")
    return candidates[0]


def _as_4x4(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics
    if extrinsics.shape[-2:] == (3, 4):
        pad = np.zeros((*extrinsics.shape[:-2], 1, 4), dtype=extrinsics.dtype)
        pad[..., 0, 3] = 1.0
        return np.concatenate([extrinsics, pad], axis=-2)
    raise ValueError(f"Expected 3x4 or 4x4 extrinsics, got {extrinsics.shape}")


def _umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    mu_source = source.mean(axis=0)
    mu_target = target.mean(axis=0)
    src = source - mu_source
    tgt = target - mu_target
    cov = (tgt.T @ src) / len(source)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1.0
    rotation = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / max(np.mean(np.sum(src**2, axis=1)), 1e-12))
    translation = mu_target - scale * (rotation @ mu_source)
    return scale, rotation, translation


def _vector_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))


def _plot(
    path: Path,
    true_centers: np.ndarray,
    pred_centers: np.ndarray,
    angles_deg: list[float],
    center_errors_mm: np.ndarray,
    title: str,
    motion_mm: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=160)
    ax.plot(true_centers[:, 0], true_centers[:, 2], color="black", lw=1.2, alpha=0.55, label="True gantry arc")
    ax.plot(pred_centers[:, 0], pred_centers[:, 2], color="#c15a2c", lw=1.2, alpha=0.8, label="Aligned DA3 predicted arc")
    ax.scatter(true_centers[:, 0], true_centers[:, 2], s=42, color="#26737d", label="True camera centers", zorder=3)
    ax.scatter(pred_centers[:, 0], pred_centers[:, 2], s=42, color="#c15a2c", marker="x", label="DA3 predicted centers", zorder=4)

    for true, pred, angle, err in zip(true_centers, pred_centers, angles_deg, center_errors_mm):
        ax.plot([true[0], pred[0]], [true[2], pred[2]], color="#888888", lw=0.8, alpha=0.6)
        label_pos = true[[0, 2]] * 1.06
        ax.text(label_pos[0], label_pos[1], f"{angle:g}°", ha="center", va="center", fontsize=7)
        mid = (true[[0, 2]] + pred[[0, 2]]) / 2.0
        if err > 50:
            ax.text(mid[0], mid[1], f"{err:.0f} mm", fontsize=6, color="#6b3a25")

    ax.scatter([0], [0], marker="+", s=100, color="black", linewidths=1.5, label="Isocenter")
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World z / vertical (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{title or 'Predicted camera centers'}\nMotion {motion_mm:g} mm, gantry x-z plane")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
