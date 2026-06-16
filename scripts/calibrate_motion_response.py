#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit linear calibration curves to DA3 measured motion responses.")
    parser.add_argument("--curves", type=Path, required=True, help="motion_subset_curves.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include", nargs="+", help="Optional curve names for the calibration-curve figure.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.curves.read_text())
    rows = [_calibrate_curve(curve) for curve in data["curves"]]

    summary = {
        "source": str(args.curves),
        "model": "measured_motion_mm = slope * true_motion_mm + intercept_mm",
        "calibrated_inverse": "calibrated_true_motion_mm = (measured_motion_mm - intercept_mm) / slope",
        "metric_notes": [
            "raw_nonzero_mae_mm is the uncalibrated motion error over nonzero commanded motions.",
            "calibrated_nonzero_mae_mm is the residual after fitting and applying the inverse linear calibration on the same points.",
            "loocv_calibrated_nonzero_mae_mm is leave-one-motion-out residual and is a stricter estimate of calibration generalization.",
        ],
        "by_view_count": _summarize_by_view_count(rows),
        "rows": sorted(rows, key=lambda r: (r["view_count"], r["raw_nonzero_mae_mm"], r["name"])),
    }
    (args.out / "motion_calibration.json").write_text(json.dumps(summary, indent=2))

    figure_rows = _select_figure_rows(summary["rows"], args.include)
    _plot_calibration_curves(figure_rows, args.out / "motion_calibration_curves.png")
    _plot_raw_vs_calibrated(summary["rows"], args.out / "raw_vs_calibrated_motion_mae.png")
    _plot_by_view_count(summary, args.out / "calibrated_motion_error_by_view_count.png")

    printable = {
        "by_view_count": summary["by_view_count"],
        "best_rows": [
            {
                k: row[k]
                for k in [
                    "name",
                    "view_count",
                    "slope",
                    "intercept_mm",
                    "r2",
                    "raw_nonzero_mae_mm",
                    "calibrated_nonzero_mae_mm",
                    "loocv_calibrated_nonzero_mae_mm",
                ]
            }
            for row in sorted(summary["rows"], key=lambda r: r["calibrated_nonzero_mae_mm"])[:8]
        ],
    }
    print(json.dumps(printable, indent=2))


def _calibrate_curve(curve: dict) -> dict:
    points = sorted(curve["points"], key=lambda p: p["motion_mm"])
    true = np.asarray([p["motion_mm"] for p in points], dtype=np.float64)
    measured = np.asarray([p["measured_motion_mm"] for p in points], dtype=np.float64)
    slope, intercept = np.polyfit(true, measured, deg=1)
    fitted = slope * true + intercept
    ss_res = float(np.sum((measured - fitted) ** 2))
    ss_tot = float(np.sum((measured - float(np.mean(measured))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    raw_error = measured - true
    calibrated = _inverse_calibrate(measured, slope, intercept)
    calibrated_error = calibrated - true
    loocv_calibrated = _loocv_inverse_calibrate(true, measured)
    loocv_error = loocv_calibrated - true
    nonzero = np.abs(true) > 1e-9

    return {
        "name": curve["name"],
        "view_count": curve["view_count"],
        "angles_deg": curve["angles_deg"],
        "use_known_poses": curve["use_known_poses"],
        "slope": float(slope),
        "intercept_mm": float(intercept),
        "r2": float(r2),
        "raw_nonzero_mae_mm": float(np.mean(np.abs(raw_error[nonzero]))),
        "raw_nonzero_rmse_mm": float(np.sqrt(np.mean(raw_error[nonzero] ** 2))),
        "calibrated_nonzero_mae_mm": float(np.mean(np.abs(calibrated_error[nonzero]))),
        "calibrated_nonzero_rmse_mm": float(np.sqrt(np.mean(calibrated_error[nonzero] ** 2))),
        "loocv_calibrated_nonzero_mae_mm": float(np.mean(np.abs(loocv_error[nonzero]))),
        "loocv_calibrated_nonzero_rmse_mm": float(np.sqrt(np.mean(loocv_error[nonzero] ** 2))),
        "max_abs_calibrated_error_mm": float(np.max(np.abs(calibrated_error))),
        "points": [
            {
                **point,
                "calibrated_motion_mm": float(cal),
                "calibrated_motion_error_mm": float(err),
                "loocv_calibrated_motion_mm": float(loocv),
                "loocv_calibrated_motion_error_mm": float(loocv_err),
            }
            for point, cal, err, loocv, loocv_err in zip(
                points,
                calibrated,
                calibrated_error,
                loocv_calibrated,
                loocv_error,
            )
        ],
    }


def _inverse_calibrate(measured: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    if abs(slope) < 1e-9:
        return np.full_like(measured, np.nan)
    return (measured - intercept) / slope


def _loocv_inverse_calibrate(true: np.ndarray, measured: np.ndarray) -> np.ndarray:
    out = []
    for idx in range(len(true)):
        keep = np.arange(len(true)) != idx
        slope, intercept = np.polyfit(true[keep], measured[keep], deg=1)
        out.append(_inverse_calibrate(np.asarray([measured[idx]]), slope, intercept)[0])
    return np.asarray(out, dtype=np.float64)


def _summarize_by_view_count(rows: list[dict]) -> dict:
    out = {}
    for view_count in sorted({row["view_count"] for row in rows}):
        vals = [row for row in rows if row["view_count"] == view_count]
        out[str(view_count)] = {
            "curve_count": len(vals),
            "best_raw_nonzero_mae_mm": float(min(row["raw_nonzero_mae_mm"] for row in vals)),
            "best_calibrated_nonzero_mae_mm": float(min(row["calibrated_nonzero_mae_mm"] for row in vals)),
            "best_loocv_calibrated_nonzero_mae_mm": float(min(row["loocv_calibrated_nonzero_mae_mm"] for row in vals)),
            "median_calibrated_nonzero_mae_mm": float(np.median([row["calibrated_nonzero_mae_mm"] for row in vals])),
        }
    return out


def _select_figure_rows(rows: list[dict], include: list[str] | None) -> list[dict]:
    if include:
        by_name = {row["name"]: row for row in rows}
        return [by_name[name] for name in include if name in by_name]
    priority = [
        "01_single_050",
        "02_adjacent_050_060",
        "04_best_120_150",
        "06_adjacent_120_170",
        "08_adjacent_080_150",
        "12_maxspan",
        "19_all_000_180",
    ]
    by_name = {row["name"]: row for row in rows}
    return [by_name[name] for name in priority if name in by_name]


def _plot_calibration_curves(rows: list[dict], path: Path) -> None:
    cols = 2
    rows_n = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(8, max(3.0, 2.7 * rows_n)), dpi=150, sharex=True, sharey=False)
    axes = np.asarray(axes).reshape(-1)
    x_line = np.linspace(-5.5, 5.5, 100)
    for ax, row in zip(axes, rows):
        pts = sorted(row["points"], key=lambda p: p["motion_mm"])
        x = np.asarray([p["motion_mm"] for p in pts], dtype=np.float64)
        y = np.asarray([p["measured_motion_mm"] for p in pts], dtype=np.float64)
        ax.plot([-5.5, 5.5], [-5.5, 5.5], color="black", linewidth=1.0, label="Ideal y=x")
        ax.scatter(x, y, color="#26737d", s=28, label="Measured")
        ax.plot(x_line, row["slope"] * x_line + row["intercept_mm"], color="#c15a2c", linewidth=1.4, label="Fitted response")
        ax.set_title(
            f"{row['view_count']}v {row['name']}\n"
            f"slope={row['slope']:.2f}, cal MAE={row['calibrated_nonzero_mae_mm']:.2f} mm",
            fontsize=8,
        )
        ax.grid(True, alpha=0.25)
    for ax in axes[len(rows) :]:
        ax.axis("off")
    for ax in axes[-cols:]:
        ax.set_xlabel("True motion (mm)")
    for ax in axes[::cols]:
        ax.set_ylabel("Measured motion (mm)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Linear motion-response calibration curves", y=0.998)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_raw_vs_calibrated(rows: list[dict], path: Path) -> None:
    labels = [f"{row['view_count']}v\n{row['name'].split('_', 1)[1]}" for row in rows]
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 0.75), 4.8), dpi=150)
    ax.bar(x - width / 2, [row["raw_nonzero_mae_mm"] for row in rows], width, label="Raw")
    ax.bar(x + width / 2, [row["calibrated_nonzero_mae_mm"] for row in rows], width, label="After linear calibration")
    ax.set_ylabel("Nonzero motion MAE (mm)")
    ax.set_title("Raw motion error versus fitted linear-calibration residual")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_by_view_count(summary: dict, path: Path) -> None:
    counts = [int(k) for k in summary["by_view_count"]]
    raw = [summary["by_view_count"][str(k)]["best_raw_nonzero_mae_mm"] for k in counts]
    cal = [summary["by_view_count"][str(k)]["best_calibrated_nonzero_mae_mm"] for k in counts]
    loocv = [summary["by_view_count"][str(k)]["best_loocv_calibrated_nonzero_mae_mm"] for k in counts]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.plot(counts, raw, marker="o", label="Best raw MAE")
    ax.plot(counts, cal, marker="s", label="Best fitted-calibration MAE")
    ax.plot(counts, loocv, marker="^", label="Best leave-one-out calibration MAE")
    ax.set_xlabel("Number of cameras")
    ax.set_ylabel("Nonzero motion MAE (mm)")
    ax.set_title("Does linear calibration improve motion measurement?")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
