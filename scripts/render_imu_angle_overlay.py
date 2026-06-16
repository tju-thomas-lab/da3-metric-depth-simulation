from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AngleEstimate:
    t_s: np.ndarray
    angle_deg: np.ndarray
    gyro_axis: str
    gyro_bias: dict[str, float]
    stats: dict[str, float]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render GoPro GPMF IMU relative-angle overlay.")
    parser.add_argument("--video", type=Path, default=Path("David_face_T5.mp4"))
    parser.add_argument("--imu-csv", type=Path, default=Path("outputs/gpmf/G_camera_1_David_face_T5_imu_segment.csv"))
    parser.add_argument("--out-video", type=Path, default=Path("outputs/video_review/David_face_T5_imu_angle_overlay.mp4"))
    parser.add_argument("--out-angle-csv", type=Path, default=Path("outputs/gpmf/G_camera_1_David_face_T5_imu_angle_estimate.csv"))
    parser.add_argument("--out-report", type=Path, default=Path("outputs/gpmf/G_camera_1_David_face_T5_imu_angle_report.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("outputs/gpmf/G_camera_1_David_face_T5_imu_angle_calibration.png"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()

    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    args.out_angle_csv.parent.mkdir(parents=True, exist_ok=True)

    imu = pd.read_csv(args.imu_csv)
    estimate = estimate_relative_angle(imu)
    write_angle_outputs(imu, estimate, args.out_angle_csv, args.out_report, args.out_plot)
    render_overlay(args.video, args.out_video, estimate, width=args.width, max_seconds=args.max_seconds)


def estimate_relative_angle(imu: pd.DataFrame) -> AngleEstimate:
    gyro = imu[imu["stream"] == "GYRO"].copy().sort_values("t_clip_s")
    if gyro.empty:
        raise ValueError("No GYRO rows found.")

    axes = ["v0", "v1", "v2"]

    raw = gyro[axes].to_numpy(dtype=np.float64)
    mag = np.linalg.norm(raw, axis=1)

    # Use the lowest-motion samples as a pragmatic bias estimate. This is not a
    # final calibration, but it removes the steady offset visible in non-dominant
    # axes and keeps the overlay stable enough for visual QA.
    quiet_threshold = np.percentile(mag, 15)
    quiet = gyro[mag <= quiet_threshold]
    if len(quiet) < 100:
        quiet = gyro.iloc[: max(100, len(gyro) // 20)]
    bias = {axis: float(quiet[axis].median()) for axis in axes}

    corrected = gyro[axes].copy()
    for axis in axes:
        corrected[axis] = corrected[axis] - bias[axis]

    # The gantry-like rotation axis is the corrected gyro axis with the largest
    # temporal variation. For this GoPro interval it is v1.
    axis_scores = {axis: float(corrected[axis].std()) for axis in axes}
    axis = max(axis_scores, key=axis_scores.get)

    t = gyro["t_clip_s"].to_numpy(dtype=np.float64)
    dt = np.diff(t, prepend=t[0])
    rate = corrected[axis].to_numpy(dtype=np.float64)
    angle_deg = np.cumsum(rate * dt) * 180.0 / np.pi
    angle_deg -= angle_deg[0]

    # Flip the sign so that the first substantial motion is positive in the
    # overlay. Absolute sign will be set later by camera-to-room calibration.
    early = t < min(20.0, t[-1] if len(t) else 20.0)
    if np.nanmean(rate[early]) < 0:
        angle_deg *= -1.0
        rate *= -1.0

    stats = {
        "quiet_threshold_rad_s": float(quiet_threshold),
        "quiet_samples": int(len(quiet)),
        "dominant_axis": axis,
        "dominant_axis_std_rad_s": axis_scores[axis],
        "relative_angle_min_deg": float(np.min(angle_deg)),
        "relative_angle_max_deg": float(np.max(angle_deg)),
        "relative_angle_end_deg": float(angle_deg[-1]),
        "peak_abs_corrected_rate_rad_s": float(np.max(np.abs(rate))),
        **{f"{a}_std_corrected_rad_s": axis_scores[a] for a in axes},
    }
    return AngleEstimate(t_s=t, angle_deg=angle_deg, gyro_axis=axis, gyro_bias=bias, stats=stats)


def write_angle_outputs(
    imu: pd.DataFrame,
    estimate: AngleEstimate,
    out_angle_csv: Path,
    out_report: Path,
    out_plot: Path,
) -> None:
    gyro = imu[imu["stream"] == "GYRO"].copy().sort_values("t_clip_s")
    accel = imu[imu["stream"] == "ACCL"].copy().sort_values("t_clip_s")

    angle_df = gyro[["t_clip_s", "t_s", "v0", "v1", "v2"]].copy()
    for axis, val in estimate.gyro_bias.items():
        angle_df[f"{axis}_bias_rad_s"] = val
        angle_df[f"{axis}_corrected_rad_s"] = angle_df[axis] - val
    angle_df["dominant_gyro_axis"] = estimate.gyro_axis
    angle_df["relative_angle_deg"] = estimate.angle_deg
    angle_df.to_csv(out_angle_csv, index=False)

    report = {
        "method": "bias-corrected integration of dominant GoPro gyro sensor axis",
        "warning": "relative angle only; not yet calibrated to absolute room/gantry coordinates",
        "gyro_bias_rad_s": estimate.gyro_bias,
        "stats": estimate.stats,
    }
    out_report.write_text(json.dumps(report, indent=2))

    fig, axs = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for axis in ["v0", "v1", "v2"]:
        axs[0].plot(gyro["t_clip_s"], gyro[axis], lw=0.6, label=axis)
        axs[0].axhline(estimate.gyro_bias[axis], lw=0.7, ls="--", alpha=0.7)
    axs[0].set_title("Raw GoPro gyro with estimated bias lines")
    axs[0].set_ylabel("rad/s")
    axs[0].grid(alpha=0.25)
    axs[0].legend(ncol=3)

    for axis in ["v0", "v1", "v2"]:
        axs[1].plot(gyro["t_clip_s"], gyro[axis] - estimate.gyro_bias[axis], lw=0.6, label=axis)
    axs[1].set_title(f"Bias-corrected gyro; selected gantry-like axis = {estimate.gyro_axis}")
    axs[1].set_ylabel("rad/s")
    axs[1].grid(alpha=0.25)
    axs[1].legend(ncol=3)

    axs[2].plot(estimate.t_s, estimate.angle_deg, color="#156082", lw=1.1)
    axs[2].set_title("Relative camera/gantry angle from integrated gyro")
    axs[2].set_ylabel("degrees from first frame")
    axs[2].set_xlabel("clip time (s)")
    axs[2].grid(alpha=0.25)

    if not accel.empty:
        ax2 = axs[2].twinx()
        gravity_proxy = np.sqrt((accel[["v0", "v1", "v2"]] ** 2).sum(axis=1))
        ax2.plot(accel["t_clip_s"], gravity_proxy, color="#999999", lw=0.5, alpha=0.5, label="accel norm")
        ax2.set_ylabel("accel norm")

    fig.tight_layout()
    fig.savefig(out_plot, dpi=160)
    plt.close(fig)


def render_overlay(video_path: Path, out_path: Path, estimate: AngleEstimate, width: int, max_seconds: float | None) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97002997
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = width / float(src_w)
    out_w = width
    out_h = int(round(src_h * scale))
    out_h += out_h % 2

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {out_path}")

    frame_idx = 0
    max_frames = None if max_seconds is None else int(max_seconds * fps)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and frame_idx >= max_frames:
            break
        t = frame_idx / fps
        angle = float(np.interp(t, estimate.t_s, estimate.angle_deg))
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        draw_overlay(frame, t, angle, estimate)
        writer.write(frame)
        frame_idx += 1

    writer.release()
    cap.release()


def draw_overlay(frame: np.ndarray, t: float, angle: float, estimate: AngleEstimate) -> None:
    h, w = frame.shape[:2]
    panel_w = min(500, w - 40)
    panel_h = 150
    x0, y0 = 24, 24
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, dst=frame)

    cv2.putText(frame, "GoPro IMU relative gantry angle", (x0 + 18, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"t = {t:5.2f} s", (x0 + 18, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, f"angle = {angle:+7.1f} deg", (x0 + 18, y0 + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (50, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"axis {estimate.gyro_axis}, bias-corrected; relative only", (x0 + 18, y0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)

    cx, cy = x0 + panel_w - 82, y0 + 82
    radius = 44
    cv2.circle(frame, (cx, cy), radius, (230, 230, 230), 2)
    theta = np.deg2rad(angle - 90.0)
    px = int(cx + radius * 0.85 * np.cos(theta))
    py = int(cy + radius * 0.85 * np.sin(theta))
    cv2.line(frame, (cx, cy), (px, py), (50, 220, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)

    # Bottom trace: current angle within observed min/max.
    bar_x0, bar_y = 24, h - 42
    bar_w = w - 48
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + bar_w, bar_y + 10), (30, 30, 30), -1)
    amin = estimate.stats["relative_angle_min_deg"]
    amax = estimate.stats["relative_angle_max_deg"]
    frac = 0.5 if amax == amin else (angle - amin) / (amax - amin)
    frac = float(np.clip(frac, 0.0, 1.0))
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + int(frac * bar_w), bar_y + 10), (50, 220, 255), -1)
    cv2.putText(frame, f"{amin:+.0f} deg", (bar_x0, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{amax:+.0f} deg", (bar_x0 + bar_w - 80, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
