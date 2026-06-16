#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from da3_metric_sim.camera import CameraIntrinsics, gantry_pose
from da3_metric_sim.debug import save_debug_frame, save_sequence_contact_sheet
from da3_metric_sim.render import CubePhantom, render_realistic_gantry_cube_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a one-camera gantry time sequence with moving cube/couch.")
    parser.add_argument("--out", type=Path, default=Path("outputs/live_realistic_gantry_cube_sine_sequence"))
    parser.add_argument("--frame-count", type=int, default=21)
    parser.add_argument("--angle-start-deg", type=float, default=80.0)
    parser.add_argument("--angle-end-deg", type=float, default=150.0)
    parser.add_argument("--motion-amplitude-mm", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hfov-deg", type=float, default=108.0)
    parser.add_argument("--camera-radius-m", type=float, default=1.28)
    parser.add_argument("--cube-size-m", type=float, default=0.22)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    intrinsics = CameraIntrinsics.from_fov(args.width, args.height, args.hfov_deg)
    frames = []
    stems = []
    angles = np.linspace(args.angle_start_deg, args.angle_end_deg, args.frame_count)
    phases = np.linspace(0.0, 2.0 * np.pi, args.frame_count)
    motions_mm = args.motion_amplitude_mm * np.sin(phases)
    for idx, (angle, motion_mm) in enumerate(zip(angles, motions_mm)):
        pose = gantry_pose(angle_deg=float(angle), radius_m=args.camera_radius_m)
        center = np.array([0.0, 0.0, motion_mm / 1000.0], dtype=np.float64)
        cube = CubePhantom(center_m=center, size_m=args.cube_size_m)
        buffers = render_realistic_gantry_cube_scene(
            intrinsics,
            pose,
            cube,
            couch_shift_z_m=motion_mm / 1000.0,
        )
        stem = f"frame_{idx:03d}_angle_{angle:06.2f}_move_{motion_mm:+07.2f}mm".replace(".", "p").replace("+", "p").replace("-", "m")
        save_debug_frame(args.out, stem, buffers)
        stems.append(stem)
        frames.append(
            {
                "index": idx,
                "time_s": float(idx),
                "stem": stem,
                "angle_deg": float(angle),
                "motion_mm": float(motion_mm),
                "motion_axis": "z",
                "cube_center_m": center.tolist(),
                "cube_size_m": args.cube_size_m,
                "camera_to_world": pose.camera_to_world.tolist(),
                "world_to_camera": pose.world_to_camera.tolist(),
                "rgb_path": f"{stem}_rgb.png",
                "mask_path": f"{stem}_mask.png",
                "depth_m_path": f"{stem}_depth_m.npy",
                "depth_mm_path": f"{stem}_depth_mm.png",
                "debug_panel_path": f"{stem}_debug_panel.png",
            }
        )
    metadata = {
        "units": "meters unless field name says _mm",
        "scene": "live_real_cube_inspired_gantry_cube_on_couch",
        "camera_path": "single_camera_gantry_xz_arc",
        "motion_model": "sinusoidal couch-plus-cube z motion",
        "frame_count": args.frame_count,
        "intrinsics": {
            "width": intrinsics.width,
            "height": intrinsics.height,
            "fx": intrinsics.fx,
            "fy": intrinsics.fy,
            "cx": intrinsics.cx,
            "cy": intrinsics.cy,
            "matrix": intrinsics.matrix.tolist(),
            "horizontal_fov_deg": args.hfov_deg,
        },
        "frames": frames,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    save_sequence_contact_sheet(args.out, stems)
    print(f"Wrote {len(frames)} live frames to {args.out}")
    print(f"Contact sheet: {args.out / 'contact_sheet_debug_panel.png'}")


if __name__ == "__main__":
    main()
