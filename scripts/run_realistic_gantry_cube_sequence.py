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
    parser = argparse.ArgumentParser(description="Render a real-cube-inspired gantry cube scene.")
    parser.add_argument("--out", type=Path, default=Path("outputs/realistic_gantry_cube_dense_motion_sequence"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hfov-deg", type=float, default=108.0)
    parser.add_argument("--camera-radius-m", type=float, default=1.28)
    parser.add_argument("--cube-size-m", type=float, default=0.22)
    parser.add_argument("--angles-deg", type=float, nargs="+", default=[15, 30, 45, 60, 75, 90, 105, 120])
    parser.add_argument(
        "--motion-mm",
        type=float,
        nargs="+",
        default=[-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    )
    parser.add_argument("--motion-axis", choices=["x", "y", "z"], default="z")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    intrinsics = CameraIntrinsics.from_fov(args.width, args.height, args.hfov_deg)

    stems = []
    frames = []
    for angle in args.angles_deg:
        pose = gantry_pose(angle_deg=angle, radius_m=args.camera_radius_m)
        for motion_mm in args.motion_mm:
            center = np.zeros(3, dtype=np.float64)
            center[{"x": 0, "y": 1, "z": 2}[args.motion_axis]] = motion_mm / 1000.0
            cube = CubePhantom(center_m=center, size_m=args.cube_size_m)
            buffers = render_realistic_gantry_cube_scene(
                intrinsics,
                pose,
                cube,
                couch_shift_z_m=motion_mm / 1000.0 if args.motion_axis == "z" else 0.0,
            )
            stem = f"angle_{angle:06.2f}_move_{motion_mm:+07.2f}mm".replace(".", "p").replace("+", "p").replace("-", "m")
            save_debug_frame(args.out, stem, buffers)
            stems.append(stem)
            frames.append(
                {
                    "stem": stem,
                    "angle_deg": angle,
                    "motion_mm": motion_mm,
                    "motion_axis": args.motion_axis,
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
        "scene": "real_cube_inspired_gantry_cube_on_couch",
        "camera_path": "gantry_xz_orbit",
        "depth_definition": "OpenCV/pinhole z-depth along camera optical axis.",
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
    print(f"Wrote {len(frames)} frames to {args.out}")
    print(f"Contact sheet: {args.out / 'contact_sheet_debug_panel.png'}")


if __name__ == "__main__":
    main()
