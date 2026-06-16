#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from da3_metric_sim.camera import CameraIntrinsics, gantry_pose, orbit_pose
from da3_metric_sim.debug import save_debug_frame, save_sequence_contact_sheet
from da3_metric_sim.render import CubePhantom, render_cube_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render metric ground-truth cube phantom sequences.")
    parser.add_argument("--out", type=Path, default=Path("outputs/cube_sequence"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hfov-deg", type=float, default=92.0)
    parser.add_argument("--camera-radius-m", type=float, default=1.35)
    parser.add_argument("--camera-height-m", type=float, default=0.22)
    parser.add_argument("--camera-path", choices=["horizontal", "gantry"], default="horizontal")
    parser.add_argument("--gantry-lateral-offset-m", type=float, default=0.0)
    parser.add_argument("--cube-size-m", type=float, default=0.24)
    parser.add_argument("--angles-deg", type=float, nargs="+", default=[0, 15, 30, 45])
    parser.add_argument("--motion-mm", type=float, nargs="+", default=[-5, -2, 0, 2, 5])
    parser.add_argument("--motion-axis", choices=["x", "y", "z", "camera_z"], default="camera_z")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    intrinsics = CameraIntrinsics.from_fov(args.width, args.height, args.hfov_deg)
    stems: list[str] = []
    frames = []

    for angle in args.angles_deg:
        if args.camera_path == "gantry":
            pose = gantry_pose(angle_deg=angle, radius_m=args.camera_radius_m, lateral_offset_m=args.gantry_lateral_offset_m)
        else:
            pose = orbit_pose(angle_deg=angle, radius_m=args.camera_radius_m, height_m=args.camera_height_m)
        for motion_mm in args.motion_mm:
            center = np.zeros(3, dtype=np.float64)
            if args.motion_axis == "camera_z":
                # Positive motion is toward the camera, so ideal optical-axis depth decreases.
                center = -pose.camera_to_world[:3, 2] * (motion_mm / 1000.0)
            else:
                axis_index = {"x": 0, "y": 1, "z": 2}[args.motion_axis]
                center[axis_index] = motion_mm / 1000.0
            cube = CubePhantom(center_m=center, size_m=args.cube_size_m)
            buffers = render_cube_scene(intrinsics, pose, cube)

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
        "depth_definition": "OpenCV/pinhole z-depth along camera optical axis, stored as uint16 millimeters.",
        "camera_path": args.camera_path,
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
