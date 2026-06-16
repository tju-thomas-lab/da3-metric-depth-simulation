#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from da3_metric_sim.camera import CameraIntrinsics, orbit_pose
from da3_metric_sim.debug import save_debug_frame, save_sequence_contact_sheet
from da3_metric_sim.render import render_breathing_torso_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render analytic breathing torso phantom on couch.")
    parser.add_argument("--out", type=Path, default=Path("outputs/torso_breathing_sequence"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hfov-deg", type=float, default=92.0)
    parser.add_argument("--camera-radius-m", type=float, default=1.55)
    parser.add_argument("--camera-height-m", type=float, default=0.55)
    parser.add_argument("--angles-deg", type=float, nargs="+", default=[120, 130, 140, 150])
    parser.add_argument("--breath-mm", type=float, nargs="+", default=[-5, -2, 0, 2, 5])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    intrinsics = CameraIntrinsics.from_fov(args.width, args.height, args.hfov_deg)
    stems = []
    frames = []

    for angle in args.angles_deg:
        pose = orbit_pose(
            angle_deg=angle,
            radius_m=args.camera_radius_m,
            height_m=args.camera_height_m,
            target=np.array([0.0, 0.0, 0.0]),
        )
        for breath_mm in args.breath_mm:
            buffers = render_breathing_torso_scene(intrinsics, pose, breath_mm=breath_mm)
            stem = f"angle_{angle:06.2f}_breath_{breath_mm:+07.2f}mm".replace(".", "p").replace("+", "p").replace("-", "m")
            save_debug_frame(args.out, stem, buffers)
            stems.append(stem)
            frames.append(
                {
                    "stem": stem,
                    "angle_deg": angle,
                    "motion_mm": breath_mm,
                    "motion_axis": "breathing_torso_surface_z",
                    "breath_mm": breath_mm,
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
        "scene": "analytic_breathing_torso_on_couch",
        "breath_definition": "breath_mm changes superior torso surface height by approximately breath_mm while keeping posterior surface on couch.",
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
