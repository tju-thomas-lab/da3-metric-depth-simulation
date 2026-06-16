from __future__ import annotations

import numpy as np

from .camera import CameraIntrinsics, CameraPose


def backproject_z_depth(
    u: float,
    v: float,
    z_m: float,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
) -> np.ndarray:
    camera_xyz = np.array(
        [
            (u - intrinsics.cx) / intrinsics.fx * z_m,
            (v - intrinsics.cy) / intrinsics.fy * z_m,
            z_m,
            1.0,
        ],
        dtype=np.float64,
    )
    world = pose.camera_to_world @ camera_xyz
    return world[:3]


def estimate_cube_center_from_masked_depth(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    cube_size_m: float,
) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot estimate cube center from an empty mask.")

    valid_depth = depth_m[mask]
    valid_depth = valid_depth[np.isfinite(valid_depth) & (valid_depth > 0)]
    if valid_depth.size == 0:
        raise ValueError("Cannot estimate cube center without valid masked depth.")

    u = float(np.median(xs))
    v = float(np.median(ys))
    z_m = float(np.median(valid_depth))
    visible_surface_point = backproject_z_depth(u, v, z_m, intrinsics, pose)

    # Approximation: median masked depth lies on the visible surface. Move half a cube
    # width along the camera optical ray to estimate the center. This is intentionally
    # simple and will be replaced by a cube fitting method once the pipeline is stable.
    forward_world = pose.camera_to_world[:3, 2]
    return visible_surface_point + forward_world * (cube_size_m / 2.0)


def pose_from_metadata_frame(frame: dict) -> CameraPose:
    return CameraPose(camera_to_world=np.asarray(frame["camera_to_world"], dtype=np.float64))


def intrinsics_from_metadata(metadata: dict) -> CameraIntrinsics:
    i = metadata["intrinsics"]
    return CameraIntrinsics(
        width=int(i["width"]),
        height=int(i["height"]),
        fx=float(i["fx"]),
        fy=float(i["fy"]),
        cx=float(i["cx"]),
        cy=float(i["cy"]),
    )
