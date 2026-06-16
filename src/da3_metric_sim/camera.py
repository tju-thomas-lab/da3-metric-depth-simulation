from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        vertical_fov_deg: float | None = None,
    ) -> "CameraIntrinsics":
        hfov = np.deg2rad(horizontal_fov_deg)
        fx = width / (2.0 * np.tan(hfov / 2.0))
        if vertical_fov_deg is None:
            fy = fx
        else:
            vfov = np.deg2rad(vertical_fov_deg)
            fy = height / (2.0 * np.tan(vfov / 2.0))
        return cls(
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fy),
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
        )

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CameraPose:
    camera_to_world: np.ndarray

    @property
    def world_to_camera(self) -> np.ndarray:
        return np.linalg.inv(self.camera_to_world)

    @property
    def origin(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]


def look_at_camera(
    eye: np.ndarray,
    target: np.ndarray,
    up_hint: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> CameraPose:
    """Return OpenCV-style camera pose: x right, y down, z forward."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)

    right = np.cross(forward, up_hint)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= right_norm

    down = np.cross(forward, right)
    down /= np.linalg.norm(down)

    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, 0] = right
    camera_to_world[:3, 1] = down
    camera_to_world[:3, 2] = forward
    camera_to_world[:3, 3] = eye
    return CameraPose(camera_to_world=camera_to_world)


def orbit_pose(
    angle_deg: float,
    radius_m: float,
    height_m: float,
    target: np.ndarray = np.array([0.0, 0.0, 0.0]),
) -> CameraPose:
    angle = np.deg2rad(angle_deg)
    eye = np.array(
        [
            radius_m * np.cos(angle),
            radius_m * np.sin(angle),
            height_m,
        ],
        dtype=np.float64,
    )
    return look_at_camera(eye=eye, target=target)


def gantry_pose(
    angle_deg: float,
    radius_m: float,
    lateral_offset_m: float = 0.0,
    target: np.ndarray = np.array([0.0, 0.0, 0.0]),
) -> CameraPose:
    """Return a linac-style gantry orbit pose in the world x-z plane around isocenter.

    Here world z is vertical and world y is the couch/patient longitudinal axis.
    Angle 0 deg is a lateral view from +x, 90 deg is overhead, and 180 deg is
    lateral from -x.
    """
    angle = np.deg2rad(angle_deg)
    eye = np.array(
        [
            radius_m * np.cos(angle),
            lateral_offset_m,
            radius_m * np.sin(angle),
        ],
        dtype=np.float64,
    )
    return look_at_camera(eye=eye, target=target)


def camera_rays(intrinsics: CameraIntrinsics) -> np.ndarray:
    ys, xs = np.mgrid[0 : intrinsics.height, 0 : intrinsics.width]
    dirs = np.stack(
        [
            (xs.astype(np.float64) - intrinsics.cx) / intrinsics.fx,
            (ys.astype(np.float64) - intrinsics.cy) / intrinsics.fy,
            np.ones_like(xs, dtype=np.float64),
        ],
        axis=-1,
    )
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs
