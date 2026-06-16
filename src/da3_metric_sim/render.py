from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import CameraIntrinsics, CameraPose, camera_rays


@dataclass(frozen=True)
class CubePhantom:
    center_m: np.ndarray
    size_m: float

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        half = self.size_m / 2.0
        center = np.asarray(self.center_m, dtype=np.float64)
        return center - half, center + half


@dataclass(frozen=True)
class AxisAlignedBox:
    name: str
    center_m: np.ndarray
    size_m: np.ndarray
    color: np.ndarray

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        center = np.asarray(self.center_m, dtype=np.float64)
        half = np.asarray(self.size_m, dtype=np.float64) / 2.0
        return center - half, center + half


@dataclass
class RenderBuffers:
    rgb: np.ndarray
    depth_m: np.ndarray
    mask: np.ndarray
    normal: np.ndarray
    world_xyz: np.ndarray


FACE_COLORS = {
    "x+": np.array([214, 58, 46], dtype=np.uint8),
    "x-": np.array([54, 112, 214], dtype=np.uint8),
    "y+": np.array([44, 156, 83], dtype=np.uint8),
    "y-": np.array([224, 176, 46], dtype=np.uint8),
    "z+": np.array([224, 224, 236], dtype=np.uint8),
    "z-": np.array([90, 90, 104], dtype=np.uint8),
}


def render_cube_scene(
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    cube: CubePhantom,
    background_depth_m: float = 3.5,
) -> RenderBuffers:
    cam_dirs = camera_rays(intrinsics)
    rotation = pose.camera_to_world[:3, :3]
    ray_dirs = cam_dirs @ rotation.T
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
    ray_origin = pose.origin

    depth_m = np.full((intrinsics.height, intrinsics.width), background_depth_m, dtype=np.float32)
    rgb = _background_rgb(intrinsics)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    world_xyz = ray_origin + ray_dirs * background_depth_m

    hit_t, hit_axis, hit_sign = _ray_box_intersection(ray_origin, ray_dirs, cube)
    finite_hit = np.isfinite(hit_t)
    if not np.any(finite_hit):
        return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)

    hit_world = np.zeros_like(world_xyz)
    hit_camera_z = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float64)
    hit_world[finite_hit] = ray_origin + ray_dirs[finite_hit] * hit_t[finite_hit, None]
    hit_camera_z[finite_hit] = _transform_world_to_camera(hit_world[finite_hit], pose)[:, 2]

    # DA-style metric depth is z-depth along the optical axis, not Euclidean ray range.
    valid = finite_hit & (hit_camera_z > 0.0)
    depth_m[valid] = hit_camera_z[valid].astype(np.float32)
    mask[valid] = True
    world_xyz[valid] = hit_world[valid]

    normals = np.zeros_like(normal)
    for axis in range(3):
        for sign in (-1, 1):
            face = valid & (hit_axis == axis) & (hit_sign == sign)
            if not np.any(face):
                continue
            n = np.zeros(3, dtype=np.float32)
            n[axis] = sign
            normals[face] = n
            key = "xyz"[axis] + ("+" if sign > 0 else "-")
            rgb[face] = _checker_shaded_face(hit_world[face], FACE_COLORS[key])
    normal[valid] = normals[valid]

    return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)


def render_couch_cube_scene(
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    cube: CubePhantom,
    couch_shift_z_m: float,
    background_depth_m: float = 4.5,
) -> RenderBuffers:
    cam_dirs = camera_rays(intrinsics)
    rotation = pose.camera_to_world[:3, :3]
    ray_dirs = cam_dirs @ rotation.T
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
    ray_origin = pose.origin

    depth_m = np.full((intrinsics.height, intrinsics.width), background_depth_m, dtype=np.float32)
    rgb = _room_background_rgb(ray_origin, ray_dirs, background_depth_m)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    world_xyz = ray_origin + ray_dirs * background_depth_m

    boxes = [
        AxisAlignedBox(
            name="couch",
            center_m=np.array([0.0, 0.0, -0.205 + couch_shift_z_m]),
            size_m=np.array([1.85, 0.56, 0.17]),
            color=np.array([64, 154, 172], dtype=np.uint8),
        ),
        AxisAlignedBox(
            name="cube",
            center_m=np.asarray(cube.center_m, dtype=np.float64),
            size_m=np.array([cube.size_m, cube.size_m, cube.size_m]),
            color=np.array([214, 58, 46], dtype=np.uint8),
        ),
    ]

    best_t = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    best_name = np.full((intrinsics.height, intrinsics.width), "", dtype=object)
    best_axis = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)
    best_sign = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)

    floor_t = _ray_floor_intersection(ray_origin, ray_dirs, floor_z=-0.72)
    floor_hit = np.isfinite(floor_t) & (floor_t > 0) & (floor_t < best_t)
    best_t[floor_hit] = floor_t[floor_hit]
    best_name[floor_hit] = "floor"
    best_axis[floor_hit] = 2
    best_sign[floor_hit] = 1

    for box in boxes:
        hit_t, hit_axis, hit_sign = _ray_aabb_intersection(ray_origin, ray_dirs, box.bounds)
        hit = np.isfinite(hit_t) & (hit_t > 0) & (hit_t < best_t)
        best_t[hit] = hit_t[hit]
        best_name[hit] = box.name
        best_axis[hit] = hit_axis[hit]
        best_sign[hit] = hit_sign[hit]

    finite_hit = np.isfinite(best_t)
    if not np.any(finite_hit):
        return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)

    hit_world = np.zeros_like(world_xyz)
    hit_camera_z = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float64)
    hit_world[finite_hit] = ray_origin + ray_dirs[finite_hit] * best_t[finite_hit, None]
    hit_camera_z[finite_hit] = _transform_world_to_camera(hit_world[finite_hit], pose)[:, 2]
    valid = finite_hit & (hit_camera_z > 0.0)
    depth_m[valid] = hit_camera_z[valid].astype(np.float32)
    world_xyz[valid] = hit_world[valid]

    for axis in range(3):
        for sign in (-1, 1):
            face = valid & (best_axis == axis) & (best_sign == sign)
            if not np.any(face):
                continue
            n = np.zeros(3, dtype=np.float32)
            n[axis] = sign
            normal[face] = n

    floor = valid & (best_name == "floor")
    if np.any(floor):
        rgb[floor] = _floor_texture(hit_world[floor])

    couch = valid & (best_name == "couch")
    if np.any(couch):
        rgb[couch] = _couch_texture(hit_world[couch], np.array([64, 154, 172], dtype=np.uint8))

    cube_hit = valid & (best_name == "cube")
    if np.any(cube_hit):
        mask[cube_hit] = True
        for axis in range(3):
            for sign in (-1, 1):
                face = cube_hit & (best_axis == axis) & (best_sign == sign)
                if not np.any(face):
                    continue
                key = "xyz"[axis] + ("+" if sign > 0 else "-")
                rgb[face] = _checker_shaded_face(hit_world[face], FACE_COLORS[key])

    return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)


def render_featured_couch_cube_scene(
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    cube: CubePhantom,
    couch_shift_z_m: float,
    background_depth_m: float = 5.0,
) -> RenderBuffers:
    cam_dirs = camera_rays(intrinsics)
    rotation = pose.camera_to_world[:3, :3]
    ray_dirs = cam_dirs @ rotation.T
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
    ray_origin = pose.origin

    depth_m = np.full((intrinsics.height, intrinsics.width), background_depth_m, dtype=np.float32)
    rgb = _room_background_rgb(ray_origin, ray_dirs, background_depth_m)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    world_xyz = ray_origin + ray_dirs * background_depth_m

    boxes = [
        AxisAlignedBox("couch", np.array([0.0, 0.0, -0.205 + couch_shift_z_m]), np.array([2.05, 0.64, 0.17]), np.array([64, 154, 172], dtype=np.uint8)),
        AxisAlignedBox("cube", np.asarray(cube.center_m, dtype=np.float64), np.array([cube.size_m, cube.size_m, cube.size_m]), np.array([214, 58, 46], dtype=np.uint8)),
        AxisAlignedBox("rear_panel", np.array([-1.35, 0.85, 0.28]), np.array([0.08, 0.12, 0.62]), np.array([226, 196, 72], dtype=np.uint8)),
        AxisAlignedBox("rear_panel", np.array([1.10, 0.82, 0.18]), np.array([0.10, 0.12, 0.48]), np.array([72, 132, 226], dtype=np.uint8)),
        AxisAlignedBox("monitor", np.array([0.72, 1.05, 0.62]), np.array([0.42, 0.07, 0.28]), np.array([42, 48, 58], dtype=np.uint8)),
        AxisAlignedBox("cabinet", np.array([-0.95, 1.08, -0.20]), np.array([0.38, 0.18, 0.50]), np.array([174, 118, 76], dtype=np.uint8)),
        AxisAlignedBox("calib_post", np.array([-0.62, -0.42, 0.12]), np.array([0.07, 0.07, 0.72]), np.array([230, 230, 238], dtype=np.uint8)),
        AxisAlignedBox("calib_post", np.array([0.72, -0.48, 0.18]), np.array([0.08, 0.08, 0.84]), np.array([54, 184, 116], dtype=np.uint8)),
        AxisAlignedBox("side_marker", np.array([1.36, -0.18, 0.12]), np.array([0.11, 0.36, 0.36]), np.array([188, 76, 184], dtype=np.uint8)),
    ]

    best_t = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    best_name = np.full((intrinsics.height, intrinsics.width), "", dtype=object)
    best_axis = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)
    best_sign = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)

    for floor_z, name in [(-0.72, "floor")]:
        floor_t = _ray_floor_intersection(ray_origin, ray_dirs, floor_z=floor_z)
        floor_hit = np.isfinite(floor_t) & (floor_t > 0) & (floor_t < best_t)
        best_t[floor_hit] = floor_t[floor_hit]
        best_name[floor_hit] = name
        best_axis[floor_hit] = 2
        best_sign[floor_hit] = 1

    wall_t = _ray_y_wall_intersection(ray_origin, ray_dirs, wall_y=1.18)
    wall_hit = np.isfinite(wall_t) & (wall_t > 0) & (wall_t < best_t)
    best_t[wall_hit] = wall_t[wall_hit]
    best_name[wall_hit] = "wall"
    best_axis[wall_hit] = 1
    best_sign[wall_hit] = -1

    for box in boxes:
        hit_t, hit_axis, hit_sign = _ray_aabb_intersection(ray_origin, ray_dirs, box.bounds)
        hit = np.isfinite(hit_t) & (hit_t > 0) & (hit_t < best_t)
        best_t[hit] = hit_t[hit]
        best_name[hit] = box.name
        best_axis[hit] = hit_axis[hit]
        best_sign[hit] = hit_sign[hit]

    finite_hit = np.isfinite(best_t)
    if not np.any(finite_hit):
        return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)

    hit_world = np.zeros_like(world_xyz)
    hit_camera_z = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float64)
    hit_world[finite_hit] = ray_origin + ray_dirs[finite_hit] * best_t[finite_hit, None]
    hit_camera_z[finite_hit] = _transform_world_to_camera(hit_world[finite_hit], pose)[:, 2]
    valid = finite_hit & (hit_camera_z > 0.0)
    depth_m[valid] = hit_camera_z[valid].astype(np.float32)
    world_xyz[valid] = hit_world[valid]

    for axis in range(3):
        for sign in (-1, 1):
            face = valid & (best_axis == axis) & (best_sign == sign)
            if np.any(face):
                n = np.zeros(3, dtype=np.float32)
                n[axis] = sign
                normal[face] = n

    floor = valid & (best_name == "floor")
    if np.any(floor):
        rgb[floor] = _floor_texture(hit_world[floor])

    wall = valid & (best_name == "wall")
    if np.any(wall):
        rgb[wall] = _wall_texture(hit_world[wall])

    for box in boxes:
        hit = valid & (best_name == box.name)
        if not np.any(hit):
            continue
        if box.name == "cube":
            mask[hit] = True
            for axis in range(3):
                for sign in (-1, 1):
                    face = hit & (best_axis == axis) & (best_sign == sign)
                    if np.any(face):
                        key = "xyz"[axis] + ("+" if sign > 0 else "-")
                        rgb[face] = _checker_shaded_face(hit_world[face], FACE_COLORS[key])
        elif box.name == "couch":
            rgb[hit] = _couch_texture(hit_world[hit], box.color)
        else:
            rgb[hit] = _object_texture(hit_world[hit], box.color)

    return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)


def render_realistic_gantry_cube_scene(
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    cube: CubePhantom,
    couch_shift_z_m: float,
    background_depth_m: float = 5.0,
) -> RenderBuffers:
    cam_dirs = camera_rays(intrinsics)
    rotation = pose.camera_to_world[:3, :3]
    ray_dirs = cam_dirs @ rotation.T
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
    ray_origin = pose.origin

    depth_m = np.full((intrinsics.height, intrinsics.width), background_depth_m, dtype=np.float32)
    rgb = _linac_room_background_rgb(ray_origin, ray_dirs, background_depth_m)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    world_xyz = ray_origin + ray_dirs * background_depth_m

    boxes = [
        AxisAlignedBox("couch", np.array([0.0, 0.0, -0.205 + couch_shift_z_m]), np.array([2.35, 0.78, 0.16]), np.array([32, 36, 40], dtype=np.uint8)),
        AxisAlignedBox("cube", np.asarray(cube.center_m, dtype=np.float64), np.array([cube.size_m, cube.size_m, cube.size_m]), np.array([228, 230, 224], dtype=np.uint8)),
        AxisAlignedBox("gantry_panel", np.array([0.0, 1.18, 0.68]), np.array([0.88, 0.08, 0.42]), np.array([205, 214, 222], dtype=np.uint8)),
        AxisAlignedBox("blue_panel", np.array([-0.82, 1.04, 0.36]), np.array([0.34, 0.10, 0.58]), np.array([78, 184, 230], dtype=np.uint8)),
        AxisAlignedBox("monitor", np.array([0.88, 1.08, 0.52]), np.array([0.44, 0.07, 0.30]), np.array([36, 42, 50], dtype=np.uint8)),
        AxisAlignedBox("side_box", np.array([1.34, -0.18, 0.10]), np.array([0.16, 0.42, 0.42]), np.array([220, 222, 226], dtype=np.uint8)),
        AxisAlignedBox("calib_post", np.array([-0.68, -0.42, 0.08]), np.array([0.055, 0.055, 0.64]), np.array([235, 235, 238], dtype=np.uint8)),
        AxisAlignedBox("calib_post", np.array([0.74, -0.48, 0.14]), np.array([0.065, 0.065, 0.78]), np.array([56, 190, 120], dtype=np.uint8)),
    ]

    best_t = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    best_name = np.full((intrinsics.height, intrinsics.width), "", dtype=object)
    best_axis = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)
    best_sign = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)

    floor_t = _ray_floor_intersection(ray_origin, ray_dirs, floor_z=-0.72)
    floor_hit = np.isfinite(floor_t) & (floor_t > 0) & (floor_t < best_t)
    best_t[floor_hit] = floor_t[floor_hit]
    best_name[floor_hit] = "floor"
    best_axis[floor_hit] = 2
    best_sign[floor_hit] = 1

    wall_t = _ray_y_wall_intersection(ray_origin, ray_dirs, wall_y=1.24)
    wall_hit = np.isfinite(wall_t) & (wall_t > 0) & (wall_t < best_t)
    best_t[wall_hit] = wall_t[wall_hit]
    best_name[wall_hit] = "wall"
    best_axis[wall_hit] = 1
    best_sign[wall_hit] = -1

    for box in boxes:
        hit_t, hit_axis, hit_sign = _ray_aabb_intersection(ray_origin, ray_dirs, box.bounds)
        hit = np.isfinite(hit_t) & (hit_t > 0) & (hit_t < best_t)
        best_t[hit] = hit_t[hit]
        best_name[hit] = box.name
        best_axis[hit] = hit_axis[hit]
        best_sign[hit] = hit_sign[hit]

    finite_hit = np.isfinite(best_t)
    if not np.any(finite_hit):
        return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)

    hit_world = np.zeros_like(world_xyz)
    hit_camera_z = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float64)
    hit_world[finite_hit] = ray_origin + ray_dirs[finite_hit] * best_t[finite_hit, None]
    hit_camera_z[finite_hit] = _transform_world_to_camera(hit_world[finite_hit], pose)[:, 2]
    valid = finite_hit & (hit_camera_z > 0.0)
    depth_m[valid] = hit_camera_z[valid].astype(np.float32)
    world_xyz[valid] = hit_world[valid]

    for axis in range(3):
        for sign in (-1, 1):
            face = valid & (best_axis == axis) & (best_sign == sign)
            if np.any(face):
                n = np.zeros(3, dtype=np.float32)
                n[axis] = sign
                normal[face] = n

    floor = valid & (best_name == "floor")
    if np.any(floor):
        rgb[floor] = _floor_texture(hit_world[floor])

    wall = valid & (best_name == "wall")
    if np.any(wall):
        rgb[wall] = _wall_texture(hit_world[wall])

    for box in boxes:
        hit = valid & (best_name == box.name)
        if not np.any(hit):
            continue
        if box.name == "cube":
            mask[hit] = True
            rgb[hit] = _fiducial_cube_texture(
                hit_world[hit],
                np.asarray(cube.center_m, dtype=np.float64),
                cube.size_m,
                best_axis[hit],
                best_sign[hit],
            )
        elif box.name == "couch":
            rgb[hit] = _carbon_couch_texture(hit_world[hit])
        else:
            rgb[hit] = _object_texture(hit_world[hit], box.color)

    return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)


def render_breathing_torso_scene(
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    breath_mm: float,
    background_depth_m: float = 4.5,
) -> RenderBuffers:
    cam_dirs = camera_rays(intrinsics)
    rotation = pose.camera_to_world[:3, :3]
    ray_dirs = cam_dirs @ rotation.T
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
    ray_origin = pose.origin

    depth_m = np.full((intrinsics.height, intrinsics.width), background_depth_m, dtype=np.float32)
    rgb = _room_background_rgb(ray_origin, ray_dirs, background_depth_m)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    world_xyz = ray_origin + ray_dirs * background_depth_m

    couch_top_z = -0.12
    base_radii = np.array([0.48, 0.24, 0.18], dtype=np.float64)
    radius_z = base_radii[2] + breath_mm / 2000.0
    torso_radii = np.array([base_radii[0], base_radii[1] * (1.0 + breath_mm / 12000.0), radius_z])
    torso_center = np.array([0.0, 0.0, couch_top_z + radius_z], dtype=np.float64)

    couch = AxisAlignedBox(
        name="couch",
        center_m=np.array([0.0, 0.0, -0.205]),
        size_m=np.array([1.85, 0.56, 0.17]),
        color=np.array([64, 154, 172], dtype=np.uint8),
    )

    best_t = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    best_name = np.full((intrinsics.height, intrinsics.width), "", dtype=object)
    best_axis = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)
    best_sign = np.zeros((intrinsics.height, intrinsics.width), dtype=np.int16)
    best_normal = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.float32)

    floor_t = _ray_floor_intersection(ray_origin, ray_dirs, floor_z=-0.72)
    floor_hit = np.isfinite(floor_t) & (floor_t > 0) & (floor_t < best_t)
    best_t[floor_hit] = floor_t[floor_hit]
    best_name[floor_hit] = "floor"
    best_axis[floor_hit] = 2
    best_sign[floor_hit] = 1
    best_normal[floor_hit] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    couch_t, couch_axis, couch_sign = _ray_aabb_intersection(ray_origin, ray_dirs, couch.bounds)
    couch_hit = np.isfinite(couch_t) & (couch_t > 0) & (couch_t < best_t)
    best_t[couch_hit] = couch_t[couch_hit]
    best_name[couch_hit] = "couch"
    best_axis[couch_hit] = couch_axis[couch_hit]
    best_sign[couch_hit] = couch_sign[couch_hit]

    torso_t = _ray_ellipsoid_intersection(ray_origin, ray_dirs, torso_center, torso_radii)
    torso_hit = np.isfinite(torso_t) & (torso_t > 0) & (torso_t < best_t)
    best_t[torso_hit] = torso_t[torso_hit]
    best_name[torso_hit] = "torso"

    finite_hit = np.isfinite(best_t)
    if not np.any(finite_hit):
        return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)

    hit_world = np.zeros_like(world_xyz)
    hit_camera_z = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float64)
    hit_world[finite_hit] = ray_origin + ray_dirs[finite_hit] * best_t[finite_hit, None]
    hit_camera_z[finite_hit] = _transform_world_to_camera(hit_world[finite_hit], pose)[:, 2]
    valid = finite_hit & (hit_camera_z > 0.0)
    depth_m[valid] = hit_camera_z[valid].astype(np.float32)
    world_xyz[valid] = hit_world[valid]

    floor = valid & (best_name == "floor")
    if np.any(floor):
        rgb[floor] = _floor_texture(hit_world[floor])
        normal[floor] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    couch_hit = valid & (best_name == "couch")
    if np.any(couch_hit):
        rgb[couch_hit] = _couch_texture(hit_world[couch_hit], np.array([64, 154, 172], dtype=np.uint8))
        for axis in range(3):
            for sign in (-1, 1):
                face = couch_hit & (best_axis == axis) & (best_sign == sign)
                n = np.zeros(3, dtype=np.float32)
                n[axis] = sign
                normal[face] = n

    torso = valid & (best_name == "torso")
    if np.any(torso):
        mask[torso] = True
        torso_normals = (hit_world[torso] - torso_center) / (torso_radii**2)
        torso_normals /= np.linalg.norm(torso_normals, axis=1, keepdims=True)
        normal[torso] = torso_normals.astype(np.float32)
        rgb[torso] = _torso_texture(hit_world[torso], torso_center)

    return RenderBuffers(rgb=rgb, depth_m=depth_m, mask=mask, normal=normal, world_xyz=world_xyz)


def _ray_box_intersection(
    origin: np.ndarray, dirs: np.ndarray, cube: CubePhantom
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _ray_aabb_intersection(origin, dirs, cube.bounds)


def _ray_aabb_intersection(
    origin: np.ndarray, dirs: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bmin, bmax = bounds
    safe_dirs = np.where(np.abs(dirs) < 1e-12, np.sign(dirs) * 1e-12 + 1e-12, dirs)
    t1 = (bmin - origin) / safe_dirs
    t2 = (bmax - origin) / safe_dirs

    t_near_axis = np.minimum(t1, t2)
    t_far_axis = np.maximum(t1, t2)
    t_near = np.max(t_near_axis, axis=-1)
    t_far = np.min(t_far_axis, axis=-1)

    hit = (t_far >= t_near) & (t_far > 0.0)
    hit_t = np.where(hit, np.where(t_near > 0.0, t_near, t_far), np.inf)
    hit_axis = np.argmax(t_near_axis, axis=-1).astype(np.int16)
    hit_sign = np.zeros_like(hit_axis, dtype=np.int16)
    for axis in range(3):
        face = hit_axis == axis
        hit_sign[face] = np.where(t1[..., axis][face] > t2[..., axis][face], 1, -1)
    return hit_t, hit_axis, hit_sign


def _ray_floor_intersection(origin: np.ndarray, dirs: np.ndarray, floor_z: float) -> np.ndarray:
    denom = dirs[..., 2]
    t = (floor_z - origin[2]) / np.where(np.abs(denom) < 1e-12, np.nan, denom)
    return np.where(t > 0, t, np.inf)


def _ray_y_wall_intersection(origin: np.ndarray, dirs: np.ndarray, wall_y: float) -> np.ndarray:
    denom = dirs[..., 1]
    t = (wall_y - origin[1]) / np.where(np.abs(denom) < 1e-12, np.nan, denom)
    return np.where(t > 0, t, np.inf)


def _ray_ellipsoid_intersection(
    origin: np.ndarray, dirs: np.ndarray, center: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    o = (origin - center) / radii
    d = dirs / radii
    a = np.sum(d * d, axis=-1)
    b = 2.0 * np.sum(o * d, axis=-1)
    c = np.sum(o * o) - 1.0
    disc = b * b - 4.0 * a * c
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t0 = (-b - sqrt_disc) / (2.0 * a)
    t1 = (-b + sqrt_disc) / (2.0 * a)
    t = np.where(t0 > 0, t0, t1)
    return np.where((disc >= 0.0) & (t > 0.0), t, np.inf)


def _transform_world_to_camera(world_xyz: np.ndarray, pose: CameraPose) -> np.ndarray:
    flat = world_xyz.reshape(-1, 3)
    homog = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float64)], axis=1)
    camera = homog @ pose.world_to_camera.T
    return camera[:, :3].reshape(world_xyz.shape)


def _background_rgb(intrinsics: CameraIntrinsics) -> np.ndarray:
    y, x = np.mgrid[0 : intrinsics.height, 0 : intrinsics.width]
    checker = ((x // 32 + y // 32) % 2).astype(np.uint8)
    base = np.where(checker[..., None] == 1, 178, 146).astype(np.uint8)
    tint = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.uint8)
    tint[..., 0] = base[..., 0]
    tint[..., 1] = np.clip(base[..., 0] + 8, 0, 255)
    tint[..., 2] = np.clip(base[..., 0] + 16, 0, 255)
    return tint


def _room_background_rgb(origin: np.ndarray, dirs: np.ndarray, background_depth_m: float) -> np.ndarray:
    points = origin + dirs * background_depth_m
    stripe = ((np.floor(points[..., 0] * 5) + np.floor(points[..., 2] * 5)) % 2).astype(np.uint8)
    base = np.where(stripe[..., None] == 1, 118, 96).astype(np.uint8)
    rgb = np.zeros((*dirs.shape[:2], 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(base[..., 0] + 22, 0, 255)
    rgb[..., 1] = np.clip(base[..., 0] + 20, 0, 255)
    rgb[..., 2] = np.clip(base[..., 0] + 16, 0, 255)
    return rgb


def _linac_room_background_rgb(origin: np.ndarray, dirs: np.ndarray, background_depth_m: float) -> np.ndarray:
    points = origin + dirs * background_depth_m
    base = np.full((*dirs.shape[:2], 3), 176, dtype=np.float64)
    blue_glow = np.exp(-((points[..., 0] / 0.75) ** 2 + ((points[..., 2] - 0.55) / 0.45) ** 2))
    base[..., 0] -= 58 * blue_glow
    base[..., 1] += 24 * blue_glow
    base[..., 2] += 72 * blue_glow
    stripe = ((np.floor(points[..., 0] * 2.2) + np.floor(points[..., 2] * 2.2)) % 2)
    base += stripe[..., None] * 10
    return np.clip(base, 0, 255).astype(np.uint8)


def _floor_texture(points: np.ndarray) -> np.ndarray:
    checker = ((np.floor(points[:, 0] * 4) + np.floor(points[:, 1] * 4)) % 2)
    base = np.where(checker[:, None] > 0, 174, 138)
    rgb = np.repeat(base.astype(np.uint8), 3, axis=1)
    rgb[:, 1] = np.clip(rgb[:, 1] + 4, 0, 255)
    rgb[:, 2] = np.clip(rgb[:, 2] + 8, 0, 255)
    return rgb


def _couch_texture(points: np.ndarray, color: np.ndarray) -> np.ndarray:
    stripe = ((np.floor(points[:, 0] * 18) % 2) > 0).astype(np.float64)
    shade = 0.82 + 0.18 * stripe
    rgb = color[None, :].astype(np.float64) * shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _carbon_couch_texture(points: np.ndarray) -> np.ndarray:
    fine = ((np.floor((points[:, 0] + points[:, 1]) * 38) + np.floor((points[:, 0] - points[:, 1]) * 34)) % 2)
    coarse = ((np.floor(points[:, 0] * 5) + np.floor(points[:, 1] * 7)) % 2)
    base = np.array([30, 34, 38], dtype=np.float64)
    shade = 0.72 + 0.18 * fine + 0.08 * coarse
    rgb = base[None, :] * shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _wall_texture(points: np.ndarray) -> np.ndarray:
    checker = ((np.floor(points[:, 0] * 3) + np.floor(points[:, 2] * 3)) % 2)
    base = np.where(checker[:, None] > 0, 188, 154)
    rgb = np.repeat(base.astype(np.uint8), 3, axis=1)
    rgb[:, 0] = np.clip(rgb[:, 0] + 10, 0, 255)
    return rgb


def _object_texture(points: np.ndarray, color: np.ndarray) -> np.ndarray:
    stripe = ((np.floor(points[:, 0] * 14) + np.floor(points[:, 1] * 11) + np.floor(points[:, 2] * 9)) % 2)
    shade = np.where(stripe > 0, 1.0, 0.72)
    rgb = color[None, :].astype(np.float64) * shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _fiducial_cube_texture(
    points: np.ndarray,
    center: np.ndarray,
    size_m: float,
    hit_axis: np.ndarray,
    hit_sign: np.ndarray,
) -> np.ndarray:
    local = (points - center) / size_m + 0.5
    rgb = np.full((points.shape[0], 3), np.array([226, 228, 222], dtype=np.uint8), dtype=np.uint8)
    edge = np.min(np.stack([local, 1.0 - local], axis=-1), axis=-1)
    edge_line = np.any(edge < 0.035, axis=1)
    rgb[edge_line] = np.array([172, 176, 172], dtype=np.uint8)

    for i in range(points.shape[0]):
        axis = int(hit_axis[i])
        sign = int(hit_sign[i])
        axes = [a for a in range(3) if a != axis]
        uv = local[i, axes]
        holes = _cube_hole_layout(axis, sign)
        for hole_uv, radius in holes:
            d = np.linalg.norm(uv - hole_uv)
            if d < radius:
                rgb[i] = np.array([18, 20, 20], dtype=np.uint8)
            elif d < radius * 1.45:
                rgb[i] = np.array([82, 86, 84], dtype=np.uint8)
        if abs(uv[0] - 0.5) < 0.011 or abs(uv[1] - 0.5) < 0.011:
            rgb[i] = np.minimum(rgb[i].astype(np.int16) + np.array([18, 16, 12]), 255).astype(np.uint8)
    return rgb


def _cube_hole_layout(axis: int, sign: int) -> list[tuple[np.ndarray, float]]:
    base = [
        (np.array([0.28, 0.28], dtype=np.float64), 0.055),
        (np.array([0.72, 0.28], dtype=np.float64), 0.042),
        (np.array([0.30, 0.72], dtype=np.float64), 0.045),
        (np.array([0.70, 0.70], dtype=np.float64), 0.052),
        (np.array([0.50, 0.50], dtype=np.float64), 0.030),
    ]
    offset = 0.035 * np.array([axis - 1, sign], dtype=np.float64)
    return [(np.clip(uv + offset, 0.12, 0.88), radius) for uv, radius in base]


def _torso_texture(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    local = points - center
    stripe = ((np.floor((local[:, 0] + 0.5) * 12) + np.floor((local[:, 1] + 0.3) * 10)) % 2)
    base = np.array([96, 126, 178], dtype=np.float64)
    shade = np.where(stripe > 0, 1.0, 0.82)
    z_shade = 0.86 + 0.20 * np.clip(local[:, 2] + 0.15, 0.0, 0.4) / 0.4
    rgb = base[None, :] * shade[:, None] * z_shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _checker_shaded_face(points: np.ndarray, color: np.ndarray) -> np.ndarray:
    texture = ((np.floor(points[:, 0] * 18) + np.floor(points[:, 1] * 18) + np.floor(points[:, 2] * 18)) % 2)
    shade = np.where(texture > 0, 1.0, 0.78)
    z_lambert = 0.88 + 0.12 * np.clip(points[:, 2] + 0.5, 0.0, 1.0)
    shaded = color[None, :].astype(np.float64) * shade[:, None] * z_lambert[:, None]
    return np.clip(shaded, 0, 255).astype(np.uint8)
