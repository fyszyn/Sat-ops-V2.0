"""
sim_world.py — 2D Satellite Inspection Arena & Synchronized 3-Modal Sensor Sim

Generates synchronized frames at every simulation tick:
  - rgb     : np.ndarray (H, W, 3), dtype=uint8   (RGB 0..255)
  - thermal : np.ndarray (H, W),    dtype=float32 (degrees Celsius °C)
  - depth   : np.ndarray (H, W),    dtype=float32 (millimeters mm, optical Z)

Also emits ROS 2–aligned SI dicts for JSON-lines IPC with cpp_core/mission_brain:
  - /inspector/odom  (frame_id="odom", child_frame_id="base_link")
  - /inspector/imu   (frame_id="imu_link")

Geometry matches MissionBrain::Config in cpp_core/mission_brain.cpp:
  - Dock pose      : (0.0, 0.0, 0.0) m, rad
  - Undock staging : (0.8, 0.0, 0.0) m, rad
  - Satellite      : center (3.0, 0.0) m, hull radius 0.90 m
  - Waypoints W1–6 : radius 1.80 m around satellite, facing inward
  - YOLO11n classes: 0=clean, 1=crack, 2=hotspot, 3=dent

Gazebo Fortress / ROS 2 swap path:
  Replace SimWorld.step() and SimWorld.render_cameras() with ROS 2 subscribers
  on /inspector/odom, /inspector/imu, /inspector/rgb/image_raw,
  /inspector/thermal/image_raw, and /inspector/depth/image_raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# Matches YOLO11n class indices in data/space_inspector_best.pt
CLASS_NAMES: Dict[int, str] = {
    0: "clean",
    1: "crack",
    2: "hotspot",
    3: "dent",
}


def wrap_angle(rad: float) -> float:
    """Wrap angle to [-pi, pi] radians."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


@dataclass(frozen=True)
class Pose2D:
    x: float = 0.0      # meters
    y: float = 0.0      # meters
    theta: float = 0.0  # radians [-pi, pi]


@dataclass(frozen=True)
class SurfaceFeature:
    """A surface region/defect anchored on the cylindrical satellite hull."""

    name: str
    class_id: int          # 0=clean, 1=crack, 2=hotspot, 3=dent
    hull_angle_rad: float  # angle on satellite cylinder in world frame (rad)
    height_offset_m: float # vertical offset from satellite equator (m)
    angular_width_rad: float
    height_radius_m: float
    peak_temp_c: float     # thermal signature (°C)
    depth_recess_mm: float # physical surface recess (mm; >0 = deeper)


@dataclass
class WorldConfig:
    # Arena & satellite geometry (meters, radians)
    arena_x_limits: Tuple[float, float] = (-1.5, 6.5)
    arena_y_limits: Tuple[float, float] = (-3.5, 3.5)
    dock_pose: Pose2D = field(default_factory=lambda: Pose2D(0.0, 0.0, 0.0))
    undock_pose: Pose2D = field(default_factory=lambda: Pose2D(0.8, 0.0, 0.0))
    sat_center_x: float = 3.0
    sat_center_y: float = 0.0
    sat_radius_m: float = 0.90
    sat_half_height_m: float = 0.65
    orbit_radius_m: float = 1.80

    # Inspector free-flyer kinematics limits (SI)
    robot_radius_m: float = 0.22
    max_linear_mps: float = 0.60
    max_angular_rps: float = 1.00

    # Camera intrinsics (shared across synchronized RGB / Thermal / Depth)
    img_width: int = 240
    img_height: int = 180
    hfov_deg: float = 60.0
    vfov_deg: float = 45.0
    max_range_mm: float = 6000.0  # 6.0 m max optical depth

    # Baseline temperatures (°C)
    space_temp_c: float = -150.0
    hull_ambient_temp_c: float = 22.0

    # Optional small sensor noise for realistic OpenCV / YOLO testing
    enable_sensor_noise: bool = True
    seed: int = 42


@dataclass
class SensorBundle:
    """Synchronized multi-modal camera frame matching ROS 2 sensor topics."""

    timestamp: float       # seconds
    frame_id: str          # "camera_optical_frame"
    rgb: np.ndarray        # (H, W, 3) uint8, RGB 0..255
    thermal: np.ndarray    # (H, W) float32, °C
    depth: np.ndarray      # (H, W) float32, mm (0.0 = no return / deep space)


class SimWorld:
    """2D physics arena + vectorized cylindrical RGB/Thermal/Depth renderer."""

    def __init__(self, config: Optional[WorldConfig] = None) -> None:
        self.cfg = config or WorldConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        # Robot state in odom frame (SI)
        self.timestamp: float = 0.0
        self.pose: Pose2D = self.cfg.dock_pose
        self.vel_body_x: float = 0.0   # m/s
        self.vel_body_y: float = 0.0   # m/s
        self.vel_world_x: float = 0.0  # m/s
        self.vel_world_y: float = 0.0  # m/s
        self.omega_z: float = 0.0      # rad/s
        self.accel_body_x: float = 0.0 # m/s^2
        self.accel_body_y: float = 0.0 # m/s^2

        self.trajectory: List[Tuple[float, float]] = [(self.pose.x, self.pose.y)]

        # Match MissionBrain W1–W6 ring exactly
        self.waypoints: List[Pose2D] = self._build_waypoints()

        # Place representative hull features aligned with W1–W6 viewing angles
        self.features: List[SurfaceFeature] = self._build_default_features()

        # Precompute camera ray angle tables for fast vectorized rendering
        hfov = math.radians(self.cfg.hfov_deg)
        vfov = math.radians(self.cfg.vfov_deg)
        u = (np.arange(self.cfg.img_width, dtype=np.float32) + 0.5) / self.cfg.img_width
        v = (np.arange(self.cfg.img_height, dtype=np.float32) + 0.5) / self.cfg.img_height
        self._col_angles = (u - 0.5) * hfov               # (W,) rad, left(-) to right(+)
        self._col_cos = np.cos(self._col_angles)          # (W,)
        self._row_tan = np.tan((0.5 - v) * vfov)          # (H,) top(+) to bottom(-)

        # Deterministic sparse starfield for the RGB backdrop
        self._star_mask = self._build_starfield(self.cfg.img_height, self.cfg.img_width)

    def _build_waypoints(self) -> List[Pose2D]:
        wps: List[Pose2D] = []
        for i in range(6):
            orbit_angle = math.pi - i * (math.pi / 3.0)
            wx = self.cfg.sat_center_x + self.cfg.orbit_radius_m * math.cos(orbit_angle)
            wy = self.cfg.sat_center_y + self.cfg.orbit_radius_m * math.sin(orbit_angle)
            look_yaw = wrap_angle(
                math.atan2(self.cfg.sat_center_y - wy, self.cfg.sat_center_x - wx)
            )
            wps.append(Pose2D(x=wx, y=wy, theta=look_yaw))
        return wps

    def _build_default_features(self) -> List[SurfaceFeature]:
        """One inspectable feature facing each station W1–W6."""
        return [
            SurfaceFeature(
                name="panel_w1_nominal",
                class_id=0,  # clean
                hull_angle_rad=math.pi,
                height_offset_m=0.0,
                angular_width_rad=0.28,
                height_radius_m=0.20,
                peak_temp_c=23.5,
                depth_recess_mm=0.0,
            ),
            SurfaceFeature(
                name="crack_w2_upper",
                class_id=1,  # crack
                hull_angle_rad=2.0 * math.pi / 3.0,
                height_offset_m=0.08,
                angular_width_rad=0.24,
                height_radius_m=0.14,
                peak_temp_c=17.0,
                depth_recess_mm=22.0,
            ),
            SurfaceFeature(
                name="hotspot_w3_bus",
                class_id=2,  # hotspot
                hull_angle_rad=math.pi / 3.0,
                height_offset_m=-0.04,
                angular_width_rad=0.22,
                height_radius_m=0.18,
                peak_temp_c=88.5,
                depth_recess_mm=0.0,
            ),
            SurfaceFeature(
                name="dent_w4_aft",
                class_id=3,  # dent
                hull_angle_rad=0.0,
                height_offset_m=0.02,
                angular_width_rad=0.26,
                height_radius_m=0.20,
                peak_temp_c=20.0,
                depth_recess_mm=48.0,
            ),
            SurfaceFeature(
                name="hotspot_w5_radiator",
                class_id=2,  # hotspot
                hull_angle_rad=-math.pi / 3.0,
                height_offset_m=0.10,
                angular_width_rad=0.20,
                height_radius_m=0.16,
                peak_temp_c=74.0,
                depth_recess_mm=0.0,
            ),
            SurfaceFeature(
                name="crack_w6_mount",
                class_id=1,  # crack
                hull_angle_rad=-2.0 * math.pi / 3.0,
                height_offset_m=-0.08,
                angular_width_rad=0.22,
                height_radius_m=0.13,
                peak_temp_c=18.5,
                depth_recess_mm=16.0,
            ),
        ]

    def _build_starfield(self, h: int, w: int) -> np.ndarray:
        stars = self.rng.random((h, w)) > 0.996
        return stars

    def reset(self) -> None:
        """Reset inspector back to the dock at t=0.0 s."""
        self.timestamp = 0.0
        self.pose = self.cfg.dock_pose
        self.vel_body_x = 0.0
        self.vel_body_y = 0.0
        self.vel_world_x = 0.0
        self.vel_world_y = 0.0
        self.omega_z = 0.0
        self.accel_body_x = 0.0
        self.accel_body_y = 0.0
        self.trajectory = [(self.pose.x, self.pose.y)]

    def step(self, cmd_vel: Dict, dt: float) -> None:
        """
        Advance 2D holonomic kinematics by dt seconds using a ROS 2 Twist dict:
          {"linear": {"x": ..., "y": ...}, "angular": {"z": ...}}
        """
        if dt <= 0.0:
            return

        linear = cmd_vel.get("linear", {})
        angular = cmd_vel.get("angular", {})

        vx_cmd = clamp(float(linear.get("x", 0.0)), -self.cfg.max_linear_mps, self.cfg.max_linear_mps)
        vy_cmd = clamp(float(linear.get("y", 0.0)), -self.cfg.max_linear_mps, self.cfg.max_linear_mps)
        wz_cmd = clamp(float(angular.get("z", 0.0)), -self.cfg.max_angular_rps, self.cfg.max_angular_rps)

        # Estimate body-frame linear acceleration for /inspector/imu
        self.accel_body_x = (vx_cmd - self.vel_body_x) / dt
        self.accel_body_y = (vy_cmd - self.vel_body_y) / dt

        self.vel_body_x = vx_cmd
        self.vel_body_y = vy_cmd
        self.omega_z = wz_cmd

        # Rotate body-frame velocity (base_link) -> world frame (odom)
        c = math.cos(self.pose.theta)
        s = math.sin(self.pose.theta)
        vx_w = c * vx_cmd - s * vy_cmd
        vy_w = s * vx_cmd + c * vy_cmd
        self.vel_world_x = vx_w
        self.vel_world_y = vy_w

        nx = clamp(self.pose.x + vx_w * dt, *self.cfg.arena_x_limits)
        ny = clamp(self.pose.y + vy_w * dt, *self.cfg.arena_y_limits)
        ntheta = wrap_angle(self.pose.theta + wz_cmd * dt)

        # Prevent inspector from clipping into the satellite hull
        dx = nx - self.cfg.sat_center_x
        dy = ny - self.cfg.sat_center_y
        dist = math.hypot(dx, dy)
        min_dist = self.cfg.sat_radius_m + self.cfg.robot_radius_m
        if dist < min_dist and dist > 1e-6:
            scale = min_dist / dist
            nx = self.cfg.sat_center_x + dx * scale
            ny = self.cfg.sat_center_y + dy * scale

        self.pose = Pose2D(x=nx, y=ny, theta=ntheta)
        self.timestamp += dt

        last_x, last_y = self.trajectory[-1]
        if math.hypot(nx - last_x, ny - last_y) >= 0.03:
            self.trajectory.append((nx, ny))
            if len(self.trajectory) > 800:
                self.trajectory.pop(0)

    def odom_message(self) -> Dict:
        """ROS 2 nav_msgs/Odometry-aligned JSON-lines payload."""
        return {
            "topic": "/inspector/odom",
            "timestamp": round(self.timestamp, 4),
            "frame_id": "odom",
            "child_frame_id": "base_link",
            "pose": {
                "x": round(self.pose.x, 4),
                "y": round(self.pose.y, 4),
                "theta": round(self.pose.theta, 4),
            },
            "twist": {
                "linear": {
                    "x": round(self.vel_body_x, 4),
                    "y": round(self.vel_body_y, 4),
                    "z": 0.0,
                },
                "angular": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": round(self.omega_z, 4),
                },
            },
        }

    def imu_message(self) -> Dict:
        """ROS 2 sensor_msgs/Imu-aligned JSON-lines payload."""
        return {
            "topic": "/inspector/imu",
            "timestamp": round(self.timestamp, 4),
            "frame_id": "imu_link",
            "yaw": round(self.pose.theta, 4),
            "angular_velocity_z": round(self.omega_z, 4),
            "linear_accel_x": round(self.accel_body_x, 4),
            "linear_accel_y": round(self.accel_body_y, 4),
        }

    def visible_ground_truth(self) -> List[Dict]:
        """Return ground-truth hull features currently inside the camera FOV."""
        hfov_half = math.radians(self.cfg.hfov_deg) * 0.5
        visible: List[Dict] = []

        for feat in self.features:
            fx = self.cfg.sat_center_x + self.cfg.sat_radius_m * math.cos(feat.hull_angle_rad)
            fy = self.cfg.sat_center_y + self.cfg.sat_radius_m * math.sin(feat.hull_angle_rad)

            dx = fx - self.pose.x
            dy = fy - self.pose.y
            dist_m = math.hypot(dx, dy)
            bearing = wrap_angle(math.atan2(dy, dx) - self.pose.theta)

            # Back-face check: surface normal must face toward the inspector camera
            nx = math.cos(feat.hull_angle_rad)
            ny = math.sin(feat.hull_angle_rad)
            facing_dot = (-(dx) * nx + -(dy) * ny) / max(dist_m, 1e-6)

            if abs(bearing) <= hfov_half and facing_dot > 0.25 and dist_m <= self.cfg.max_range_mm / 1000.0:
                visible.append({
                    "name": feat.name,
                    "class_id": feat.class_id,
                    "label": CLASS_NAMES[feat.class_id],
                    "world_x": round(fx, 4),
                    "world_y": round(fy, 4),
                    "depth_m": round(dist_m, 4),
                    "bearing_rad": round(bearing, 4),
                    "peak_temp_c": feat.peak_temp_c,
                })
        return visible

    def render_cameras(self) -> SensorBundle:
        """
        Render synchronized RGB (uint8), Thermal (float32 °C), and Depth (float32 mm)
        by casting rays against the cylindrical satellite hull.
        """
        h, w = self.cfg.img_height, self.cfg.img_width

        # Initialize deep-space background buffers
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[self._star_mask] = np.array([210, 220, 240], dtype=np.uint8)

        thermal = np.full((h, w), self.cfg.space_temp_c, dtype=np.float32)
        depth = np.zeros((h, w), dtype=np.float32)  # 0.0 mm = invalid / deep space

        # 2D ray-circle intersection per image column
        ox = self.pose.x - self.cfg.sat_center_x
        oy = self.pose.y - self.cfg.sat_center_y
        ray_angles = self.pose.theta + self._col_angles
        dx = np.cos(ray_angles)
        dy = np.sin(ray_angles)

        b = ox * dx + oy * dy
        c = ox * ox + oy * oy - self.cfg.sat_radius_m ** 2
        disc = b * b - c

        col_hit = disc >= 0.0
        t_col = np.full(w, np.inf, dtype=np.float32)
        t_col[col_hit] = -b[col_hit] - np.sqrt(disc[col_hit])
        col_hit &= t_col > 0.05

        z_depth_col_m = t_col * self._col_cos
        col_hit &= (z_depth_col_m * 1000.0) <= self.cfg.max_range_mm

        if np.any(col_hit):
            # Surface angle & Lambertian shading (sun light from upper-left front)
            hx = ox + t_col * dx
            hy = oy + t_col * dy
            surf_ang = np.arctan2(hy, hx)  # (W,)

            nx = np.cos(surf_ang)
            ny = np.sin(surf_ang)
            sun_x, sun_y = -0.65, 0.55
            sun_norm = math.hypot(sun_x, sun_y)
            ndotl = np.clip((nx * sun_x + ny * sun_y) / sun_norm, 0.0, 1.0)
            col_shade = (0.35 + 0.65 * ndotl).astype(np.float32)  # (W,)

            # Project hit columns vertically onto cylinder [-sat_half_height_m, +sat_half_height_m]
            z_world = self._row_tan[:, None] * z_depth_col_m[None, :]  # (H, W)
            hit_mask = col_hit[None, :] & (np.abs(z_world) <= self.cfg.sat_half_height_m)

            # Base gold/silver MLI spacecraft hull texture + panel seams
            ang_grid = np.broadcast_to(surf_ang[None, :], (h, w))
            shade_grid = np.broadcast_to(col_shade[None, :], (h, w))
            seam_v = np.abs(np.sin(ang_grid * 6.0)) < 0.03
            seam_h = np.abs(z_world % 0.32 - 0.16) > 0.152

            base_r = np.clip(182.0 * shade_grid, 0, 255)
            base_g = np.clip(164.0 * shade_grid, 0, 255)
            base_b = np.clip(124.0 * shade_grid, 0, 255)

            rgb_r = rgb[:, :, 0].astype(np.float32)
            rgb_g = rgb[:, :, 1].astype(np.float32)
            rgb_b = rgb[:, :, 2].astype(np.float32)

            rgb_r[hit_mask] = base_r[hit_mask]
            rgb_g[hit_mask] = base_g[hit_mask]
            rgb_b[hit_mask] = base_b[hit_mask]

            seam_mask = hit_mask & (seam_v | seam_h)
            rgb_r[seam_mask] *= 0.48
            rgb_g[seam_mask] *= 0.48
            rgb_b[seam_mask] *= 0.48

            # Populate baseline thermal & optical depth on the hull
            hull_temp = self.cfg.hull_ambient_temp_c + 8.0 * (shade_grid - 0.5)
            thermal[hit_mask] = hull_temp[hit_mask]

            depth_mm_grid = np.broadcast_to((z_depth_col_m * 1000.0)[None, :], (h, w))
            depth[hit_mask] = depth_mm_grid[hit_mask]

            # Paint surface features / defects into ALL THREE synchronized modalities
            for feat in self.features:
                d_ang = (ang_grid - feat.hull_angle_rad + math.pi) % (2.0 * math.pi) - math.pi
                dz = z_world - feat.height_offset_m
                norm_a = d_ang / max(feat.angular_width_rad, 1e-4)
                norm_z = dz / max(feat.height_radius_m, 1e-4)
                r2 = norm_a * norm_a + norm_z * norm_z

                if feat.class_id == 1:
                    # CRACK: jagged dark fissure line + subtle depth recess
                    jagged = 0.08 * np.sin(norm_a * 14.0)
                    fissure = hit_mask & (np.abs(norm_a) <= 1.0) & (np.abs(norm_z - jagged) < 0.14)
                    rgb_r[fissure] = 28.0
                    rgb_g[fissure] = 24.0
                    rgb_b[fissure] = 26.0
                    thermal[fissure] = feat.peak_temp_c
                    depth[fissure] += feat.depth_recess_mm

                elif feat.class_id == 2:
                    # HOTSPOT: Gaussian thermal bloom + amber/orange visual scorch
                    gauss = np.exp(-2.2 * r2).astype(np.float32)
                    hotspot_mask = hit_mask & (r2 <= 1.8)
                    thermal[hotspot_mask] = np.maximum(
                        thermal[hotspot_mask],
                        self.cfg.hull_ambient_temp_c
                        + (feat.peak_temp_c - self.cfg.hull_ambient_temp_c) * gauss[hotspot_mask],
                    )
                    rgb_r[hotspot_mask] = np.clip(rgb_r[hotspot_mask] + 135.0 * gauss[hotspot_mask], 0, 255)
                    rgb_g[hotspot_mask] = np.clip(rgb_g[hotspot_mask] - 50.0 * gauss[hotspot_mask], 0, 255)
                    rgb_b[hotspot_mask] = np.clip(rgb_b[hotspot_mask] - 85.0 * gauss[hotspot_mask], 0, 255)

                elif feat.class_id == 3:
                    # DENT: shaded concave crater + physical depth recess in mm
                    crater = hit_mask & (r2 <= 1.0)
                    rim = hit_mask & (r2 > 0.72) & (r2 <= 1.15)
                    profile = np.clip(1.0 - r2, 0.0, 1.0).astype(np.float32)
                    rgb_r[crater] *= 0.42 + 0.35 * (1.0 - profile[crater])
                    rgb_g[crater] *= 0.42 + 0.35 * (1.0 - profile[crater])
                    rgb_b[crater] *= 0.46 + 0.35 * (1.0 - profile[crater])
                    rgb_r[rim] = np.clip(rgb_r[rim] * 1.18, 0, 255)
                    rgb_g[rim] = np.clip(rgb_g[rim] * 1.18, 0, 255)
                    rgb_b[rim] = np.clip(rgb_b[rim] * 1.18, 0, 255)
                    thermal[crater] = feat.peak_temp_c + 2.0 * (1.0 - profile[crater])
                    depth[crater] += feat.depth_recess_mm * profile[crater]

            rgb[:, :, 0] = np.clip(rgb_r, 0, 255).astype(np.uint8)
            rgb[:, :, 1] = np.clip(rgb_g, 0, 255).astype(np.uint8)
            rgb[:, :, 2] = np.clip(rgb_b, 0, 255).astype(np.uint8)

        # Add light realistic sensor noise
        if self.cfg.enable_sensor_noise:
            rgb_noise = self.rng.integers(-2, 3, size=rgb.shape, dtype=np.int16)
            rgb = np.clip(rgb.astype(np.int16) + rgb_noise, 0, 255).astype(np.uint8)

            thermal += self.rng.normal(0.0, 0.35, size=thermal.shape).astype(np.float32)

            valid_depth = depth > 0.0
            depth[valid_depth] = np.clip(
                depth[valid_depth] + self.rng.normal(0.0, 2.5, size=int(valid_depth.sum())).astype(np.float32),
                1.0,
                self.cfg.max_range_mm,
            )

        return SensorBundle(
            timestamp=round(self.timestamp, 4),
            frame_id="camera_optical_frame",
            rgb=rgb,
            thermal=thermal,
            depth=depth,
        )


if __name__ == "__main__":
    world = SimWorld()
    print("[STATE] SimWorld initialized. Waypoints W1-W6:")
    for idx, wp in enumerate(world.waypoints, start=1):
        print(f"[STATE]   W{idx}: x={wp.x:.2f}m, y={wp.y:.2f}m, theta={wp.theta:.2f}rad")

    # Jump to W3 (facing hotspot_w3_bus) to verify synchronized 3-modal output
    world.pose = world.waypoints[2]
    world.step({"linear": {"x": 0.0, "y": 0.0}, "angular": {"z": 0.0}}, dt=0.1)

    bundle = world.render_cameras()
    print("[PUB]", json.dumps(world.odom_message()))
    print("[PUB]", json.dumps(world.imu_message()))
    print(
        f"[PUB] rgb={bundle.rgb.shape} {bundle.rgb.dtype} "
        f"| thermal={bundle.thermal.shape} {bundle.thermal.dtype} "
        f"min={bundle.thermal.min():.1f}C max={bundle.thermal.max():.1f}C "
        f"| depth={bundle.depth.shape} {bundle.depth.dtype} "
        f"max={bundle.depth.max():.1f}mm"
    )
    print("[STATE] visible_ground_truth =", json.dumps(world.visible_ground_truth()))
