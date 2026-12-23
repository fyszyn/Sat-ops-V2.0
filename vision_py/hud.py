"""
hud.py — Lightweight OpenCV Telemetry & 3-Modal Camera Window

Layout (1000 x 600, zero stretching on native 240x180 sensor feeds):
  +--------------------------------------+----------------------+
  |                                      |  RGB (uint8) + Boxes |
  |         2D Arena Map (SI m)          +----------------------+
  |  Dock / Undock / Satellite / W1–W6   |  Thermal (°C)        |
  |  Inspector pose + FOV + trail        +----------------------+
  |                                      |  Depth (mm)          |
  +--------------------------------------+----------------------+
  |  State / Pose / cmd_vel / Findings / Hotkeys                |
  +-------------------------------------------------------------+

Hotkeys:
  S = START mission       P = PAUSE         R = RESUME
  H = RETURN to dock      E = E-STOP        X = RESET
  WAZD = MANUAL translate J/L = MANUAL yaw  Q / Esc = Quit
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from detector import Finding
from sim_world import CLASS_NAMES, SensorBundle, SimWorld


# BGR colors (OpenCV convention)
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (90, 210, 120),   # clean   -> green
    1: (60, 205, 255),   # crack   -> amber/yellow
    2: (60, 75, 255),    # hotspot -> red-orange
    3: (255, 165, 65),   # dent    -> cyan-blue
}

STATE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "IDLE": (160, 165, 175),
    "UNDOCK": (255, 190, 60),
    "INSPECT": (90, 220, 130),
    "RETURN": (255, 175, 80),
    "DOCKED": (100, 230, 190),
    "PAUSED": (60, 210, 255),
    "EMERGENCY_STOP": (60, 60, 255),
    "MANUAL": (235, 130, 255),
}


class SpaceInspectorHUD:
    """Renders the 2D arena, 3 synchronized camera feeds, and telemetry bar."""

    WIN_NAME = "Space Inspector (C++17 + OpenCV + ROS 2 Ready)"
    WIDTH = 1000
    HEIGHT = 600

    MAP_RECT = (20, 20, 700, 440)     # x, y, w, h
    TELEM_RECT = (20, 472, 700, 108)  # x, y, w, h
    FEED_X = 740
    FEED_W = 240
    FEED_H = 180
    FEED_GAP = 10
    FEED_Y0 = 20

    def __init__(self) -> None:
        self._window_ready = False

    def _ensure_window(self) -> None:
        if not self._window_ready:
            cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_AUTOSIZE)
            self._window_ready = True

    def close(self) -> None:
        if self._window_ready:
            cv2.destroyWindow(self.WIN_NAME)
            self._window_ready = False

    def render(
        self,
        world: SimWorld,
        bundle: SensorBundle,
        findings: List[Finding],
        state_msg: Dict,
        cmd_vel: Dict,
        total_findings: int,
    ) -> np.ndarray:
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (18, 22, 28), dtype=np.uint8)

        self._draw_map(canvas, world, state_msg)
        self._draw_telemetry(canvas, world, state_msg, cmd_vel, findings, total_findings)
        self._draw_camera_feeds(canvas, bundle, findings)

        return canvas

    def show(self, frame: np.ndarray) -> int:
        self._ensure_window()
        cv2.imshow(self.WIN_NAME, frame)
        return cv2.waitKey(1) & 0xFF

    # ------------------------------------------------------------------
    # Panel 1: 2D arena map (meters -> pixels)
    # ------------------------------------------------------------------

    def _world_to_map(self, world: SimWorld, x_m: float, y_m: float) -> Tuple[int, int]:
        mx, my, mw, mh = self.MAP_RECT
        x_min, x_max = world.cfg.arena_x_limits
        y_min, y_max = world.cfg.arena_y_limits

        scale_x = mw / (x_max - x_min)
        scale_y = mh / (y_max - y_min)
        scale = min(scale_x, scale_y)

        # Center arena nicely inside the map rectangle (+y points UP on map)
        draw_w = (x_max - x_min) * scale
        draw_h = (y_max - y_min) * scale
        ox = mx + 0.5 * (mw - draw_w)
        oy = my + 0.5 * (mh - draw_h)

        px = int(round(ox + (x_m - x_min) * scale))
        py = int(round(oy + (y_max - y_m) * scale))
        return px, py

    def _draw_map(self, canvas: np.ndarray, world: SimWorld, state_msg: Dict) -> None:
        mx, my, mw, mh = self.MAP_RECT
        cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), (26, 31, 40), -1)
        cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), (58, 68, 84), 1)

        # 1.0 m grid lines
        x_min, x_max = world.cfg.arena_x_limits
        y_min, y_max = world.cfg.arena_y_limits
        for gx in range(int(math.ceil(x_min)), int(math.floor(x_max)) + 1):
            p1 = self._world_to_map(world, gx, y_min)
            p2 = self._world_to_map(world, gx, y_max)
            cv2.line(canvas, p1, p2, (36, 43, 54), 1)
        for gy in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1):
            p1 = self._world_to_map(world, x_min, gy)
            p2 = self._world_to_map(world, x_max, gy)
            cv2.line(canvas, p1, p2, (36, 43, 54), 1)

        # Orbit circle (W1–W6 ring)
        sat_px = self._world_to_map(world, world.cfg.sat_center_x, world.cfg.sat_center_y)
        ref_px = self._world_to_map(
            world, world.cfg.sat_center_x + world.cfg.orbit_radius_m, world.cfg.sat_center_y
        )
        orbit_r_px = abs(ref_px[0] - sat_px[0])
        cv2.circle(canvas, sat_px, orbit_r_px, (65, 80, 102), 1, cv2.LINE_AA)

        # Dock & Undock staging markers
        dock_px = self._world_to_map(world, world.cfg.dock_pose.x, world.cfg.dock_pose.y)
        undock_px = self._world_to_map(world, world.cfg.undock_pose.x, world.cfg.undock_pose.y)
        cv2.rectangle(canvas, (dock_px[0] - 8, dock_px[1] - 8), (dock_px[0] + 8, dock_px[1] + 8), (110, 210, 180), 2)
        cv2.putText(canvas, "DOCK", (dock_px[0] - 18, dock_px[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 210, 190), 1, cv2.LINE_AA)
        cv2.circle(canvas, undock_px, 4, (140, 160, 185), -1)

        # Satellite body cylinder
        sat_edge_px = self._world_to_map(
            world, world.cfg.sat_center_x + world.cfg.sat_radius_m, world.cfg.sat_center_y
        )
        sat_r_px = abs(sat_edge_px[0] - sat_px[0])
        cv2.circle(canvas, sat_px, sat_r_px, (72, 92, 110), -1, cv2.LINE_AA)
        cv2.circle(canvas, sat_px, sat_r_px, (150, 168, 188), 2, cv2.LINE_AA)
        cv2.putText(canvas, "TARGET SAT", (sat_px[0] - 36, sat_px[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 238), 1, cv2.LINE_AA)

        # Draw ground-truth surface feature markers on satellite rim
        for feat in world.features:
            fx = world.cfg.sat_center_x + world.cfg.sat_radius_m * math.cos(feat.hull_angle_rad)
            fy = world.cfg.sat_center_y + world.cfg.sat_radius_m * math.sin(feat.hull_angle_rad)
            fpx = self._world_to_map(world, fx, fy)
            cv2.circle(canvas, fpx, 5, CLASS_COLORS_BGR.get(feat.class_id, (200, 200, 200)), -1, cv2.LINE_AA)

        # Waypoints W1–W6
        active_wp = int(state_msg.get("waypoint_index", -1))
        state_name = str(state_msg.get("state", "IDLE"))
        for i, wp in enumerate(world.waypoints):
            wpx = self._world_to_map(world, wp.x, wp.y)
            is_active = state_name == "INSPECT" and i == active_wp
            color = (70, 235, 145) if is_active else (140, 160, 190)
            cv2.circle(canvas, wpx, 6 if is_active else 4, color, -1 if is_active else 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"W{i + 1}",
                (wpx[0] + 7, wpx[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

        # Inspector trajectory breadcrumb
        if len(world.trajectory) >= 2:
            pts = np.array([self._world_to_map(world, px, py) for px, py in world.trajectory], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (95, 185, 255), 1, cv2.LINE_AA)

        # Camera FOV cone
        rob_px = self._world_to_map(world, world.pose.x, world.pose.y)
        cone_len_m = 2.0
        half_fov = math.radians(world.cfg.hfov_deg) * 0.5
        left_px = self._world_to_map(
            world,
            world.pose.x + cone_len_m * math.cos(world.pose.theta + half_fov),
            world.pose.y + cone_len_m * math.sin(world.pose.theta + half_fov),
        )
        right_px = self._world_to_map(
            world,
            world.pose.x + cone_len_m * math.cos(world.pose.theta - half_fov),
            world.pose.y + cone_len_m * math.sin(world.pose.theta - half_fov),
        )
        overlay = canvas.copy()
        cone_poly = np.array([rob_px, left_px, right_px], dtype=np.int32)
        cv2.fillConvexPoly(overlay, cone_poly, (70, 120, 150))
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)
        cv2.line(canvas, rob_px, left_px, (110, 195, 230), 1, cv2.LINE_AA)
        cv2.line(canvas, rob_px, right_px, (110, 195, 230), 1, cv2.LINE_AA)

        # Inspector triangle pointing along theta
        nose = (
            world.pose.x + 0.24 * math.cos(world.pose.theta),
            world.pose.y + 0.24 * math.sin(world.pose.theta),
        )
        tail_l = (
            world.pose.x + 0.16 * math.cos(world.pose.theta + 2.4),
            world.pose.y + 0.16 * math.sin(world.pose.theta + 2.4),
        )
        tail_r = (
            world.pose.x + 0.16 * math.cos(world.pose.theta - 2.4),
            world.pose.y + 0.16 * math.sin(world.pose.theta - 2.4),
        )
        tri = np.array(
            [
                self._world_to_map(world, *nose),
                self._world_to_map(world, *tail_l),
                self._world_to_map(world, *tail_r),
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, tri, (245, 245, 250))
        cv2.polylines(canvas, [tri], True, (40, 180, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "2D ARENA (SI meters, frame_id=odom)",
            (mx + 12, my + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (195, 208, 224),
            1,
            cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Panel 2: 3 synchronized camera feeds (native 240x180 each)
    # ------------------------------------------------------------------

    def _draw_camera_feeds(
        self, canvas: np.ndarray, bundle: SensorBundle, findings: List[Finding]
    ) -> None:
        # 1) RGB feed (convert RGB -> BGR for OpenCV)
        rgb_vis = cv2.cvtColor(bundle.rgb, cv2.COLOR_RGB2BGR)
        if rgb_vis.shape[:2] != (self.FEED_H, self.FEED_W):
            rgb_vis = cv2.resize(rgb_vis, (self.FEED_W, self.FEED_H))
        sx = self.FEED_W / float(bundle.rgb.shape[1])
        sy = self.FEED_H / float(bundle.rgb.shape[0])

        for f in findings:
            x1 = int(f.bbox[0] * sx)
            y1 = int(f.bbox[1] * sy)
            x2 = int(f.bbox[2] * sx)
            y2 = int(f.bbox[3] * sy)
            color = CLASS_COLORS_BGR.get(f.class_id, (255, 255, 255))
            cv2.rectangle(rgb_vis, (x1, y1), (x2, y2), color, 1)
            tag = f"{f.label} {f.confidence:.2f}"
            cv2.putText(rgb_vis, tag, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

        self._blit_feed(canvas, 0, rgb_vis, "RGB uint8 (/inspector/rgb/image_raw)")

        # 2) Thermal feed (°C -> INFERNO colormap)
        t_norm = np.clip((bundle.thermal - (-10.0)) / (100.0 - (-10.0)), 0.0, 1.0)
        t_u8 = (t_norm * 255.0).astype(np.uint8)
        therm_vis = cv2.applyColorMap(t_u8, cv2.COLORMAP_INFERNO)
        therm_vis[bundle.thermal < -50.0] = (14, 10, 22)
        if therm_vis.shape[:2] != (self.FEED_H, self.FEED_W):
            therm_vis = cv2.resize(therm_vis, (self.FEED_W, self.FEED_H))
        peak_t = float(np.max(bundle.thermal))
        self._blit_feed(canvas, 1, therm_vis, f"THERMAL float32  max={peak_t:.1f}C")

        # 3) Depth feed (mm -> TURBO colormap; 0.0 mm stays black)
        valid = bundle.depth > 0.0
        d_norm = np.clip((bundle.depth - 500.0) / (2800.0 - 500.0), 0.0, 1.0)
        d_u8 = (d_norm * 255.0).astype(np.uint8)
        depth_vis = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
        depth_vis[~valid] = (12, 14, 18)
        if depth_vis.shape[:2] != (self.FEED_H, self.FEED_W):
            depth_vis = cv2.resize(depth_vis, (self.FEED_W, self.FEED_H))
        med_d = float(np.median(bundle.depth[valid])) if np.any(valid) else 0.0
        self._blit_feed(canvas, 2, depth_vis, f"DEPTH float32  med={med_d:.0f}mm")

    def _blit_feed(self, canvas: np.ndarray, row_idx: int, img: np.ndarray, title: str) -> None:
        x = self.FEED_X
        y = self.FEED_Y0 + row_idx * (self.FEED_H + self.FEED_GAP)
        canvas[y : y + self.FEED_H, x : x + self.FEED_W] = img
        cv2.rectangle(canvas, (x, y), (x + self.FEED_W, y + self.FEED_H), (70, 82, 98), 1)
        cv2.rectangle(canvas, (x, y), (x + self.FEED_W, y + 18), (16, 20, 26), -1)
        cv2.putText(canvas, title, (x + 6, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 230, 240), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Panel 3: Telemetry & hotkey bar
    # ------------------------------------------------------------------

    def _draw_telemetry(
        self,
        canvas: np.ndarray,
        world: SimWorld,
        state_msg: Dict,
        cmd_vel: Dict,
        findings: List[Finding],
        total_findings: int,
    ) -> None:
        tx, ty, tw, th = self.TELEM_RECT
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (26, 31, 40), -1)
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (58, 68, 84), 1)

        state_name = str(state_msg.get("state", "IDLE"))
        wp_idx = int(state_msg.get("waypoint_index", 0))
        wp_total = int(state_msg.get("total_waypoints", 6))
        badge_color = STATE_COLORS_BGR.get(state_name, (180, 180, 180))

        # State badge
        cv2.rectangle(canvas, (tx + 12, ty + 12), (tx + 190, ty + 42), badge_color, -1)
        cv2.putText(
            canvas,
            state_name,
            (tx + 22, ty + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (18, 20, 24),
            2,
            cv2.LINE_AA,
        )

        # Right of badge: pose + velocity
        lin = cmd_vel.get("linear", {})
        ang = cmd_vel.get("angular", {})
        line1 = (
            f"t={world.timestamp:6.2f}s   WP=W{wp_idx + 1}/{wp_total}   "
            f"pose=({world.pose.x:+.2f}, {world.pose.y:+.2f} m, {world.pose.theta:+.2f} rad)"
        )
        line2 = (
            f"cmd_vel: lin.x={float(lin.get('x', 0.0)):+.2f}  "
            f"lin.y={float(lin.get('y', 0.0)):+.2f} m/s  "
            f"ang.z={float(ang.get('z', 0.0)):+.2f} rad/s   "
            f"findings={total_findings}"
        )
        cv2.putText(canvas, line1, (tx + 206, ty + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 230, 242), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (tx + 14, ty + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 210, 245), 1, cv2.LINE_AA)

        if findings:
            top = findings[0]
            find_txt = (
                f"ACTIVE: {top.label} ({top.source}, {top.confidence:.2f}) "
                f"temp={top.temperature_c:.1f}C depth={top.depth_m:.2f}m"
            )
            find_col = CLASS_COLORS_BGR.get(top.class_id, (220, 220, 220))
        else:
            find_txt = f"ACTIVE: {CLASS_NAMES[0]} (no anomaly in FOV)"
            find_col = (140, 190, 155)
        cv2.putText(canvas, find_txt, (tx + 14, ty + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.40, find_col, 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "[S]tart [P]ause [R]esume [H]ome [E]STOP [X]Reset [WAZD+J/L]Manual [Q/Esc]Quit",
            (tx + 14, ty + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (140, 155, 175),
            1,
            cv2.LINE_AA,
        )


def poll_key_command(key: int, timestamp: float) -> Tuple[bool, Optional[Dict]]:
    """
    Map an OpenCV key code to (should_quit, optional /inspector/mission_cmd dict).
    """
    if key in (27, ord("q"), ord("Q")):
        return True, None

    base = {"topic": "/inspector/mission_cmd", "timestamp": round(timestamp, 4), "frame_id": "base_link"}

    if key in (ord("s"), ord("S")):
        return False, {**base, "command": "START"}
    if key in (ord("p"), ord("P")):
        return False, {**base, "command": "PAUSE"}
    if key in (ord("r"), ord("R")):
        return False, {**base, "command": "RESUME"}
    if key in (ord("h"), ord("H")):
        return False, {**base, "command": "RETURN"}
    if key in (ord("e"), ord("E")):
        return False, {**base, "command": "EMERGENCY_STOP"}
    if key in (ord("x"), ord("X")):
        return False, {**base, "command": "RESET"}

    # Manual holonomic jog (body frame base_link; Z reverses since S starts mission)
    manual_map = {
        ord("w"): (0.35, 0.0, 0.0),
        ord("W"): (0.35, 0.0, 0.0),
        ord("z"): (-0.35, 0.0, 0.0),
        ord("Z"): (-0.35, 0.0, 0.0),
        ord("a"): (0.0, 0.35, 0.0),
        ord("A"): (0.0, 0.35, 0.0),
        ord("d"): (0.0, -0.35, 0.0),
        ord("D"): (0.0, -0.35, 0.0),
        ord("j"): (0.0, 0.0, 0.55),
        ord("J"): (0.0, 0.0, 0.55),
        ord("l"): (0.0, 0.0, -0.55),
        ord("L"): (0.0, 0.0, -0.55),
    }
    if key in manual_map:
        lx, ly, az = manual_map[key]
        return False, {
            **base,
            "command": "MANUAL",
            "linear": {"x": lx, "y": ly, "z": 0.0},
            "angular": {"z": az},
        }

    return False, None
