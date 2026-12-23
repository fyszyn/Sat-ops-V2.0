"""
detector.py — Hybrid OpenCV + YOLO11n Defect Detector for Space Inspector

Combines two complementary pipelines over a synchronized SensorBundle:
  1. Classical OpenCV thresholds (explainable, physics-grounded):
       - Hotspot (class 2): thermal >= hotspot_temp_c (°C)
       - Dent    (class 3): local depth recess >= dent_recess_mm (mm)
       - Crack   (class 1): dark elongated RGB fissure inside hull mask
  2. Trained YOLO11n model (`data/space_inspector_best.pt`):
       - Classes: 0=clean, 1=crack, 2=hotspot, 3=dent
       - Automatically enabled when `ultralytics` and the weights file exist;
         otherwise runs cleanly in OpenCV-only mode with a clear [STATE] log.

Every Finding is enriched with synchronized Thermal (°C) and Depth (m) readings
inside its bounding box, back-projected to world (x, y) meters using the robot
pose + camera horizontal FOV, and formatted as a ROS 2–aligned JSON-lines dict
for /inspector/detections.

Gazebo Fortress / ROS 2 swap path:
  Keep DefectDetector unchanged; pass cv_bridge-converted RGB/Thermal/Depth
  frames from /inspector/*/image_raw directly into DefectDetector.detect().
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sim_world import CLASS_NAMES, Pose2D, SensorBundle, SimWorld


@dataclass
class DetectorConfig:
    weights_path: str = "data/space_inspector_best.pt"
    enable_yolo: bool = True
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45

    # OpenCV physics thresholds (tune freely while learning)
    hotspot_temp_c: float = 55.0        # °C threshold for thermal hotspot
    dent_recess_mm: float = 18.0        # mm deeper than local hull median
    dent_blur_ksize: int = 21           # odd kernel for local surface baseline
    crack_dark_threshold: int = 58      # grayscale ceiling inside hull mask
    crack_min_aspect: float = 2.0       # elongated crack contour filter
    min_contour_area_px: int = 28       # reject single-pixel sensor noise

    # Camera horizontal FOV (must match SimWorld / ROS 2 CameraInfo)
    hfov_deg: float = 60.0

    # Fusion deduplication threshold (bounding-box IoU)
    fusion_iou_thresh: float = 0.30


@dataclass
class Finding:
    """Single defect detection enriched with multi-modal measurements."""

    class_id: int                         # 0=clean, 1=crack, 2=hotspot, 3=dent
    label: str
    confidence: float                     # [0.0, 1.0]
    source: str                           # "opencv" | "yolo" | "fused"
    bbox: Tuple[int, int, int, int]       # (x1, y1, x2, y2) pixels
    temperature_c: float                  # peak °C in bbox
    depth_m: float                        # median optical Z-range in meters
    world_x: float                        # estimated world X (meters)
    world_y: float                        # estimated world Y (meters)


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / float(union) if union > 0 else 0.0


def _ensure_odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


class DefectDetector:
    """Hybrid OpenCV + YOLO11n detector returning ROS 2–ready findings."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.cfg = config or DetectorConfig()
        self.yolo_model = None
        self.yolo_active = False

        if self.cfg.enable_yolo:
            self._try_load_yolo(self.cfg.weights_path)

    def _try_load_yolo(self, weights_path: str) -> None:
        path = Path(weights_path)
        if not path.exists():
            print(
                f"[STATE] YOLO weights not found at '{path}' -> running OpenCV-only mode",
                file=sys.stderr,
            )
            return

        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            print(
                "[STATE] 'ultralytics' not installed -> running OpenCV-only mode "
                "(pip install ultralytics to enable YOLO11n)",
                file=sys.stderr,
            )
            return

        self.yolo_model = YOLO(str(path))
        self.yolo_active = True
        print(f"[STATE] Loaded YOLO11n weights from '{path}'", file=sys.stderr)

    def detect(self, bundle: SensorBundle, robot_pose: Optional[Pose2D] = None) -> List[Finding]:
        """Run OpenCV thresholds + optional YOLO11n and fuse overlapping boxes."""
        cv_findings = self._detect_opencv(bundle, robot_pose)
        yolo_findings = self._detect_yolo(bundle, robot_pose) if self.yolo_active else []

        fused = self._fuse_findings(cv_findings, yolo_findings)
        return fused

    # ------------------------------------------------------------------
    # Measurement enrichment & pinhole back-projection (pixel -> world m)
    # ------------------------------------------------------------------

    def _make_finding(
        self,
        bundle: SensorBundle,
        bbox: Tuple[int, int, int, int],
        class_id: int,
        confidence: float,
        source: str,
        robot_pose: Optional[Pose2D],
    ) -> Finding:
        h, w = bundle.depth.shape
        x1 = max(0, min(w - 1, int(bbox[0])))
        y1 = max(0, min(h - 1, int(bbox[1])))
        x2 = max(x1 + 1, min(w, int(bbox[2])))
        y2 = max(y1 + 1, min(h, int(bbox[3])))

        thermal_roi = bundle.thermal[y1:y2, x1:x2]
        depth_roi = bundle.depth[y1:y2, x1:x2]

        peak_temp_c = float(np.max(thermal_roi)) if thermal_roi.size > 0 else 0.0
        valid_depths = depth_roi[depth_roi > 0.0]
        depth_m = float(np.median(valid_depths) / 1000.0) if valid_depths.size > 0 else 0.0

        world_x, world_y = 0.0, 0.0
        if robot_pose is not None and depth_m > 0.0:
            cx_px = 0.5 * (x1 + x2)
            hfov_rad = math.radians(self.cfg.hfov_deg)
            alpha = ((cx_px + 0.5) / float(w) - 0.5) * hfov_rad
            # Optical Z-depth -> ray slant distance
            slant_m = depth_m / max(math.cos(alpha), 1e-4)
            world_angle = robot_pose.theta + alpha
            world_x = robot_pose.x + slant_m * math.cos(world_angle)
            world_y = robot_pose.y + slant_m * math.sin(world_angle)

        label = CLASS_NAMES.get(class_id, f"class_{class_id}")
        return Finding(
            class_id=class_id,
            label=label,
            confidence=round(float(max(0.0, min(1.0, confidence))), 4),
            source=source,
            bbox=(x1, y1, x2, y2),
            temperature_c=round(peak_temp_c, 2),
            depth_m=round(depth_m, 4),
            world_x=round(world_x, 4),
            world_y=round(world_y, 4),
        )

    # ------------------------------------------------------------------
    # Pipeline 1: Classical OpenCV physics-based detectors
    # ------------------------------------------------------------------

    def _detect_opencv(
        self, bundle: SensorBundle, robot_pose: Optional[Pose2D]
    ) -> List[Finding]:
        findings: List[Finding] = []
        kernel3 = np.ones((3, 3), dtype=np.uint8)

        # Valid hull mask eroded inward so silhouette edges don't trigger false cracks/dents
        raw_hull = (bundle.depth > 0.0).astype(np.uint8) * 255
        if int(raw_hull.sum()) == 0:
            return findings
        hull_inner = cv2.erode(raw_hull, np.ones((7, 7), dtype=np.uint8), iterations=1)

        # 1) HOTSPOT (class 2) — thermal threshold in °C
        hotspot_mask = ((bundle.thermal >= self.cfg.hotspot_temp_c) & (raw_hull > 0)).astype(np.uint8) * 255
        hotspot_mask = cv2.morphologyEx(hotspot_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            roi_max = float(np.max(bundle.thermal[y : y + bh, x : x + bw]))
            conf = min(0.99, 0.55 + (roi_max - self.cfg.hotspot_temp_c) / 60.0)
            findings.append(
                self._make_finding(bundle, (x, y, x + bw, y + bh), 2, conf, "opencv", robot_pose)
            )

        # 2) DENT (class 3) — local depth recess relative to surrounding hull surface (mm)
        ksize = _ensure_odd(self.cfg.dent_blur_ksize)
        valid_f = (raw_hull > 0).astype(np.float32)
        depth_clean = np.where(raw_hull > 0, bundle.depth, 0.0).astype(np.float32)

        # Masked box-average avoids deep-space zeros pulling the local baseline down
        denom = cv2.GaussianBlur(valid_f, (ksize, ksize), 0.0)
        numer = cv2.GaussianBlur(depth_clean, (ksize, ksize), 0.0)
        local_baseline = np.where(denom > 1e-4, numer / np.maximum(denom, 1e-4), 0.0)

        recess_mm = depth_clean - local_baseline
        dent_mask = ((recess_mm >= self.cfg.dent_recess_mm) & (hull_inner > 0)).astype(np.uint8) * 255
        dent_mask = cv2.morphologyEx(dent_mask, cv2.MORPH_OPEN, kernel3)
        dent_mask = cv2.morphologyEx(dent_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(dent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            peak_recess = float(np.max(recess_mm[y : y + bh, x : x + bw]))
            # Skip thin crack-like recesses; dents are roughly compact craters
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 2.2:
                continue
            conf = min(0.95, 0.50 + (peak_recess - self.cfg.dent_recess_mm) / 55.0)
            findings.append(
                self._make_finding(bundle, (x, y, x + bw, y + bh), 3, conf, "opencv", robot_pose)
            )

        # 3) CRACK (class 1) — dark elongated fissure inside the eroded hull mask
        gray = cv2.cvtColor(bundle.rgb, cv2.COLOR_RGB2GRAY)
        crack_mask = ((gray <= self.cfg.crack_dark_threshold) & (hull_inner > 0)).astype(np.uint8) * 255
        crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect < self.cfg.crack_min_aspect:
                continue
            conf = min(0.92, 0.50 + min(0.40, area / 600.0))
            findings.append(
                self._make_finding(bundle, (x, y, x + bw, y + bh), 1, conf, "opencv", robot_pose)
            )

        return findings

    # ------------------------------------------------------------------
    # Pipeline 2: YOLO11n inference on RGB frame (space_inspector_best.pt)
    # ------------------------------------------------------------------

    def _detect_yolo(
        self, bundle: SensorBundle, robot_pose: Optional[Pose2D]
    ) -> List[Finding]:
        assert self.yolo_model is not None
        # Ultralytics accepts BGR numpy arrays natively
        bgr = cv2.cvtColor(bundle.rgb, cv2.COLOR_RGB2BGR)
        results = self.yolo_model.predict(
            source=bgr,
            conf=self.cfg.yolo_conf,
            iou=self.cfg.yolo_iou,
            verbose=False,
        )

        findings: List[Finding] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Skip "clean" (class 0) as an anomaly alert; keep defect classes 1..3
                if cls_id == 0:
                    continue
                findings.append(
                    self._make_finding(
                        bundle,
                        (int(x1), int(y1), int(x2), int(y2)),
                        cls_id,
                        conf,
                        "yolo",
                        robot_pose,
                    )
                )
        return findings

    # ------------------------------------------------------------------
    # Fusion: merge overlapping OpenCV + YOLO detections of same class
    # ------------------------------------------------------------------

    def _fuse_findings(
        self, cv_findings: List[Finding], yolo_findings: List[Finding]
    ) -> List[Finding]:
        if not yolo_findings:
            return cv_findings

        used_cv = set()
        merged: List[Finding] = []

        for yf in yolo_findings:
            best_idx = -1
            best_iou = 0.0
            for i, cf in enumerate(cv_findings):
                if i in used_cv or cf.class_id != yf.class_id:
                    continue
                iou = bbox_iou(yf.bbox, cf.bbox)
                if iou >= self.cfg.fusion_iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_idx >= 0:
                cf = cv_findings[best_idx]
                used_cv.add(best_idx)
                merged.append(
                    Finding(
                        class_id=yf.class_id,
                        label=yf.label,
                        confidence=round(min(0.99, max(yf.confidence, cf.confidence) + 0.05), 4),
                        source="fused",
                        bbox=yf.bbox,
                        temperature_c=max(yf.temperature_c, cf.temperature_c),
                        depth_m=yf.depth_m if yf.depth_m > 0.0 else cf.depth_m,
                        world_x=yf.world_x,
                        world_y=yf.world_y,
                    )
                )
            else:
                merged.append(yf)

        for i, cf in enumerate(cv_findings):
            if i not in used_cv:
                merged.append(cf)

        return merged

    @staticmethod
    def to_detection_message(finding: Finding, timestamp: float) -> Dict:
        """Format a Finding as a ROS 2–aligned /inspector/detections JSON-lines dict."""
        return {
            "topic": "/inspector/detections",
            "timestamp": round(timestamp, 4),
            "frame_id": "camera_optical_frame",
            "class_id": finding.class_id,
            "label": finding.label,
            "confidence": finding.confidence,
            "x": finding.world_x,
            "y": finding.world_y,
            "temperature_c": finding.temperature_c,
            "depth_m": finding.depth_m,
            "source": finding.source,
            "bbox": list(finding.bbox),
        }


if __name__ == "__main__":
    world = SimWorld()
    detector = DefectDetector()

    print("[STATE] Running detector smoke test across waypoints W1-W6...")
    for idx, wp in enumerate(world.waypoints, start=1):
        world.pose = wp
        world.timestamp = float(idx)
        bundle = world.render_cameras()
        findings = detector.detect(bundle, robot_pose=world.pose)
        gt = [g["label"] for g in world.visible_ground_truth()]
        print(f"[STATE] W{idx}: ground_truth={gt} detected={len(findings)}")
        for f in findings:
            msg = detector.to_detection_message(f, bundle.timestamp)
            print("[PUB]", json.dumps(msg))
