"""OpenCV diagnostic overlay for RedLine polygon, caution margin, skeletons, and foot dots."""

from __future__ import annotations

import math
import os
from typing import Optional

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from vision_engine.track_safety.schemas import (
    COCO_SKELETON_EDGES,
    AlertTier,
    PersonSafetySnapshot,
    TrackVisualizerConfig,
)

# BGR state colors
_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "SAFE": (60, 220, 80),            # Green
    "EDGE_WARNING": (0, 195, 255),    # Amber
    "PLATFORM_FALL": (0, 128, 255),   # Orange
    "TRACK_INTRUSION": (0, 0, 255),   # Red
    "TRACK_FALL": (0, 0, 255),        # Red
}


def _draw_label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.48,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    x, y = org
    x = max(2, min(x, max(2, img.shape[1] - tw - 10)))
    y = max(24, th + baseline + 6, y)
    y = min(y, max(24, img.shape[0] - 2))
    rect_top = max(0, y - th - baseline - 5)
    cv2.rectangle(img, (x, rect_top), (x + tw + 8, y + 1), bg_color, -1)
    cv2.putText(img, text, (x + 4, y - baseline - 2), font, font_scale, text_color, 1, cv2.LINE_AA)


def _draw_dashed_polyline(
    img: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 12,
    gap_px: int = 8,
) -> None:
    if len(pts) < 2:
        return
    step = float(dash_px + gap_px)
    for i in range(len(pts)):
        p0 = pts[i]
        p1 = pts[(i + 1) % len(pts)]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            continue
        pos = 0.0
        while pos < dist:
            end = min(pos + dash_px, dist)
            t0 = pos / dist
            t1 = end / dist
            a = (int(round(p0[0] + dx * t0)), int(round(p0[1] + dy * t0)))
            b = (int(round(p0[0] + dx * t1)), int(round(p0[1] + dy * t1)))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos += step


class TrackSafetyVisualizer:
    """Renders RedLine hazard polygon, dashed amber caution margin, skeletons, and state pills."""

    def __init__(self, config: TrackVisualizerConfig, min_joint_conf: float = 0.15) -> None:
        self.config = config
        self.min_joint_conf = min_joint_conf

    def _debug_enabled(self) -> bool:
        if self.config.debug_overlay:
            return True
        return os.getenv("DEBUG_OVERLAY", "false").strip().lower() in {"1", "true", "yes", "on"}

    def draw(
        self,
        frame: np.ndarray,
        track_polygon: Optional[BaseGeometry],
        snapshots: list[PersonSafetySnapshot],
        camera_id: str,
        grab_ms: float,
        pose_ms: float,
        seg_ms: float,
        stgcn_ms: float,
        shapely_ms: float,
        total_path_a_ms: float,
        caution_polygon: Optional[BaseGeometry] = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        debug_on = self._debug_enabled()

        # 1. Dashed amber caution border (outer EDGE_WARNING margin)
        if (
            self.config.show_track_polygon
            and self.config.show_caution_margin
            and caution_polygon is not None
            and not caution_polygon.is_empty
        ):
            c_geoms = (
                list(caution_polygon.geoms)
                if isinstance(caution_polygon, MultiPolygon)
                else [caution_polygon]
            )
            for g in c_geoms:
                if not isinstance(g, Polygon) or g.is_empty:
                    continue
                pts = np.round(np.asarray(g.exterior.coords)).astype(np.int32)
                _draw_dashed_polyline(canvas, pts, (0, 195, 255), thickness=2, dash_px=12, gap_px=8)

        # 2. Bold semi-transparent red Track_Polygon (RedLine hazard zone)
        if self.config.show_track_polygon and track_polygon is not None and not track_polygon.is_empty:
            poly_overlay = canvas.copy()
            geoms = (
                list(track_polygon.geoms)
                if isinstance(track_polygon, MultiPolygon)
                else [track_polygon]
            )
            for g in geoms:
                if not isinstance(g, Polygon) or g.is_empty:
                    continue
                pts = np.round(np.asarray(g.exterior.coords)).astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(poly_overlay, [pts], (0, 0, 220))
                cv2.polylines(canvas, [pts], True, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.addWeighted(poly_overlay, 0.30, canvas, 0.70, 0, canvas)

        tier1_active = False
        tier1_label = "TIER-1 TRACK INTERLOCK ENGAGED"
        tier2_count = 0
        edge_count = 0

        # 3. Tracked people, color-coded skeletons, ID pills, debug stats, and exact foot dots
        for snap in snapshots:
            state = snap.safety_state
            color = _STATE_COLORS.get(state, (60, 220, 80))
            if snap.tier == AlertTier.TIER_1_CRITICAL:
                tier1_active = True
                if state == "TRACK_FALL":
                    tier1_label = "TIER-1 TRACK FALL - INTERLOCK ENGAGED"
            elif snap.tier == AlertTier.TIER_2_WARNING:
                tier2_count += 1
            elif state == "EDGE_WARNING":
                edge_count += 1

            x1, y1, x2, y2 = map(int, snap.bbox)
            thickness = 3 if state != "SAFE" else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            if self.config.show_skeletons:
                kpts = snap.keypoints
                for u, v in COCO_SKELETON_EDGES:
                    xu, yu, cu = kpts[u]
                    xv, yv, cv_ = kpts[v]
                    if cu >= self.min_joint_conf and cv_ >= self.min_joint_conf:
                        cv2.line(
                            canvas,
                            (int(round(xu)), int(round(yu))),
                            (int(round(xv)), int(round(yv))),
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                for jx, jy, jc in kpts:
                    if jc >= self.min_joint_conf:
                        cv2.circle(canvas, (int(round(jx)), int(round(jy))), 3, color, -1, cv2.LINE_AA)

            # High-contrast dots at the exact ground-contact coordinates tested against RedLine
            for fx, fy in snap.foot_points:
                pt = (int(round(fx)), int(round(fy)))
                cv2.circle(canvas, pt, 7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, pt, 5, color if state != "SAFE" else (255, 220, 0), -1, cv2.LINE_AA)

            display_state = "REDLINE BREACH" if state == "TRACK_INTRUSION" else state
            text_color = (15, 23, 42) if state == "EDGE_WARNING" else (255, 255, 255)
            _draw_label(
                canvas,
                f"ID:{snap.person_id} | {display_state}",
                (x1, max(24, y1 - 2)),
                color,
                text_color=text_color,
                font_scale=0.50,
            )
            if debug_on:
                dbg = (
                    f"ang:{snap.torso_angle_deg:.0f}deg "
                    f"h:{snap.height_ratio * 100.0:.0f}% "
                    f"stgcn:{snap.fall_probability:.2f}"
                )
                _draw_label(
                    canvas,
                    dbg,
                    (x1, y2 + 20),
                    (20, 24, 34),
                    text_color=(226, 232, 240),
                    font_scale=0.40,
                )

        # 4. Tier-1 Critical Interlock Alert Banner
        if tier1_active:
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
            bw = min(w - 40, 520)
            cv2.rectangle(canvas, (w // 2 - bw // 2, h - 54), (w // 2 + bw // 2, h - 12), (0, 0, 220), -1)
            cv2.putText(
                canvas,
                tier1_label,
                (w // 2 - bw // 2 + 18, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # 5. Path A Per-Stage Latency HUD
        if self.config.show_hud:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (8, 8), (490, 96), (18, 18, 24), -1)
            cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0, canvas)
            cv2.putText(
                canvas,
                f"CAM: {camera_id} | Path A: {total_path_a_ms:.1f} ms (<500ms SLA)",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 220, 120) if total_path_a_ms < 500.0 else (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Grab:{grab_ms:.1f} | Pose:{pose_ms:.1f} | Seg:{seg_ms:.1f} | ST-GCN:{stgcn_ms:.1f} | Shapely:{shapely_ms:.2f} ms",
                (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (230, 235, 240),
                1,
                cv2.LINE_AA,
            )
            status_txt = (
                "INTERLOCK: ENGAGED"
                if tier1_active
                else f"IDs: {len(snapshots)} | Edge: {edge_count} | T2 Warnings: {tier2_count}"
            )
            cv2.putText(
                canvas,
                status_txt,
                (16, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 0, 255) if tier1_active else (0, 190, 255) if (tier2_count > 0 or edge_count > 0) else (200, 210, 220),
                1,
                cv2.LINE_AA,
            )

        return canvas
