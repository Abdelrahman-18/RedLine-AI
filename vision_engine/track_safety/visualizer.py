"""OpenCV visualization for RailRakshak hazard polygon, 17-pt skeletons, and Path A HUD."""

from __future__ import annotations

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


def _draw_label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    bg_color: tuple[int, int, int],
    font_scale: float = 0.46,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    x, y = org
    y = max(th + baseline + 4, y)
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 6, y), bg_color, -1)
    cv2.putText(img, text, (x + 3, y - baseline - 2), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


class TrackSafetyVisualizer:
    """Renders translucent track hazard polygon, fall skeletons, Tier-1/2 banners, and stage ms."""

    def __init__(self, config: TrackVisualizerConfig, min_joint_conf: float = 0.15) -> None:
        self.config = config
        self.min_joint_conf = min_joint_conf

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
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # 1. Translucent red RailRakshak track hazard polygon
        if self.config.show_track_polygon and track_polygon is not None and not track_polygon.is_empty:
            poly_overlay = canvas.copy()
            geoms = (
                list(track_polygon.geoms)
                if isinstance(track_polygon, MultiPolygon)
                else [track_polygon]
            )
            for g in geoms:
                if not isinstance(g, Polygon):
                    continue
                pts = np.round(np.asarray(g.exterior.coords)).astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(poly_overlay, [pts], (0, 0, 210))
                cv2.polylines(canvas, [pts], True, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(poly_overlay, 0.28, canvas, 0.72, 0, canvas)

        tier1_active = False
        tier2_count = 0

        # 2. Tracked passengers, 17-point COCO skeletons, and foot markers
        for snap in snapshots:
            if snap.tier == AlertTier.TIER_1_CRITICAL:
                color = (0, 0, 255)
                tier1_active = True
            elif snap.tier == AlertTier.TIER_2_WARNING:
                color = (0, 175, 255)
                tier2_count += 1
            else:
                color = (60, 220, 80)

            x1, y1, x2, y2 = map(int, snap.bbox)
            thickness = 3 if snap.tier != AlertTier.SAFE else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            if self.config.show_skeletons:
                kpts = snap.keypoints
                for u, v in COCO_SKELETON_EDGES:
                    xu, yu, cu = kpts[u]
                    xv, yv, cv_ = kpts[v]
                    if cu >= self.min_joint_conf and cv_ >= self.min_joint_conf:
                        cv2.line(
                            canvas,
                            (int(xu), int(yu)),
                            (int(xv), int(yv)),
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                for jx, jy, jc in kpts:
                    if jc >= self.min_joint_conf:
                        cv2.circle(canvas, (int(jx), int(jy)), 3, color, -1, cv2.LINE_AA)

            for fx, fy in snap.foot_points:
                foot_color = (0, 0, 255) if snap.in_track_zone else (255, 220, 0)
                cv2.circle(canvas, (int(fx), int(fy)), 5, foot_color, -1, cv2.LINE_AA)

            zone_tag = "IN-TRACK" if snap.in_track_zone else "SAFE"
            badge = f"P-{snap.person_id} | FallP={snap.fall_probability:.2f} | {zone_tag}"
            if snap.tier == AlertTier.TIER_1_CRITICAL:
                badge = f"TIER-1 INTERLOCK! P-{snap.person_id} (FallP={snap.fall_probability:.2f})"
            elif snap.tier == AlertTier.TIER_2_WARNING:
                badge = f"TIER-2 TRIAGE P-{snap.person_id} (FallP={snap.fall_probability:.2f})"
            _draw_label(canvas, badge, (x1, y1), color)

        # 3. Tier-1 Critical Interlock Alert Banner
        if tier1_active:
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
            cv2.rectangle(canvas, (w // 2 - 235, h - 54), (w // 2 + 235, h - 12), (0, 0, 220), -1)
            cv2.putText(
                canvas,
                "TIER-1 TRACK INTERLOCK ENGAGED",
                (w // 2 - 215, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # 4. Path A Per-Stage Latency HUD
        if self.config.show_hud:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (8, 8), (470, 96), (18, 18, 24), -1)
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
                "INTERLOCK: ENGAGED" if tier1_active else f"Persons: {len(snapshots)} | T2 Warnings: {tier2_count}"
            )
            cv2.putText(
                canvas,
                status_txt,
                (16, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 0, 255) if tier1_active else (0, 190, 255) if tier2_count > 0 else (200, 210, 220),
                1,
                cv2.LINE_AA,
            )

        return canvas
