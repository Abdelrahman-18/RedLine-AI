"""OpenCV visualization overlays for luggage states, 5m owner tethers, and latency HUD."""

from __future__ import annotations

import math

import cv2
import numpy as np

from vision_engine.luggage.schemas import (
    PERSON_CLASS_ID,
    BagState,
    BagTrackSnapshot,
    Detection,
    VisualizerConfig,
)

# BGR state palette (green / cyan-green / amber / red)
_STATE_COLORS: dict[BagState, tuple[int, int, int]] = {
    BagState.MOVING: (60, 200, 60),
    BagState.STATIC_ATTENDED: (120, 220, 0),
    BagState.UNATTENDED_COUNTDOWN: (0, 180, 255),
    BagState.TIER_2_ABANDONED_ALERT: (0, 0, 255),
}


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 10,
) -> None:
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    steps = max(1, int(dist / dash_px))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        p0 = (int(pt1[0] + dx * t0), int(pt1[1] + dy * t0))
        p1 = (int(pt1[0] + dx * t1), int(pt1[1] + dy * t1))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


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
    y = max(th + baseline + 4, y)
    cv2.rectangle(
        img,
        (x, y - th - baseline - 4),
        (x + tw + 6, y),
        bg_color,
        -1,
    )
    cv2.putText(
        img,
        text,
        (x + 3, y - baseline - 2),
        font,
        font_scale,
        text_color,
        1,
        cv2.LINE_AA,
    )


class LuggageVisualizer:
    """Draws bounding boxes, state badges, owner-bag meter tether lines, and FPS HUD."""

    def __init__(self, config: VisualizerConfig, abandon_threshold_sec: float = 30.0) -> None:
        self.config = config
        self.abandon_threshold_sec = abandon_threshold_sec

    def draw(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        snapshots: list[BagTrackSnapshot],
        camera_id: str,
        inference_ms: float,
        avg_fps: float,
        owner_proximity_radius_m: float = 5.0,
    ) -> np.ndarray:
        """Render overlays onto a copy of the input BGR frame."""
        canvas = frame.copy()

        if self.config.show_person_boxes:
            for det in detections:
                if det.class_id != PERSON_CLASS_ID:
                    continue
                x1, y1, x2, y2 = map(int, det.bbox)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)
                _draw_label(canvas, f"P-{det.track_id}", (x1, y1), (80, 80, 80), font_scale=0.42)

        active_alerts = 0
        for snap in snapshots:
            color = _STATE_COLORS[snap.state]
            x1, y1, x2, y2 = map(int, snap.bbox)
            thickness = 3 if snap.state == BagState.TIER_2_ABANDONED_ALERT else 2
            if snap.state == BagState.TIER_2_ABANDONED_ALERT:
                active_alerts += 1

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            owner_tag = f"O:{snap.owner_id}" if snap.owner_id is not None else "O:UNK"
            if snap.state == BagState.MOVING:
                badge = f"B-{snap.bag_id} [{snap.class_name}] MOVING ({owner_tag})"
            elif snap.state == BagState.STATIC_ATTENDED:
                badge = f"B-{snap.bag_id} ATTENDED [PAUSED] ({owner_tag})"
            elif snap.state == BagState.UNATTENDED_COUNTDOWN:
                badge = (
                    f"B-{snap.bag_id} UNATTENDED "
                    f"{snap.dwell_sec:.1f}s/{self.abandon_threshold_sec:.0f}s ({owner_tag})"
                )
            else:
                badge = f"B-{snap.bag_id} TIER-2 ABANDONED ({snap.dwell_sec:.1f}s)"

            if snap.occluded:
                badge += " [OCCLUDED]"

            _draw_label(canvas, badge, (x1, y1), color, text_color=(255, 255, 255))

            if self.config.show_tether_line and snap.owner_bbox is not None:
                bx = int((snap.bbox[0] + snap.bbox[2]) * 0.5)
                by = int(snap.bbox[3])
                ox = int((snap.owner_bbox[0] + snap.owner_bbox[2]) * 0.5)
                oy = int(snap.owner_bbox[3])
                within_radius = (
                    snap.owner_distance_m is not None
                    and snap.owner_distance_m <= owner_proximity_radius_m
                )
                line_color = (120, 220, 0) if within_radius else (0, 140, 255)
                _draw_dashed_line(canvas, (bx, by), (ox, oy), line_color, thickness=2)
                if snap.owner_distance_m is not None:
                    mx, my = (bx + ox) // 2, (by + oy) // 2
                    _draw_label(canvas, f"{snap.owner_distance_m:.1f}m", (mx, my), line_color)

        if self.config.show_hud:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (8, 8), (345, 92), (18, 18, 22), -1)
            cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
            cv2.putText(
                canvas,
                f"CAM: {camera_id} | FPS: {avg_fps:.1f} | Infer: {inference_ms:.1f} ms",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            alert_color = (0, 0, 255) if active_alerts > 0 else (120, 220, 0)
            cv2.putText(
                canvas,
                f"Tracked Bags: {len(snapshots)} | Tier-2 Alerts: {active_alerts}",
                (16, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                alert_color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"5.0m Owner-Proximity Rule Active (Thresh: {self.abandon_threshold_sec:.0f}s)",
                (16, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 190, 200),
                1,
                cv2.LINE_AA,
            )

        return canvas
