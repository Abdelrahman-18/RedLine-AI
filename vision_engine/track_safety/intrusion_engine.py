"""Path A Deterministic Track Intrusion & Confidence-Tiered Escalation Engine."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from vision_engine.track_safety.fall_stgcn import FallSTGCNPredictor
from vision_engine.track_safety.schemas import (
    LEFT_ANKLE_IDX,
    RIGHT_ANKLE_IDX,
    AlertTier,
    EscalationConfig,
    FallClassifierConfig,
    PersonSafetySnapshot,
    PoseDetection,
    TrackIntrusionEvent,
)
from vision_engine.track_safety.track_polygon import TrackPolygonManager


@dataclass
class _PersonBufferState:
    person_id: int
    kp_buffer: deque[np.ndarray]
    last_seen_ts: float
    was_in_track: bool = False
    track_dwell_sec: float = 0.0
    last_alert_ts_by_tier: dict[AlertTier, float] = field(default_factory=dict)


class TrackIntrusionEngine:
    """Maintains per-person skeleton windows and evaluates ST-GCN + Shapely Tier-1/2 escalation."""

    def __init__(
        self,
        fall_config: FallClassifierConfig,
        escalation_config: EscalationConfig,
        predictor: FallSTGCNPredictor,
        camera_id: str = "platform_track_01",
    ) -> None:
        self.fall_config = fall_config
        self.escalation_config = escalation_config
        self.predictor = predictor
        self.camera_id = camera_id
        self._states: dict[int, _PersonBufferState] = {}
        self._last_ts: Optional[float] = None

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Clear all per-person temporal buffers and dwell timers."""
        self._states.clear()
        self._last_ts = None
        if camera_id is not None:
            self.camera_id = camera_id

    def _extract_foot_points(self, det: PoseDetection) -> list[tuple[float, float]]:
        """Return confident ankle keypoints (15, 16), or bbox bottom-center fallback."""
        thresh = self.escalation_config.ankle_conf_threshold
        pts: list[tuple[float, float]] = []
        for idx in (LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX):
            x, y, c = det.keypoints[idx]
            if c >= thresh:
                pts.append((float(x), float(y)))
        if not pts:
            x1, _, x2, y2 = det.bbox
            pts.append(((x1 + x2) * 0.5, float(y2)))
        return pts

    def update(
        self,
        detections: list[PoseDetection],
        polygon_mgr: TrackPolygonManager,
        timestamp: float,
        base_latency_ms: float = 0.0,
    ) -> tuple[list[PersonSafetySnapshot], list[TrackIntrusionEvent], float, float]:
        """Evaluate all tracked persons and return (snapshots, events, stgcn_ms, shapely_ms)."""
        dt = 0.0 if self._last_ts is None else max(0.0, timestamp - self._last_ts)
        self._last_ts = timestamp

        active_ids = {det.track_id for det in detections}
        expired = [
            pid
            for pid, st in self._states.items()
            if pid not in active_ids and (timestamp - st.last_seen_ts) > self.escalation_config.max_track_lost_sec
        ]
        for pid in expired:
            del self._states[pid]

        # 1. Update rolling skeleton buffers and batch ST-GCN inference
        batch_pids: list[int] = []
        batch_windows: list[np.ndarray] = []
        for det in detections:
            pid = det.track_id
            if pid not in self._states:
                self._states[pid] = _PersonBufferState(
                    person_id=pid,
                    kp_buffer=deque(maxlen=self.fall_config.window_size),
                    last_seen_ts=timestamp,
                )
            st = self._states[pid]
            st.last_seen_ts = timestamp
            st.kp_buffer.append(np.asarray(det.keypoints, dtype=np.float32))
            if len(st.kp_buffer) >= self.fall_config.min_frames_for_inference:
                batch_pids.append(pid)
                batch_windows.append(np.stack(list(st.kp_buffer), axis=0))

        fall_probs: dict[int, float] = {}
        stgcn_ms = 0.0
        if batch_windows:
            probs, stgcn_ms = self.predictor.predict_batch(batch_windows)
            for pid, p in zip(batch_pids, probs):
                fall_probs[pid] = p

        # 2. Deterministic Shapely spatial check & confidence-tiered escalation
        t_shp0 = time.perf_counter()
        snapshots: list[PersonSafetySnapshot] = []
        pending_events: list[tuple[PersonSafetySnapshot, AlertTier]] = []

        for det in detections:
            pid = det.track_id
            st = self._states[pid]
            fall_prob = fall_probs.get(pid, 0.0)
            foot_pts = self._extract_foot_points(det)
            in_track = any(polygon_mgr.intersects_point(fx, fy) for fx, fy in foot_pts)

            if in_track:
                if st.was_in_track:
                    st.track_dwell_sec += dt
                st.was_in_track = True
            else:
                st.track_dwell_sec = 0.0
                st.was_in_track = False

            if in_track and (
                fall_prob >= self.escalation_config.tier1_fall_prob
                or st.track_dwell_sec >= self.escalation_config.intrusion_dwell_sec
            ):
                tier = AlertTier.TIER_1_CRITICAL
                trigger_interlock = True
            elif fall_prob >= self.escalation_config.tier2_fall_prob:
                tier = AlertTier.TIER_2_WARNING
                trigger_interlock = False
            else:
                tier = AlertTier.SAFE
                trigger_interlock = False

            snap = PersonSafetySnapshot(
                person_id=pid,
                bbox=det.bbox,
                keypoints=det.keypoints,
                fall_probability=round(fall_prob, 4),
                in_track_zone=in_track,
                track_dwell_sec=round(st.track_dwell_sec, 3),
                tier=tier,
                trigger_interlock=trigger_interlock,
                foot_points=foot_pts,
                buffer_len=len(st.kp_buffer),
            )
            snapshots.append(snap)

            if tier != AlertTier.SAFE:
                last_alert = st.last_alert_ts_by_tier.get(tier)
                if last_alert is None or (timestamp - last_alert) >= self.escalation_config.alert_cooldown_sec:
                    st.last_alert_ts_by_tier[tier] = timestamp
                    pending_events.append((snap, tier))

        shapely_ms = (time.perf_counter() - t_shp0) * 1000.0
        total_latency_ms = round(base_latency_ms + stgcn_ms + shapely_ms, 2)

        events: list[TrackIntrusionEvent] = []
        for snap, tier in pending_events:
            events.append(
                TrackIntrusionEvent(
                    camera_id=self.camera_id,
                    event_type=(
                        "CRITICAL_TRACK_INTERLOCK"
                        if tier == AlertTier.TIER_1_CRITICAL
                        else "WARNING_TRIAGE"
                    ),
                    tier=1 if tier == AlertTier.TIER_1_CRITICAL else 2,
                    trigger_interlock=snap.trigger_interlock,
                    person_id=snap.person_id,
                    fall_probability=snap.fall_probability,
                    in_track_zone=snap.in_track_zone,
                    bbox=[round(v, 2) for v in snap.bbox],
                    latency_ms=total_latency_ms,
                    timestamp=timestamp,
                )
            )

        return snapshots, events, stgcn_ms, shapely_ms
