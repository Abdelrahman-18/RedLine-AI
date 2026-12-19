"""Path A Deterministic Track Intrusion & Hybrid Biomechanical + ST-GCN Escalation Engine."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from vision_engine.track_safety.fall_stgcn import FallSTGCNPredictor
from vision_engine.track_safety.schemas import (
    LEFT_ANKLE_IDX,
    LEFT_HIP_IDX,
    LEFT_KNEE_IDX,
    LEFT_SHOULDER_IDX,
    NOSE_IDX,
    RIGHT_ANKLE_IDX,
    RIGHT_HIP_IDX,
    RIGHT_KNEE_IDX,
    RIGHT_SHOULDER_IDX,
    AlertTier,
    EscalationConfig,
    FallClassifierConfig,
    PersonSafetySnapshot,
    PoseDetection,
    TrackIntrusionEvent,
)
from vision_engine.track_safety.track_polygon import TrackPolygonManager

SafetyState = Literal["SAFE", "EDGE_WARNING", "PLATFORM_FALL", "TRACK_INTRUSION", "TRACK_FALL"]
AlertLabel = Literal["TRACK_INTRUSION", "TRACK_FALL", "PLATFORM_FALL", "WARNING_TRIAGE"]


@dataclass
class _PersonBufferState:
    person_id: int
    kp_buffer: deque[np.ndarray]
    last_seen_ts: float
    was_in_track: bool = False
    track_dwell_sec: float = 0.0
    breach_frames: int = 0
    clear_frames: int = 0
    breach_active: bool = False
    prev_foot_anchor: Optional[tuple[float, float]] = None
    prev_point_in_track: bool = False
    # Keypoint smoothing & occlusion carry-forward (17, 3)
    ema_kpts: Optional[np.ndarray] = None
    last_valid_kpts: np.ndarray = field(default_factory=lambda: np.zeros((17, 3), dtype=np.float32))
    missed_joint_frames: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=np.int32))
    # Biomechanical baselines & temporal fall accumulators
    upright_heights: deque[float] = field(default_factory=lambda: deque(maxlen=90))
    hip_y_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))
    center_history: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=60))
    pose_fallen_frames: int = 0
    pose_fallen_sec: float = 0.0
    pose_stgcn_sec: float = 0.0
    last_alert_ts_by_label: dict[str, float] = field(default_factory=dict)


class TrackIntrusionEngine:
    """Per-ID skeleton smoothing, multi-point RedLine breach, and hybrid fall fusion."""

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

    @staticmethod
    def _is_valid_xyc(x: float, y: float, c: float, min_conf: float) -> bool:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(c)):
            return False
        if c < min_conf:
            return False
        if x <= 1.0 and y <= 1.0:
            return False
        return True

    def _clean_keypoints(self, st: _PersonBufferState, det: PoseDetection) -> np.ndarray:
        """Interpolate/carry forward missing (0, 0) keypoints and apply EMA smoothing."""
        raw = np.asarray(det.keypoints, dtype=np.float32)
        min_conf = self.fall_config.min_joint_conf
        alpha = self.escalation_config.kp_ema_alpha
        carry_max = self.escalation_config.kp_carry_max_frames
        x1, y1, x2, y2 = det.bbox
        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        cleaned = np.zeros((17, 3), dtype=np.float32)
        if st.ema_kpts is None:
            st.ema_kpts = np.zeros((17, 2), dtype=np.float32)

        for j in range(17):
            rx, ry, rc = float(raw[j, 0]), float(raw[j, 1]), float(raw[j, 2])
            if self._is_valid_xyc(rx, ry, rc, min_conf):
                if st.last_valid_kpts[j, 2] >= min_conf:
                    ex = alpha * rx + (1.0 - alpha) * float(st.ema_kpts[j, 0])
                    ey = alpha * ry + (1.0 - alpha) * float(st.ema_kpts[j, 1])
                else:
                    ex, ey = rx, ry
                st.ema_kpts[j, 0] = ex
                st.ema_kpts[j, 1] = ey
                st.last_valid_kpts[j] = (ex, ey, rc)
                st.missed_joint_frames[j] = 0
                cleaned[j] = (ex, ey, rc)
            else:
                st.missed_joint_frames[j] += 1
                prev_c = float(st.last_valid_kpts[j, 2])
                if prev_c >= min_conf and st.missed_joint_frames[j] <= carry_max:
                    decayed_c = max(min_conf, prev_c * (0.85 ** int(st.missed_joint_frames[j])))
                    cleaned[j] = (st.last_valid_kpts[j, 0], st.last_valid_kpts[j, 1], decayed_c)
                elif prev_c >= min_conf:
                    # Keep last valid coordinate with conf=0 so ST-GCN interpolates without (0,0) spikes.
                    cleaned[j] = (st.last_valid_kpts[j, 0], st.last_valid_kpts[j, 1], 0.0)
                else:
                    cleaned[j] = (bcx, bcy, 0.0)
        return cleaned

    def _extract_footprint(
        self,
        det: PoseDetection,
    ) -> tuple[
        list[tuple[float, float]],
        Optional[tuple[tuple[float, float], tuple[float, float]]],
    ]:
        """Extract raw ground-contact points and optional bottom-edge segment for cropped legs.

        When at least one ankle (15, 16) is confident, tests raw ankle coordinates plus optional
        inset bottom-center backup. When both ankles are missing/low-confidence and
        ``enable_cropped_leg_footprint`` is enabled, tests a 3-point bottom edge
        (25%, 50%, 75% width), its horizontal LineString segment, and any visible knees (13, 14).
        """
        thresh = self.escalation_config.ankle_conf_threshold
        pts: list[tuple[float, float]] = []
        for idx in (LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX):
            rx, ry, rc = det.keypoints[idx]
            if self._is_valid_xyc(rx, ry, rc, thresh):
                pts.append((float(rx), float(ry)))

        x1, y1, x2, y2 = det.bbox
        bbox_w = max(0.0, float(x2 - x1))
        bbox_cx = float((x1 + x2) * 0.5)
        bbox_h = max(0.0, float(y2 - y1))
        bottom_edge_seg: Optional[tuple[tuple[float, float], tuple[float, float]]] = None

        if not pts:
            if self.escalation_config.enable_cropped_leg_footprint:
                p_left = (float(x1 + 0.25 * bbox_w), float(y2))
                p_mid = (bbox_cx, float(y2))
                p_right = (float(x1 + 0.75 * bbox_w), float(y2))
                pts = [p_left, p_mid, p_right]
                for idx in (LEFT_KNEE_IDX, RIGHT_KNEE_IDX):
                    kx, ky, kc = det.keypoints[idx]
                    if self._is_valid_xyc(kx, ky, kc, thresh):
                        pts.append((float(kx), float(ky)))
                bottom_edge_seg = (p_left, p_right)
            else:
                pts.append((bbox_cx, float(y2)))
        elif self.escalation_config.include_bbox_bottom_backup:
            inset = bbox_h * self.escalation_config.bottom_backup_inset_ratio
            pts.append((bbox_cx, float(y2 - inset)))
        return pts, bottom_edge_seg

    def _extract_foot_points(
        self,
        det: PoseDetection,
    ) -> list[tuple[float, float]]:
        """Return raw ground-contact test points (backward-compatible helper)."""
        pts, _ = self._extract_footprint(det)
        return pts

    def _compute_biomechanics(
        self,
        st: _PersonBufferState,
        det: PoseDetection,
        clean_kpts: np.ndarray,
        timestamp: float,
    ) -> tuple[float, float, float, float, float, bool]:
        """Compute torso_angle_deg, height_ratio, aspect_ratio, drop_speed, move_ratio, pose_fallen."""
        x1, y1, x2, y2 = det.bbox
        bbox_w = max(1.0, float(x2 - x1))
        bbox_h = max(1.0, float(y2 - y1))
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        aspect_ratio = bbox_w / bbox_h

        min_conf = self.fall_config.min_joint_conf
        hip_pts = [
            (float(clean_kpts[i, 0]), float(clean_kpts[i, 1]))
            for i in (LEFT_HIP_IDX, RIGHT_HIP_IDX)
            if float(clean_kpts[i, 2]) >= min_conf
        ]
        sh_pts = [
            (float(clean_kpts[i, 0]), float(clean_kpts[i, 1]))
            for i in (LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX)
            if float(clean_kpts[i, 2]) >= min_conf
        ]

        if hip_pts:
            hip_x = sum(p[0] for p in hip_pts) / len(hip_pts)
            hip_y = sum(p[1] for p in hip_pts) / len(hip_pts)
        else:
            hip_x, hip_y = cx, cy

        torso_angle_deg = 0.0
        if sh_pts and hip_pts:
            sh_x = sum(p[0] for p in sh_pts) / len(sh_pts)
            sh_y = sum(p[1] for p in sh_pts) / len(sh_pts)
            torso_angle_deg = math.degrees(math.atan2(abs(sh_x - hip_x), abs(hip_y - sh_y)))
        elif hip_pts and float(clean_kpts[NOSE_IDX, 2]) >= min_conf:
            nx, ny = float(clean_kpts[NOSE_IDX, 0]), float(clean_kpts[NOSE_IDX, 1])
            torso_angle_deg = math.degrees(math.atan2(abs(nx - hip_x), abs(hip_y - ny)))
        elif aspect_ratio >= 1.2:
            torso_angle_deg = 70.0

        # Update upright standing height baseline h_ref (90th percentile of upright frames).
        if torso_angle_deg < 35.0 and aspect_ratio < 0.85 and bbox_h > 20.0:
            st.upright_heights.append(bbox_h)
        h_ref = float(np.percentile(st.upright_heights, 90)) if st.upright_heights else bbox_h
        h_ref = max(h_ref, 1.0)
        height_ratio = bbox_h / h_ref

        # Normalized downward hip drop speed over ~0.5s window.
        st.hip_y_history.append((timestamp, hip_y))
        drop_speed = 0.0
        for old_ts, old_y in reversed(st.hip_y_history):
            age = timestamp - old_ts
            if age >= 0.25:
                if age <= 0.85:
                    drop_speed = max(0.0, (hip_y - old_y) / h_ref)
                break

        # Normalized centroid movement ratio over ~0.5s (checks post-fall stillness).
        st.center_history.append((timestamp, cx, cy))
        move_ratio = 0.0
        for old_ts, old_cx, old_cy in reversed(st.center_history):
            age = timestamp - old_ts
            if age >= 0.25:
                move_ratio = math.hypot(cx - old_cx, cy - old_cy) / h_ref
                break

        ec = self.escalation_config
        pose_fallen = (
            torso_angle_deg >= ec.fall_torso_angle_deg
            and (height_ratio <= ec.fall_height_ratio_max or aspect_ratio >= ec.fall_aspect_ratio_min)
        ) or (
            drop_speed >= ec.fall_drop_speed_min
            and torso_angle_deg >= ec.fall_drop_angle_deg
        )
        return torso_angle_deg, height_ratio, aspect_ratio, drop_speed, move_ratio, pose_fallen

    def update(
        self,
        detections: list[PoseDetection],
        polygon_mgr: TrackPolygonManager,
        timestamp: float,
        base_latency_ms: float = 0.0,
        frame_shape: tuple[int, int] | None = None,
    ) -> tuple[list[PersonSafetySnapshot], list[TrackIntrusionEvent], float, float]:
        """Evaluate all tracked persons and return (snapshots, events, stgcn_ms, shapely_ms)."""
        if frame_shape is not None:
            polygon_mgr.ensure_resolution(frame_shape[0], frame_shape[1])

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

        # 1. Clean/smooth keypoints per ID and batch ST-GCN inference
        batch_pids: list[int] = []
        batch_windows: list[np.ndarray] = []
        cleaned_by_pid: dict[int, np.ndarray] = {}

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
            cleaned = self._clean_keypoints(st, det)
            cleaned_by_pid[pid] = cleaned
            st.kp_buffer.append(cleaned)
            if len(st.kp_buffer) >= self.fall_config.min_frames_for_inference:
                batch_pids.append(pid)
                batch_windows.append(np.stack(list(st.kp_buffer), axis=0))

        fall_probs: dict[int, float] = {}
        stgcn_ms = 0.0
        if batch_windows:
            probs, stgcn_ms = self.predictor.predict_batch(batch_windows)
            for pid, p in zip(batch_pids, probs):
                fall_probs[pid] = p

        # 2. Deterministic Shapely breach/trajectory + Hybrid Biomechanical/ST-GCN escalation
        t_shp0 = time.perf_counter()
        snapshots: list[PersonSafetySnapshot] = []
        pending_events: list[tuple[PersonSafetySnapshot, AlertTier, AlertLabel]] = []
        ec = self.escalation_config

        for det in detections:
            pid = det.track_id
            st = self._states[pid]
            clean_kpts = cleaned_by_pid[pid]
            fall_prob = fall_probs.get(pid, 0.0)
            foot_pts, bottom_edge_seg = self._extract_footprint(det)
            if bottom_edge_seg is not None:
                # Keep trajectory anchor on the bottom edge so visible knees don't pull it upward.
                foot_anchor = (
                    0.5 * (bottom_edge_seg[0][0] + bottom_edge_seg[1][0]),
                    0.5 * (bottom_edge_seg[0][1] + bottom_edge_seg[1][1]),
                )
            else:
                foot_anchor = (
                    sum(p[0] for p in foot_pts) / len(foot_pts),
                    sum(p[1] for p in foot_pts) / len(foot_pts),
                )

            edge_hit = (bottom_edge_seg is not None) and polygon_mgr.intersects_segment(
                bottom_edge_seg[0],
                bottom_edge_seg[1],
                frame_shape=frame_shape,
            )
            point_hit = (
                any(
                    polygon_mgr.intersects_point(fx, fy, frame_shape=frame_shape)
                    for fx, fy in foot_pts
                )
                or edge_hit
            )
            # Only treat trajectory intersection as a fast-crossing breach when jumping
            # from outside to outside (not on an exit frame from inside -> outside).
            traj_hit = (
                st.prev_foot_anchor is not None
                and not st.prev_point_in_track
                and not point_hit
                and polygon_mgr.intersects_segment(
                    st.prev_foot_anchor,
                    foot_anchor,
                    frame_shape=frame_shape,
                )
            )
            max_depth_px = max(
                (
                    polygon_mgr.point_depth_inside(fx, fy, frame_shape=frame_shape)
                    for fx, fy in foot_pts
                ),
                default=0.0,
            )
            st.prev_foot_anchor = foot_anchor
            st.prev_point_in_track = point_hit
            frame_breach = point_hit or traj_hit

            if ec.breach_confirm_frames > 0:
                if frame_breach:
                    st.breach_frames += 1
                    st.clear_frames = 0
                    if st.was_in_track:
                        st.track_dwell_sec += dt
                    st.was_in_track = True
                    if (
                        st.breach_frames >= ec.breach_confirm_frames
                        or max_depth_px > ec.breach_deep_px
                        or traj_hit
                    ):
                        st.breach_active = True
                else:
                    st.breach_frames = 0
                    st.clear_frames += 1
                    if st.clear_frames >= ec.breach_clear_frames:
                        st.breach_active = False
                        st.track_dwell_sec = 0.0
                        st.was_in_track = False
                    elif st.breach_active:
                        st.track_dwell_sec += dt
                in_track = st.breach_active
            else:
                if frame_breach:
                    if st.was_in_track:
                        st.track_dwell_sec += dt
                    st.was_in_track = True
                else:
                    st.track_dwell_sec = 0.0
                    st.was_in_track = False
                in_track = frame_breach

            torso_angle, height_ratio, aspect_ratio, drop_speed, move_ratio, pose_fallen = (
                self._compute_biomechanics(st, det, clean_kpts, timestamp)
            )
            if pose_fallen:
                st.pose_fallen_frames += 1
                st.pose_fallen_sec += dt
                if fall_prob >= ec.platform_fall_stgcn_prob:
                    st.pose_stgcn_sec += dt
                else:
                    st.pose_stgcn_sec = 0.0
            else:
                st.pose_fallen_frames = 0
                st.pose_fallen_sec = 0.0
                st.pose_stgcn_sec = 0.0

            in_caution = (not in_track) and any(
                polygon_mgr.intersects_caution_point(fx, fy, frame_shape=frame_shape)
                for fx, fy in foot_pts
            )

            safety_state: SafetyState = "SAFE"
            alert_label: AlertLabel = "WARNING_TRIAGE"
            tier = AlertTier.SAFE
            trigger_interlock = False

            if ec.enable_hybrid_fall:
                in_zone_now = in_track or frame_breach
                track_fall_hit = in_zone_now and (
                    st.pose_fallen_frames >= ec.track_fall_confirm_frames
                    or (
                        fall_prob >= ec.track_fall_stgcn_prob
                        and torso_angle >= ec.track_fall_stgcn_angle_deg
                    )
                )
                platform_fall_hit = (not in_track) and pose_fallen and (
                    (
                        fall_prob >= ec.platform_fall_stgcn_prob
                        and st.pose_stgcn_sec >= ec.platform_fall_stgcn_sec
                    )
                    or (
                        st.pose_fallen_sec >= ec.platform_fall_pose_only_sec
                        and move_ratio <= ec.platform_fall_max_move_ratio
                    )
                )

                if track_fall_hit:
                    safety_state = "TRACK_FALL"
                    alert_label = "TRACK_FALL"
                    tier = AlertTier.TIER_1_CRITICAL
                    trigger_interlock = True
                    in_track = True
                elif in_track:
                    safety_state = "TRACK_INTRUSION"
                    alert_label = "TRACK_INTRUSION"
                    tier = AlertTier.TIER_1_CRITICAL
                    trigger_interlock = True
                elif platform_fall_hit:
                    safety_state = "PLATFORM_FALL"
                    alert_label = "PLATFORM_FALL"
                    tier = AlertTier.TIER_2_WARNING
                    trigger_interlock = False
                elif in_caution:
                    safety_state = "EDGE_WARNING"
            else:
                if in_track and (
                    fall_prob >= ec.tier1_fall_prob
                    or st.track_dwell_sec >= ec.intrusion_dwell_sec
                ):
                    tier = AlertTier.TIER_1_CRITICAL
                    trigger_interlock = True
                    safety_state = "TRACK_FALL" if fall_prob >= ec.tier1_fall_prob else "TRACK_INTRUSION"
                    alert_label = safety_state
                elif fall_prob >= ec.tier2_fall_prob:
                    tier = AlertTier.TIER_2_WARNING
                    trigger_interlock = False
                    safety_state = "PLATFORM_FALL"
                    alert_label = "WARNING_TRIAGE"
                elif in_caution:
                    safety_state = "EDGE_WARNING"

            snap_kpts = [
                (float(clean_kpts[j, 0]), float(clean_kpts[j, 1]), float(np.clip(clean_kpts[j, 2], 0.0, 1.0)))
                for j in range(17)
            ]
            snap = PersonSafetySnapshot(
                person_id=pid,
                bbox=det.bbox,
                keypoints=snap_kpts,
                fall_probability=round(fall_prob, 4),
                in_track_zone=in_track,
                in_caution_zone=in_caution,
                track_dwell_sec=round(st.track_dwell_sec, 3),
                tier=tier,
                safety_state=safety_state,
                trigger_interlock=trigger_interlock,
                foot_points=foot_pts,
                buffer_len=len(st.kp_buffer),
                torso_angle_deg=round(torso_angle, 1),
                height_ratio=round(height_ratio, 3),
                aspect_ratio=round(aspect_ratio, 3),
                drop_speed=round(drop_speed, 3),
                pose_fallen=pose_fallen,
            )
            snapshots.append(snap)

            if tier != AlertTier.SAFE:
                cooldown_key = f"{tier.value}:{alert_label}"
                last_alert = st.last_alert_ts_by_label.get(cooldown_key)
                if last_alert is None or (timestamp - last_alert) >= ec.alert_cooldown_sec:
                    st.last_alert_ts_by_label[cooldown_key] = timestamp
                    pending_events.append((snap, tier, alert_label))

        shapely_ms = (time.perf_counter() - t_shp0) * 1000.0
        total_latency_ms = round(base_latency_ms + stgcn_ms + shapely_ms, 2)

        events: list[TrackIntrusionEvent] = []
        for snap, tier, alert_label in pending_events:
            events.append(
                TrackIntrusionEvent(
                    camera_id=self.camera_id,
                    event_type=(
                        "CRITICAL_TRACK_INTERLOCK"
                        if tier == AlertTier.TIER_1_CRITICAL
                        else "WARNING_TRIAGE"
                    ),
                    alert_label=alert_label,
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
