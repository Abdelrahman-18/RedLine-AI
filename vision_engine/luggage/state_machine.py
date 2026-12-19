"""Stage 4: Deterministic Spatio-Temporal Abandoned Luggage State Machine (v2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from vision_engine.luggage.distance_estimator import DistanceEstimator
from vision_engine.luggage.schemas import (
    BAG_CLASS_IDS,
    PERSON_CLASS_ID,
    AbandonedLuggageEvent,
    BagState,
    BagTrackSnapshot,
    Detection,
    StateMachineConfig,
)


def _bbox_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = _bbox_intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _bbox_containment(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    """Fraction of inner bbox area contained inside outer bbox."""
    area_inner = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if area_inner <= 0.0:
        return 0.0
    return _bbox_intersection_area(inner, outer) / area_inner


def _extract_hs_histogram(
    frame: Optional[np.ndarray],
    bbox: tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    """Compute a normalized 16x16 Hue-Saturation color histogram for appearance re-association."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, int(math.floor(bbox[0])))
    y1 = max(0, int(math.floor(bbox[1])))
    x2 = min(w, int(math.ceil(bbox[2])))
    y2 = min(h, int(math.ceil(bbox[3])))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist.astype(np.float32)


@dataclass
class _BagRecord:
    bag_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    ground_point: tuple[float, float]
    confidence: float
    first_seen_ts: float
    last_seen_ts: float
    anchor_centroid: tuple[float, float]
    source: str = "yolo"
    prev_centroid: Optional[tuple[float, float]] = None
    static_since_ts: Optional[float] = None
    is_static: bool = False
    owner_id: Optional[int] = None
    owner_bound: bool = False
    owner_score: float = 0.0
    owner_scores: dict[int, float] = field(default_factory=dict)
    interact_candidate_id: Optional[int] = None
    interact_duration_sec: float = 0.0
    state: BagState = BagState.MOVING
    unattended_dwell_sec: float = 0.0
    last_owner_distance_m: Optional[float] = None
    last_local_ppm: Optional[float] = None
    last_bg_diff: Optional[float] = None
    empty_floor_frames: int = 0
    color_hist: Optional[np.ndarray] = None
    alert_emitted: bool = False
    occluded: bool = False


class LuggageStateMachine:
    """Deterministic co-movement owner-binding, CARRIED check, 5m pause, and occlusion engine."""

    def __init__(
        self,
        config: StateMachineConfig,
        distance_estimator: DistanceEstimator,
        camera_id: str = "cam_0",
    ) -> None:
        self.config = config
        self.distance_estimator = distance_estimator
        self.camera_id = camera_id
        self._records: dict[int, _BagRecord] = {}
        self._last_ts: Optional[float] = None
        self._recent_alerts: list[tuple[float, float, float]] = []
        self._person_prev_centroids: dict[int, tuple[float, float]] = {}

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Reset all active luggage tracks, alert cooldowns, and motion history."""
        self._records.clear()
        self._last_ts = None
        self._recent_alerts.clear()
        self._person_prev_centroids.clear()
        if camera_id is not None:
            self.camera_id = camera_id

    @staticmethod
    def _is_bag(det: Detection) -> bool:
        return det.class_id in BAG_CLASS_IDS or det.source == "dual_bg"

    def _is_comoving(
        self,
        bag_prev: Optional[tuple[float, float]],
        bag_curr: tuple[float, float],
        person_prev: Optional[tuple[float, float]],
        person_curr: tuple[float, float],
    ) -> bool:
        if bag_prev is None or person_prev is None:
            return False
        bdx = bag_curr[0] - bag_prev[0]
        bdy = bag_curr[1] - bag_prev[1]
        pdx = person_curr[0] - person_prev[0]
        pdy = person_curr[1] - person_prev[1]
        b_spd = math.hypot(bdx, bdy)
        p_spd = math.hypot(pdx, pdy)
        min_px = self.config.carried_comove_min_px
        if b_spd < min_px or p_spd < min_px:
            return False
        cos_sim = (bdx * pdx + bdy * pdy) / (b_spd * p_spd)
        if cos_sim < self.config.carried_comove_cos_min:
            return False
        spd_ratio = max(b_spd, p_spd) / min(b_spd, p_spd)
        return spd_ratio <= self.config.carried_comove_speed_ratio_max

    def _is_elevated_on_person(self, bag: Detection, person: Detection) -> bool:
        """True when bag sits strictly above the person's knee/ankle floor zone."""
        px1, py1, px2, py2 = person.bbox
        ph = max(1.0, py2 - py1)
        bag_cy = bag.centroid[1]
        bag_y2 = bag.bbox[3]

        knee_y = person.knee_y(min_conf=0.25)
        if knee_y is not None:
            # Bag center above knees AND bag bottom lifted above the ankle/floor plane
            return bag_cy < knee_y and bag_y2 < (py2 - self.config.carried_floor_clearance_ratio * ph)

        # Bbox-only fallback: above knee/ankle zone AND lifted off the feet/floor line
        elevated_center = bag_cy <= (py1 + self.config.carried_elevated_y_ratio * ph)
        lifted_bottom = bag_y2 < (py2 - self.config.carried_floor_clearance_ratio * ph)
        return elevated_center and lifted_bottom

    def _detect_carrier(
        self,
        bag: Detection,
        bag_prev_centroid: Optional[tuple[float, float]],
        persons: dict[int, Detection],
    ) -> Optional[int]:
        """Safe CARRIED check: >=65% containment AND (elevated above knee/ankle OR co-moving)."""
        if not self.config.enable_carried_state or not persons:
            return None

        best_pid: Optional[int] = None
        best_score = -1.0
        for pid, person in persons.items():
            cont = _bbox_containment(bag.bbox, person.bbox)
            if cont < self.config.carried_containment_threshold:
                continue

            elevated = self._is_elevated_on_person(bag, person)
            comoving = self._is_comoving(
                bag_prev_centroid,
                bag.centroid,
                self._person_prev_centroids.get(pid),
                person.centroid,
            )
            if not (elevated or comoving):
                continue

            score = cont + (0.5 if elevated else 0.0) + (0.5 if comoving else 0.0)
            if score > best_score:
                best_score = score
                best_pid = pid
        return best_pid

    def _has_hand_or_body_contact(self, bag: Detection, person: Detection) -> bool:
        """Check whether person bbox or wrist keypoints directly touch/overlap the bag."""
        if (
            _bbox_containment(bag.bbox, person.bbox) >= 0.25
            or _bbox_iou(bag.bbox, person.bbox) >= 0.10
        ):
            return True
        wrists = person.wrist_points(min_conf=0.25)
        if wrists:
            bx, by = bag.centroid
            bw = max(20.0, bag.bbox[2] - bag.bbox[0])
            bh = max(20.0, bag.bbox[3] - bag.bbox[1])
            reach = max(bw, bh, 40.0)
            for wx, wy in wrists:
                if math.hypot(wx - bx, wy - by) <= reach:
                    return True
        return False

    def _measure_owner_distance(
        self,
        bag_ground_pt: tuple[float, float],
        person: Detection,
    ) -> tuple[float, float]:
        """Compute (distance_m, local_px_per_m) using ankle-refined person ground point."""
        p_pt = person.foot_ground_point(min_conf=0.25)
        dist_m = self.distance_estimator.distance_meters(
            bag_ground_pt,
            p_pt,
            reference_person_bbox=person.bbox,
        )
        y_mid = 0.5 * (bag_ground_pt[1] + p_pt[1])
        ppm = self.distance_estimator.estimate_ppm(y_mid, reference_person_bbox=person.bbox)
        return dist_m, ppm

    def _nearest_person_distance(
        self,
        ground_pt: tuple[float, float],
        persons: dict[int, Detection],
    ) -> tuple[Optional[int], Optional[float], Optional[float]]:
        """Return (nearest_person_id, distance_m, local_px_per_m) among currently visible persons."""
        best_pid: Optional[int] = None
        best_dist: Optional[float] = None
        best_ppm: Optional[float] = None
        for pid, person in persons.items():
            dist_m, ppm = self._measure_owner_distance(ground_pt, person)
            if best_dist is None or dist_m < best_dist:
                best_pid = pid
                best_dist = dist_m
                best_ppm = ppm
        return best_pid, best_dist, best_ppm

    def _update_owner_scores(
        self,
        rec: _BagRecord,
        bag: Detection,
        bag_prev_centroid: Optional[tuple[float, float]],
        persons: dict[int, Detection],
        timestamp: float,
    ) -> None:
        """Accumulate multi-frame co-movement, contact, and proximity scores for owner binding."""
        if not self.config.enable_comove_owner_binding:
            # Legacy nearest-person binding fallback
            if (
                not rec.owner_bound
                and (timestamp - rec.first_seen_ts) >= self.config.owner_bind_confirm_sec
            ):
                best_id: Optional[int] = None
                best_dist: Optional[float] = None
                for pid, person in persons.items():
                    dist_m, _ = self._measure_owner_distance(bag.ground_point, person)
                    if best_dist is None or dist_m < best_dist:
                        best_dist = dist_m
                        best_id = pid
                if (
                    best_id is not None
                    and best_dist is not None
                    and best_dist <= self.config.owner_bind_radius_m
                ):
                    rec.owner_id = best_id
                    rec.owner_bound = True
                    rec.last_owner_distance_m = best_dist
                if not rec.owner_bound and rec.is_static:
                    rec.owner_id = None
                    rec.owner_bound = True
            return

        if rec.owner_bound:
            return

        bind_radius = self.config.owner_bind_radius_m
        for pid, person in persons.items():
            dist_m, _ = self._measure_owner_distance(bag.ground_point, person)
            if dist_m > bind_radius:
                continue
            prox_score = max(0.05, 1.0 - (dist_m / bind_radius))
            comove_bonus = (
                3.0
                if self._is_comoving(
                    bag_prev_centroid,
                    bag.centroid,
                    self._person_prev_centroids.get(pid),
                    person.centroid,
                )
                else 0.0
            )
            contact_bonus = 2.5 if self._has_hand_or_body_contact(bag, person) else 0.0
            rec.owner_scores[pid] = rec.owner_scores.get(pid, 0.0) + prox_score + comove_bonus + contact_bonus

        # Update provisional owner once confirm window is met; lock firmly upon static confirmation.
        if (timestamp - rec.first_seen_ts) >= self.config.owner_bind_confirm_sec and rec.owner_scores:
            best_pid = max(rec.owner_scores, key=lambda k: rec.owner_scores[k])
            rec.owner_id = best_pid
            rec.owner_score = rec.owner_scores[best_pid]

        if rec.is_static:
            if rec.owner_scores:
                best_pid = max(rec.owner_scores, key=lambda k: rec.owner_scores[k])
                rec.owner_id = best_pid
                rec.owner_score = rec.owner_scores[best_pid]
            else:
                rec.owner_id = None
                rec.owner_score = 0.0
            rec.owner_bound = True

    def _try_reassociate_static(
        self,
        bag: Detection,
        bag_hist: Optional[np.ndarray],
        active_ids: set[int],
        timestamp: float,
    ) -> Optional[int]:
        """Match a new tracker ID to a missing/occluded static bag via distance + IoU + HSV hist."""
        if self.config.reassoc_max_dist_px <= 0.0:
            return None
        bx, by = bag.centroid
        bw = max(1.0, bag.bbox[2] - bag.bbox[0])
        bh = max(1.0, bag.bbox[3] - bag.bbox[1])
        tiny_dist_thresh = 0.35 * max(bw, bh)

        best_old_id: Optional[int] = None
        best_score = -1e9
        for old_id, rec in self._records.items():
            if old_id in active_ids or not rec.is_static:
                continue
            if (timestamp - rec.last_seen_ts) > self.config.occlusion_grace_sec:
                continue
            d = math.hypot(bx - rec.centroid[0], by - rec.centroid[1])
            if d > self.config.reassoc_max_dist_px:
                continue
            iou = _bbox_iou(bag.bbox, rec.bbox)
            if iou < self.config.reassoc_min_iou and d > tiny_dist_thresh:
                continue

            hist_corr = 0.0
            if bag_hist is not None and rec.color_hist is not None:
                hist_corr = float(cv2.compareHist(bag_hist, rec.color_hist, cv2.HISTCMP_CORREL))
                if hist_corr < self.config.reassoc_min_hist_corr:
                    continue

            score = iou + 0.5 * max(0.0, hist_corr) - 0.5 * (d / self.config.reassoc_max_dist_px)
            if score > best_score:
                best_score = score
                best_old_id = old_id
        return best_old_id

    def _is_duplicate_alert(self, centroid: tuple[float, float], timestamp: float) -> bool:
        """Prune expired alert records and suppress alerts near a recent Tier-2 alert."""
        cooldown = self.config.duplicate_alert_cooldown_sec
        radius = self.config.duplicate_alert_radius_px
        if cooldown <= 0.0 or radius <= 0.0:
            return False
        self._recent_alerts = [
            (ax, ay, ats)
            for ax, ay, ats in self._recent_alerts
            if (timestamp - ats) <= cooldown
        ]
        cx, cy = centroid
        return any(
            math.hypot(cx - ax, cy - ay) <= radius for ax, ay, _ in self._recent_alerts
        )

    def _maybe_emit_alert(
        self,
        rec: _BagRecord,
        timestamp: float,
        events: list[AbandonedLuggageEvent],
    ) -> None:
        rec.state = BagState.TIER_2_ABANDONED_ALERT
        if not rec.alert_emitted:
            rec.alert_emitted = True
            if not self._is_duplicate_alert(rec.centroid, timestamp):
                self._recent_alerts.append((rec.centroid[0], rec.centroid[1], timestamp))
                events.append(
                    AbandonedLuggageEvent(
                        camera_id=self.camera_id,
                        bag_id=rec.bag_id,
                        owner_id=rec.owner_id,
                        dwell_sec=round(rec.unattended_dwell_sec, 3),
                        owner_distance_m=(
                            round(rec.last_owner_distance_m, 3)
                            if rec.last_owner_distance_m is not None
                            else None
                        ),
                        bbox=[round(v, 2) for v in rec.bbox],
                        timestamp=timestamp,
                        confidence=rec.confidence,
                    )
                )

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame: Optional[np.ndarray] = None,
        bg_diff_fn: Optional[Callable[[tuple[float, float, float, float]], Optional[float]]] = None,
        roi_check_fn: Optional[Callable[[tuple[float, float]], bool]] = None,
    ) -> tuple[list[BagTrackSnapshot], list[AbandonedLuggageEvent]]:
        """Advance state machine by one frame and return (snapshots, new_tier2_events)."""
        dt = 0.0 if self._last_ts is None else max(0.0, timestamp - self._last_ts)
        self._last_ts = timestamp

        persons: dict[int, Detection] = {}
        bags: list[Detection] = []
        for det in detections:
            if det.class_id == PERSON_CLASS_ID:
                persons[det.track_id] = det
            elif self._is_bag(det):
                if roi_check_fn is not None and not roi_check_fn(det.ground_point):
                    continue
                bags.append(det)

        current_bag_ids = {b.track_id for b in bags}
        seen_record_ids: set[int] = set()
        events: list[AbandonedLuggageEvent] = []

        for bag in bags:
            tid = bag.track_id
            bag_hist = _extract_hs_histogram(frame, bag.bbox)
            if tid not in self._records:
                reassoc_id = self._try_reassociate_static(
                    bag, bag_hist, current_bag_ids | seen_record_ids, timestamp
                )
                if reassoc_id is not None:
                    rec = self._records.pop(reassoc_id)
                    rec.bag_id = tid
                    rec.anchor_centroid = bag.centroid
                    rec.empty_floor_frames = 0
                    self._records[tid] = rec
                else:
                    self._records[tid] = _BagRecord(
                        bag_id=tid,
                        class_name=bag.class_name,
                        bbox=bag.bbox,
                        centroid=bag.centroid,
                        ground_point=bag.ground_point,
                        confidence=bag.confidence,
                        first_seen_ts=timestamp,
                        last_seen_ts=timestamp,
                        anchor_centroid=bag.centroid,
                        source=bag.source,
                        color_hist=bag_hist,
                    )

            rec = self._records[tid]
            bag_prev_centroid = rec.centroid if tid in seen_record_ids or rec.last_seen_ts < timestamp else rec.prev_centroid
            rec.prev_centroid = rec.centroid
            rec.class_name = bag.class_name
            rec.bbox = bag.bbox
            rec.centroid = bag.centroid
            rec.ground_point = bag.ground_point
            rec.confidence = bag.confidence
            rec.source = bag.source
            rec.last_seen_ts = timestamp
            rec.occluded = False
            rec.empty_floor_frames = 0
            rec.last_local_ppm = self.distance_estimator.estimate_ppm(bag.ground_point[1])
            if bag_hist is not None:
                if rec.color_hist is None:
                    rec.color_hist = bag_hist
                else:
                    rec.color_hist = (0.8 * rec.color_hist + 0.2 * bag_hist).astype(np.float32)
            seen_record_ids.add(tid)

            # 0. Safe CARRIED detection (never triggers on stationary floor bags near feet)
            carrier_pid = self._detect_carrier(bag, bag_prev_centroid, persons)
            if carrier_pid is not None:
                rec.anchor_centroid = bag.centroid
                rec.static_since_ts = None
                rec.is_static = False
                rec.unattended_dwell_sec = 0.0
                rec.alert_emitted = False
                rec.state = BagState.CARRIED
                rec.owner_bound = False
                rec.owner_scores[carrier_pid] = rec.owner_scores.get(carrier_pid, 0.0) + 5.0
                rec.owner_id = carrier_pid
                rec.owner_score = rec.owner_scores[carrier_pid]
                dist_m, ppm = self._measure_owner_distance(bag.ground_point, persons[carrier_pid])
                rec.last_owner_distance_m = dist_m
                rec.last_local_ppm = ppm
                continue

            # 1. Stationary detection (rolling displacement relative to anchor)
            was_static = rec.is_static
            drift = math.hypot(
                bag.centroid[0] - rec.anchor_centroid[0],
                bag.centroid[1] - rec.anchor_centroid[1],
            )
            if drift > self.config.max_drift_px:
                # Bag was picked up or carried: reset stationary & dwell timer.
                rec.anchor_centroid = bag.centroid
                rec.static_since_ts = None
                rec.is_static = False
                rec.unattended_dwell_sec = 0.0
                rec.alert_emitted = False
                rec.state = BagState.MOVING
                # Allow re-scoring if bag moved (supports pickup handoff / owner ID switch)
                rec.owner_bound = False
                if rec.owner_scores:
                    rec.owner_scores = {k: v * 0.25 for k, v in rec.owner_scores.items()}
            else:
                if rec.static_since_ts is None:
                    rec.static_since_ts = timestamp
                if (timestamp - rec.static_since_ts) >= self.config.static_confirm_sec:
                    rec.is_static = True

            # 2. Multi-frame co-movement & contact owner binding
            self._update_owner_scores(rec, bag, bag_prev_centroid, persons, timestamp)

            # 3. 5-Meter Owner-Proximity Pause Rule
            if not rec.is_static:
                if rec.owner_id is not None and rec.owner_id in persons:
                    dist_m, ppm = self._measure_owner_distance(
                        bag.ground_point, persons[rec.owner_id]
                    )
                    rec.last_owner_distance_m = dist_m
                    rec.last_local_ppm = ppm
                else:
                    rec.last_owner_distance_m = None
                rec.state = BagState.MOVING
                continue

            # Start counting cleanly after the frame static confirmation completes.
            dwell_dt = 0.0 if (not was_static and rec.is_static) else dt

            owner_visible = rec.owner_id is not None and rec.owner_id in persons

            # Smart owner rebind if original owner ID disappeared but a person directly interacts
            # with the static bag (e.g., owner returned with a new tracker ID or companion took over).
            if (
                not owner_visible
                and self.config.owner_rebind_interact_sec > 0.0
                and persons
            ):
                interactor: Optional[int] = None
                for pid, person in persons.items():
                    if self._has_hand_or_body_contact(bag, person):
                        interactor = pid
                        break
                if interactor is not None:
                    if rec.interact_candidate_id == interactor:
                        rec.interact_duration_sec += dt
                    else:
                        rec.interact_candidate_id = interactor
                        rec.interact_duration_sec = dt
                    if rec.interact_duration_sec >= self.config.owner_rebind_interact_sec:
                        rec.owner_id = interactor
                        rec.owner_scores[interactor] = rec.owner_scores.get(interactor, 0.0) + 4.0
                        rec.owner_score = rec.owner_scores[interactor]
                        rec.interact_candidate_id = None
                        rec.interact_duration_sec = 0.0
                        owner_visible = True
                else:
                    rec.interact_candidate_id = None
                    rec.interact_duration_sec = 0.0

            if owner_visible:
                owner = persons[rec.owner_id]  # type: ignore[index]
                dist_m, ppm = self._measure_owner_distance(bag.ground_point, owner)
                rec.last_owner_distance_m = dist_m
                rec.last_local_ppm = ppm

                if dist_m <= self.config.owner_proximity_radius_m:
                    # Strictly PAUSE timer while owner stays within 5.0m radius.
                    if not rec.alert_emitted:
                        rec.state = BagState.STATIC_ATTENDED
                    continue
            else:
                if (
                    rec.owner_id is None
                    and self.config.unowned_attend_radius_m > 0.0
                    and persons
                ):
                    _, nearest_dist, nearest_ppm = self._nearest_person_distance(
                        bag.ground_point, persons
                    )
                    if (
                        nearest_dist is not None
                        and nearest_dist <= self.config.unowned_attend_radius_m
                    ):
                        rec.last_owner_distance_m = nearest_dist
                        rec.last_local_ppm = nearest_ppm
                        if not rec.alert_emitted:
                            rec.state = BagState.STATIC_ATTENDED
                        continue
                rec.last_owner_distance_m = None

            # Owner is > 5.0m away, unknown, or absent from frame -> advance timer.
            rec.unattended_dwell_sec += dwell_dt
            if rec.unattended_dwell_sec >= self.config.abandon_threshold_sec:
                self._maybe_emit_alert(rec, timestamp, events)
            else:
                rec.state = BagState.UNATTENDED_COUNTDOWN

        # 4. Occlusion Memory Buffer, Floor-Patch Pickup Check & Expired Track Pruning
        expired_ids: list[int] = []
        for tid, rec in self._records.items():
            if tid in seen_record_ids:
                continue
            lost_sec = timestamp - rec.last_seen_ts
            grace = (
                self.config.occlusion_grace_sec
                if rec.is_static
                else self.config.max_track_lost_sec
            )
            if lost_sec > grace:
                expired_ids.append(tid)
                continue

            if not rec.is_static:
                continue

            rec.occluded = True
            # Check if an active person physically overlaps the static bag's floor footprint.
            occluded_by_person = any(
                max(_bbox_iou(rec.bbox, p.bbox), _bbox_containment(rec.bbox, p.bbox)) >= 0.25
                for p in persons.values()
            )

            bg_diff: Optional[float] = None
            if bg_diff_fn is not None and self.config.enable_floor_pickup_check:
                bg_diff = bg_diff_fn(rec.bbox)
                rec.last_bg_diff = bg_diff

            # Case A: Floor visibly matches clean background with no person standing over it -> PICKED_UP
            if (
                not occluded_by_person
                and bg_diff is not None
                and bg_diff < self.config.pickup_bg_diff_threshold
            ):
                rec.empty_floor_frames += 1
                if rec.empty_floor_frames >= self.config.pickup_confirm_frames:
                    expired_ids.append(tid)
                    continue
            else:
                rec.empty_floor_frames = 0

            # Update owner distance telemetry if owner is still visible while bag is occluded.
            owner_visible = rec.owner_id is not None and rec.owner_id in persons
            owner_within_radius = False
            if owner_visible:
                owner = persons[rec.owner_id]  # type: ignore[index]
                dist_m, ppm = self._measure_owner_distance(rec.ground_point, owner)
                rec.last_owner_distance_m = dist_m
                rec.last_local_ppm = ppm
                owner_within_radius = dist_m <= self.config.owner_proximity_radius_m
            else:
                if (
                    rec.owner_id is None
                    and self.config.unowned_attend_radius_m > 0.0
                    and persons
                ):
                    _, nearest_dist, nearest_ppm = self._nearest_person_distance(
                        rec.ground_point, persons
                    )
                    if (
                        nearest_dist is not None
                        and nearest_dist <= self.config.unowned_attend_radius_m
                    ):
                        rec.last_owner_distance_m = nearest_dist
                        rec.last_local_ppm = nearest_ppm
                        owner_within_radius = True
                    else:
                        rec.last_owner_distance_m = None
                else:
                    rec.last_owner_distance_m = None

            # Case B: Confirmed occlusion (person blocking view OR floor still occupied) -> keep ticking!
            # Guard: for unknown dual_bg blobs (not verified YOLO luggage), do NOT tick/alert solely
            # from person overlap (prevents a standing commuter's silhouette from self-triggering).
            if rec.source == "dual_bg":
                confirmed_occupied = (
                    not occluded_by_person
                    and bg_diff is not None
                    and bg_diff >= self.config.pickup_bg_diff_threshold
                )
            else:
                confirmed_occupied = occluded_by_person or (
                    bg_diff is not None and bg_diff >= self.config.pickup_bg_diff_threshold
                )
            if confirmed_occupied and self.config.tick_during_confirmed_occlusion:
                if owner_within_radius:
                    if not rec.alert_emitted:
                        rec.state = BagState.STATIC_ATTENDED
                else:
                    rec.unattended_dwell_sec += dt
                    if rec.unattended_dwell_sec >= self.config.abandon_threshold_sec:
                        self._maybe_emit_alert(rec, timestamp, events)
                    else:
                        rec.state = BagState.UNATTENDED_COUNTDOWN

        for tid in expired_ids:
            del self._records[tid]

        # Record current person centroids for next-frame co-movement vectors.
        self._person_prev_centroids = {pid: p.centroid for pid, p in persons.items()}

        snapshots: list[BagTrackSnapshot] = []
        for rec in self._records.values():
            owner_bbox = (
                persons[rec.owner_id].bbox
                if rec.owner_id is not None and rec.owner_id in persons
                else None
            )
            snapshots.append(
                BagTrackSnapshot(
                    bag_id=rec.bag_id,
                    owner_id=rec.owner_id,
                    state=rec.state,
                    dwell_sec=round(rec.unattended_dwell_sec, 3),
                    owner_distance_m=(
                        round(rec.last_owner_distance_m, 3)
                        if rec.last_owner_distance_m is not None
                        else None
                    ),
                    bbox=rec.bbox,
                    owner_bbox=owner_bbox,
                    confidence=rec.confidence,
                    occluded=rec.occluded,
                    alert_emitted=rec.alert_emitted,
                    class_name=rec.class_name,
                    owner_score=round(rec.owner_score, 2),
                    bg_diff_score=(
                        round(rec.last_bg_diff, 4) if rec.last_bg_diff is not None else None
                    ),
                    local_px_per_m=(
                        round(rec.last_local_ppm, 1) if rec.last_local_ppm is not None else None
                    ),
                    source="dual_bg" if rec.source == "dual_bg" else "yolo",
                )
            )
        return snapshots, events
