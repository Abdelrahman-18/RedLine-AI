"""Stage 4: Deterministic Spatio-Temporal Abandoned Luggage State Machine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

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
    static_since_ts: Optional[float] = None
    is_static: bool = False
    owner_id: Optional[int] = None
    owner_bound: bool = False
    state: BagState = BagState.MOVING
    unattended_dwell_sec: float = 0.0
    last_owner_distance_m: Optional[float] = None
    alert_emitted: bool = False
    occluded: bool = False


class LuggageStateMachine:
    """Deterministic owner-binding, 5m proximity pause, and occlusion memory state machine."""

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

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Reset all active luggage tracks, alert cooldowns, and timestamps."""
        self._records.clear()
        self._last_ts = None
        self._recent_alerts.clear()
        if camera_id is not None:
            self.camera_id = camera_id

    @staticmethod
    def _is_bag(det: Detection) -> bool:
        return det.class_id in BAG_CLASS_IDS or det.source == "dual_bg"

    def _find_nearest_person(
        self,
        bag_ground_pt: tuple[float, float],
        persons: dict[int, Detection],
    ) -> tuple[Optional[int], Optional[float]]:
        best_id: Optional[int] = None
        best_dist: Optional[float] = None
        for pid, person in persons.items():
            dist = self.distance_estimator.distance_meters(
                bag_ground_pt,
                person.ground_point,
                reference_person_bbox=person.bbox,
            )
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_id = pid
        return best_id, best_dist

    def _try_reassociate_static(
        self,
        bag: Detection,
        active_ids: set[int],
    ) -> Optional[int]:
        """Match a new tracker ID back to a missing or occluded static bag nearby."""
        if self.config.reassoc_max_dist_px <= 0.0:
            return None
        bx, by = bag.centroid
        best_old_id: Optional[int] = None
        best_dist = self.config.reassoc_max_dist_px
        for old_id, rec in self._records.items():
            if old_id in active_ids or not rec.is_static:
                continue
            d = math.hypot(bx - rec.centroid[0], by - rec.centroid[1])
            if d <= best_dist:
                best_dist = d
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

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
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
                bags.append(det)

        current_bag_ids = {b.track_id for b in bags}
        seen_record_ids: set[int] = set()
        events: list[AbandonedLuggageEvent] = []

        for bag in bags:
            tid = bag.track_id
            if tid not in self._records:
                reassoc_id = self._try_reassociate_static(bag, current_bag_ids | seen_record_ids)
                if reassoc_id is not None:
                    rec = self._records.pop(reassoc_id)
                    rec.bag_id = tid
                    # Re-anchor centroid on ID switch so box jitter within reassoc_max_dist_px
                    # does not immediately trigger a false MOVING reset.
                    rec.anchor_centroid = bag.centroid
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
                    )

            rec = self._records[tid]
            rec.class_name = bag.class_name
            rec.bbox = bag.bbox
            rec.centroid = bag.centroid
            rec.ground_point = bag.ground_point
            rec.confidence = bag.confidence
            rec.last_seen_ts = timestamp
            rec.occluded = False
            seen_record_ids.add(tid)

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
                if rec.owner_id is None:
                    rec.owner_bound = False
            else:
                if rec.static_since_ts is None:
                    rec.static_since_ts = timestamp
                if (timestamp - rec.static_since_ts) >= self.config.static_confirm_sec:
                    rec.is_static = True

            # 2. Owner binding (bind nearest person within owner_bind_radius_m)
            if (
                not rec.owner_bound
                and (timestamp - rec.first_seen_ts) >= self.config.owner_bind_confirm_sec
            ):
                nearest_pid, nearest_dist = self._find_nearest_person(bag.ground_point, persons)
                if nearest_pid is not None and nearest_dist is not None:
                    if nearest_dist <= self.config.owner_bind_radius_m:
                        rec.owner_id = nearest_pid
                        rec.owner_bound = True
                        rec.last_owner_distance_m = nearest_dist
                # If the bag has already become static with no nearby owner, finalize as UNKNOWN.
                if not rec.owner_bound and rec.is_static:
                    rec.owner_id = None
                    rec.owner_bound = True

            # 3. 5-Meter Owner-Proximity Pause Rule
            if not rec.is_static:
                if rec.owner_id is not None and rec.owner_id in persons:
                    owner = persons[rec.owner_id]
                    rec.last_owner_distance_m = self.distance_estimator.distance_meters(
                        bag.ground_point,
                        owner.ground_point,
                        reference_person_bbox=owner.bbox,
                    )
                else:
                    rec.last_owner_distance_m = None
                rec.state = BagState.MOVING
                continue

            # Start counting cleanly after the frame static confirmation completes.
            dwell_dt = 0.0 if (not was_static and rec.is_static) else dt

            owner_visible = rec.owner_id is not None and rec.owner_id in persons
            if owner_visible:
                owner = persons[rec.owner_id]  # type: ignore[index]
                dist_m = self.distance_estimator.distance_meters(
                    bag.ground_point,
                    owner.ground_point,
                    reference_person_bbox=owner.bbox,
                )
                rec.last_owner_distance_m = dist_m

                if dist_m <= self.config.owner_proximity_radius_m:
                    # Strictly PAUSE timer while owner stays within 5.0m radius.
                    if not rec.alert_emitted:
                        rec.state = BagState.STATIC_ATTENDED
                    continue
            else:
                rec.last_owner_distance_m = None

            # Owner is > 5.0m away, unknown, or absent from frame -> advance timer.
            rec.unattended_dwell_sec += dwell_dt
            if rec.unattended_dwell_sec >= self.config.abandon_threshold_sec:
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
            else:
                rec.state = BagState.UNATTENDED_COUNTDOWN

        # 4. Occlusion Memory Buffer & Expired Track Pruning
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
            if lost_sec <= grace:
                if rec.is_static:
                    rec.occluded = True
                    # Update owner distance telemetry if owner is still visible while bag is occluded.
                    if rec.owner_id is not None and rec.owner_id in persons:
                        owner = persons[rec.owner_id]
                        rec.last_owner_distance_m = self.distance_estimator.distance_meters(
                            rec.ground_point,
                            owner.ground_point,
                            reference_person_bbox=owner.bbox,
                        )
                    else:
                        rec.last_owner_distance_m = None
            else:
                expired_ids.append(tid)

        for tid in expired_ids:
            del self._records[tid]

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
                )
            )
        return snapshots, events
