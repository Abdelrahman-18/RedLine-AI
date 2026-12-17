"""Deterministic unit tests for the Abandoned Luggage 5m Owner-Proximity Engine."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vision_engine.luggage.detector_tracker import DetectorTracker
from vision_engine.luggage.distance_estimator import DistanceEstimator
from vision_engine.luggage.dual_bg import DualRateBackgroundSubtractor
from vision_engine.luggage.schemas import (
    AbandonedLuggageEvent,
    BagState,
    Detection,
    DetectorConfig,
    DualBGConfig,
    LuggagePipelineConfig,
    StateMachineConfig,
    TrackerConfig,
)
from vision_engine.luggage.state_machine import LuggageStateMachine


def _person(track_id: int, ground_x: float, ground_y: float = 400.0) -> Detection:
    return Detection(
        track_id=track_id,
        class_id=0,
        class_name="person",
        confidence=0.92,
        bbox=(ground_x - 20.0, ground_y - 120.0, ground_x + 20.0, ground_y),
    )


def _bag(
    track_id: int,
    ground_x: float,
    ground_y: float = 400.0,
    class_id: int = 28,
    class_name: str = "suitcase",
) -> Detection:
    return Detection(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        confidence=0.88,
        bbox=(ground_x - 15.0, ground_y - 30.0, ground_x + 15.0, ground_y),
    )


def _make_sm(
    abandon_threshold_sec: float = 10.0,
    static_confirm_sec: float = 2.0,
    occlusion_grace_sec: float = 4.0,
    pixels_per_meter: float = 50.0,
) -> LuggageStateMachine:
    cfg = StateMachineConfig(
        owner_bind_radius_m=3.5,
        owner_bind_confirm_sec=0.0,
        max_drift_px=15.0,
        static_confirm_sec=static_confirm_sec,
        owner_proximity_radius_m=5.0,
        abandon_threshold_sec=abandon_threshold_sec,
        occlusion_grace_sec=occlusion_grace_sec,
        reassoc_max_dist_px=40.0,
        max_track_lost_sec=8.0,
    )
    est = DistanceEstimator(pixels_per_meter=pixels_per_meter)
    return LuggageStateMachine(config=cfg, distance_estimator=est, camera_id="test_cam_01")


def test_owner_within_5m_pauses_timer_and_never_alerts() -> None:
    """(a) Owner stays within 5m -> timer stays paused at 0s, zero alerts."""
    sm = _make_sm(abandon_threshold_sec=10.0, static_confirm_sec=2.0, pixels_per_meter=50.0)
    # Bag at x=100, owner at x=250 -> 150 px / 50 px/m = 3.0m (<= 5.0m)
    all_events: list[AbandonedLuggageEvent] = []
    last_snaps = []
    for t in range(0, 31):
        snaps, events = sm.update([_person(1, 250.0), _bag(10, 100.0)], timestamp=float(t))
        all_events.extend(events)
        last_snaps = snaps

    assert len(all_events) == 0
    assert len(last_snaps) == 1
    snap = last_snaps[0]
    assert snap.owner_id == 1
    assert snap.state == BagState.STATIC_ATTENDED
    assert snap.dwell_sec == pytest.approx(0.0)
    assert snap.owner_distance_m == pytest.approx(3.0)


def test_owner_leaves_over_5m_triggers_tier2_alert_once() -> None:
    """(b) Owner exits >5m -> countdown starts -> Tier-2 Pydantic alert fires once."""
    sm = _make_sm(abandon_threshold_sec=10.0, static_confirm_sec=2.0, pixels_per_meter=50.0)

    # t=0..2: owner within 2.0m (x=200 vs bag x=100), bag becomes static at t=2
    for t in [0.0, 1.0, 2.0]:
        snaps, events = sm.update([_person(1, 200.0), _bag(10, 100.0)], timestamp=t)
        assert not events
    assert snaps[0].state == BagState.STATIC_ATTENDED
    assert snaps[0].dwell_sec == pytest.approx(0.0)

    # t=3..11: owner walks to x=400 -> 300 px / 50 px/m = 6.0m (> 5.0m)
    for t in range(3, 12):
        snaps, events = sm.update([_person(1, 400.0), _bag(10, 100.0)], timestamp=float(t))
        assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN
        assert not events

    # t=12: dwell reaches 10.0s -> Tier-2 alert emitted
    snaps, events = sm.update([_person(1, 400.0), _bag(10, 100.0)], timestamp=12.0)
    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, AbandonedLuggageEvent)
    assert ev.camera_id == "test_cam_01"
    assert ev.event_type == "ABANDONED_LUGGAGE"
    assert ev.tier == 2
    assert ev.bag_id == 10
    assert ev.owner_id == 1
    assert ev.dwell_sec == pytest.approx(10.0)
    assert ev.owner_distance_m == pytest.approx(6.0)
    assert snaps[0].state == BagState.TIER_2_ABANDONED_ALERT

    # Verify JSON round-trip for Redis Pub/Sub compatibility
    parsed = json.loads(ev.model_dump_json())
    assert parsed["event_type"] == "ABANDONED_LUGGAGE"
    assert parsed["tier"] == 2

    # t=13..15: no duplicate Tier-2 alerts for the same abandonment episode
    for t in [13.0, 14.0, 15.0]:
        _, extra_events = sm.update([_person(1, 400.0), _bag(10, 100.0)], timestamp=t)
        assert extra_events == []


def test_owner_returns_within_5m_prevents_alert() -> None:
    """(c) Owner returns <5m before threshold -> timer pauses and alert is prevented."""
    sm = _make_sm(abandon_threshold_sec=10.0, static_confirm_sec=2.0, pixels_per_meter=50.0)

    # Static at t=2 with owner nearby
    for t in [0.0, 1.0, 2.0]:
        sm.update([_person(1, 150.0), _bag(10, 100.0)], timestamp=t)

    # Owner walks >5m (6.0m) for 6 seconds (t=3..8) -> dwell_sec = 6.0 < 10.0
    for t in range(3, 9):
        snaps, events = sm.update([_person(1, 400.0), _bag(10, 100.0)], timestamp=float(t))
        assert not events
    assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN
    assert snaps[0].dwell_sec == pytest.approx(6.0)

    # Owner returns to 2.0m (x=200) for t=9..20 -> timer must stay paused at 6.0s, no alert
    for t in range(9, 21):
        snaps, events = sm.update([_person(1, 200.0), _bag(10, 100.0)], timestamp=float(t))
        assert not events
        assert snaps[0].state == BagState.STATIC_ATTENDED
        assert snaps[0].dwell_sec == pytest.approx(6.0)


def test_temporary_occlusion_preserves_state_and_timer() -> None:
    """(d) Occluding a static bag (< grace_sec) preserves state & dwell without false reset."""
    sm = _make_sm(
        abandon_threshold_sec=10.0,
        static_confirm_sec=2.0,
        occlusion_grace_sec=4.0,
        pixels_per_meter=50.0,
    )

    # Static at t=2, then owner absent for 5s -> dwell = 5.0s at t=7
    for t in range(0, 8):
        dets = [_person(1, 150.0), _bag(10, 100.0)] if t <= 2 else [_bag(10, 100.0)]
        snaps, _ = sm.update(dets, timestamp=float(t))
    assert snaps[0].dwell_sec == pytest.approx(5.0)
    assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN

    # Occlude bag completely for 3 seconds (t=8, 9, 10 <= occlusion_grace_sec=4.0)
    for t in [8.0, 9.0, 10.0]:
        snaps, events = sm.update([], timestamp=t)
        assert not events
        assert len(snaps) == 1
        assert snaps[0].occluded is True
        assert snaps[0].dwell_sec == pytest.approx(5.0)
        assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN

    # Bag reappears at t=11 (even if tracker assigned a new ID=25 near same spot!)
    snaps, events = sm.update([_bag(25, 103.0)], timestamp=11.0)
    assert not events
    assert len(snaps) == 1
    assert snaps[0].bag_id == 25
    assert snaps[0].occluded is False
    assert snaps[0].dwell_sec == pytest.approx(6.0)

    # Continues counting to 10.0s and triggers alert at t=15
    for t in [12.0, 13.0, 14.0]:
        snaps, events = sm.update([_bag(25, 103.0)], timestamp=t)
        assert not events
    snaps, events = sm.update([_bag(25, 103.0)], timestamp=15.0)
    assert len(events) == 1
    assert events[0].bag_id == 25
    assert snaps[0].state == BagState.TIER_2_ABANDONED_ALERT

    # If occluded longer than occlusion_grace_sec (4.0s), record expires cleanly
    for t in [16.0, 17.0, 18.0, 19.0, 20.0]:
        snaps, _ = sm.update([], timestamp=t)
    assert snaps == []


def test_bag_picked_up_resets_to_moving() -> None:
    """(e) Bag picked up and carried away (> max_drift_px) resets state to MOVING."""
    sm = _make_sm(abandon_threshold_sec=10.0, static_confirm_sec=2.0, pixels_per_meter=50.0)

    # Bag static and unattended for 5s (dwell = 5.0s)
    for t in range(0, 8):
        dets = [_person(1, 150.0), _bag(10, 100.0)] if t <= 2 else [_bag(10, 100.0)]
        snaps, _ = sm.update(dets, timestamp=float(t))
    assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN
    assert snaps[0].dwell_sec == pytest.approx(5.0)

    # Bag is picked up and moved 40 px (> max_drift_px=15.0)
    snaps, events = sm.update([_person(1, 145.0), _bag(10, 140.0)], timestamp=8.0)
    assert not events
    assert len(snaps) == 1
    assert snaps[0].state == BagState.MOVING
    assert snaps[0].dwell_sec == pytest.approx(0.0)


def test_unknown_owner_bag_counts_down_when_static() -> None:
    """Bag appearing alone with no nearby person gets owner_id=None and triggers alert."""
    sm = _make_sm(abandon_threshold_sec=5.0, static_confirm_sec=1.0, pixels_per_meter=50.0)
    events_all: list[AbandonedLuggageEvent] = []
    for t in range(0, 7):
        snaps, events = sm.update([_bag(7, 300.0)], timestamp=float(t))
        events_all.extend(events)

    assert len(events_all) == 1
    assert events_all[0].owner_id is None
    assert snaps[0].state == BagState.TIER_2_ABANDONED_ALERT


def test_distance_estimator_homography_and_fallback() -> None:
    """Verify both 3x3 homography ground-plane math and pixels_per_meter fallback."""
    fallback = DistanceEstimator(pixels_per_meter=50.0)
    assert not fallback.uses_homography
    assert fallback.distance_meters((0.0, 0.0), (250.0, 0.0)) == pytest.approx(5.0)

    # Compute homography mapping a 100x200 pixel rectangle to a 4m x 8m floor region
    img_pts = [[100, 100], [200, 100], [200, 300], [100, 300]]
    world_pts = [[0.0, 0.0], [4.0, 0.0], [4.0, 8.0], [0.0, 8.0]]
    H = DistanceEstimator.compute_homography(img_pts, world_pts)
    calib = DistanceEstimator(homography_matrix=H, pixels_per_meter=50.0)
    assert calib.uses_homography
    assert calib.distance_meters((100.0, 100.0), (200.0, 100.0)) == pytest.approx(4.0, abs=1e-4)
    assert calib.distance_meters((100.0, 100.0), (100.0, 300.0)) == pytest.approx(8.0, abs=1e-4)


def test_config_yaml_loads_and_dual_bg_dedups() -> None:
    """Verify default YAML config loads cleanly and Dual-BG deduplicates YOLO overlap."""
    cfg_path = Path("configs/luggage_config.yaml")
    cfg = LuggagePipelineConfig.from_yaml(cfg_path)
    assert cfg.detector.model_path == "yolo26m.pt"
    assert cfg.detector.target_classes == [0, 24, 26, 28]
    assert cfg.dual_bg_hybrid.enable_dual_bg_hybrid is False
    assert cfg.distance.scale_mode == "fixed"
    assert cfg.distance.person_height_m == pytest.approx(1.70)
    assert cfg.state_machine.owner_proximity_radius_m == pytest.approx(5.0)

    dual_bg = DualRateBackgroundSubtractor(DualBGConfig(min_static_frames=3, min_area_px=100))
    bg = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(10):
        dual_bg.update(bg, [])

    fg = bg.copy()
    fg[80:140, 100:160] = (220, 220, 220)
    existing_yolo = [
        Detection(
            track_id=1,
            class_id=28,
            class_name="suitcase",
            confidence=0.9,
            bbox=(100.0, 80.0, 160.0, 140.0),
        )
    ]
    for _ in range(5):
        deduped = dual_bg.update(fg, existing_yolo)
    assert deduped == []


def test_distance_estimator_person_height_scale() -> None:
    """Verify dynamic person_height scale math (local_ppm = h_px / 1.70) and fallback."""
    est = DistanceEstimator(
        pixels_per_meter=45.0,
        scale_mode="person_height",
        person_height_m=1.70,
    )
    # Person bbox height = 85 px -> local_ppm = 85 / 1.70 = 50.0 px/m -> 250 px = 5.0 m
    owner_85px = (100.0, 215.0, 140.0, 300.0)
    assert est.distance_meters((0.0, 300.0), (250.0, 300.0), owner_85px) == pytest.approx(5.0)

    # Distant person bbox height = 34 px -> local_ppm = 34 / 1.70 = 20.0 px/m -> 120 px = 6.0 m
    owner_34px = (100.0, 266.0, 120.0, 300.0)
    assert est.distance_meters((0.0, 300.0), (120.0, 300.0), owner_34px) == pytest.approx(6.0)

    # Without reference_person_bbox, cleanly falls back to fixed pixels_per_meter=45.0
    assert est.distance_meters((0.0, 300.0), (90.0, 300.0), None) == pytest.approx(2.0)


def test_state_machine_person_height_scale_detects_distant_owner() -> None:
    """State machine using person_height triggers alert when distant owner exits 5m in perspective."""
    cfg = StateMachineConfig(
        owner_bind_radius_m=3.5,
        owner_bind_confirm_sec=0.0,
        max_drift_px=15.0,
        static_confirm_sec=1.0,
        owner_proximity_radius_m=5.0,
        abandon_threshold_sec=5.0,
    )
    est = DistanceEstimator(pixels_per_meter=45.0, scale_mode="person_height", person_height_m=1.70)
    sm = LuggageStateMachine(config=cfg, distance_estimator=est, camera_id="test_persp")

    # Initially owner stands beside bag (85 px tall -> 50 px/m, 50 px away = 1.0 m)
    near_owner = Detection(
        track_id=1,
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=(130.0, 315.0, 170.0, 400.0),
    )
    for t in [0.0, 1.0]:
        snaps, events = sm.update([near_owner, _bag(10, 100.0)], timestamp=t)
        assert not events
    assert snaps[0].state == BagState.STATIC_ATTENDED

    # Owner walks away in perspective: shrinks to 34 px tall (20 px/m), 120 px away -> 6.0 m (> 5.0 m).
    # Under fixed 45 px/m this would be 2.67 m and stay falsely paused!
    distant_owner = Detection(
        track_id=1,
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=(210.0, 366.0, 230.0, 400.0),
    )
    for t in [2.0, 3.0, 4.0, 5.0, 6.0]:
        snaps, events = sm.update([distant_owner, _bag(10, 100.0)], timestamp=t)
    assert len(events) == 1
    assert events[0].owner_distance_m == pytest.approx(6.0)
    assert snaps[0].state == BagState.TIER_2_ABANDONED_ALERT


def test_duplicate_alert_spatial_cooldown() -> None:
    """Suppress duplicate Tier-2 alerts within radius & cooldown, allow distant or expired."""
    cfg = StateMachineConfig(
        static_confirm_sec=1.0,
        abandon_threshold_sec=5.0,
        duplicate_alert_radius_px=65.0,
        duplicate_alert_cooldown_sec=45.0,
    )
    est = DistanceEstimator(pixels_per_meter=50.0)
    sm = LuggageStateMachine(config=cfg, distance_estimator=est, camera_id="test_dup")

    # Bag 10 at x=100 reaches 5s dwell at t=6.0 -> fires 1st alert
    for t in range(0, 7):
        _, events = sm.update([_bag(10, 100.0)], timestamp=float(t))
    assert len(events) == 1

    # Bag 11 appears 20px away (x=120) while cooldown active -> alert suppressed at t=13.0
    for t in range(7, 14):
        _, events = sm.update([_bag(10, 100.0), _bag(11, 120.0)], timestamp=float(t))
        assert events == []

    # Bag 12 appears 200px away (x=300 > 65px) -> fires alert at t=20.0
    all_far_events = []
    for t in range(14, 21):
        _, events = sm.update([_bag(12, 300.0)], timestamp=float(t))
        all_far_events.extend(events)
    assert len(all_far_events) == 1
    assert all_far_events[0].bag_id == 12

    # Bag 13 appears near x=110 after 45s cooldown expires (t=52..58, 52-6=46s > 45s) -> fires
    all_after_cd = []
    for t in range(52, 59):
        _, events = sm.update([_bag(13, 110.0)], timestamp=float(t))
        all_after_cd.extend(events)
    assert len(all_after_cd) == 1
    assert all_after_cd[0].bag_id == 13


def test_zero_gap_static_id_reassociation_preserves_countdown() -> None:
    """Consecutive-frame ID switch within reassoc_max_dist_px preserves owner & dwell timer."""
    cfg = StateMachineConfig(
        owner_bind_radius_m=3.5,
        max_drift_px=15.0,
        static_confirm_sec=1.0,
        owner_proximity_radius_m=5.0,
        abandon_threshold_sec=10.0,
        reassoc_max_dist_px=55.0,
    )
    est = DistanceEstimator(pixels_per_meter=50.0)
    sm = LuggageStateMachine(config=cfg, distance_estimator=est, camera_id="test_reassoc")

    # t=0..1: owner near bag_id=10 -> STATIC_ATTENDED
    for t in [0.0, 1.0]:
        snaps, _ = sm.update([_person(1, 150.0), _bag(10, 100.0)], timestamp=t)
    assert snaps[0].owner_id == 1
    assert snaps[0].state == BagState.STATIC_ATTENDED

    # t=2..6: owner leaves -> UNATTENDED_COUNTDOWN reaches 5.0s
    for t in [2.0, 3.0, 4.0, 5.0, 6.0]:
        snaps, _ = sm.update([_bag(10, 100.0)], timestamp=t)
    assert snaps[0].dwell_sec == pytest.approx(5.0)

    # t=7.0: zero-gap tracker ID switch from bag_id=10 to bag_id=77 (20px shift <= 55px)
    snaps, events = sm.update([_bag(77, 120.0)], timestamp=7.0)
    assert not events
    assert len(snaps) == 1
    assert snaps[0].bag_id == 77
    assert snaps[0].owner_id == 1
    assert snaps[0].state == BagState.UNATTENDED_COUNTDOWN
    assert snaps[0].dwell_sec == pytest.approx(6.0)

    # t=8..11: reaches 10.0s -> Tier-2 alert emitted for bag_id=77 with owner_id=1
    all_events = []
    for t in [8.0, 9.0, 10.0, 11.0]:
        snaps, events = sm.update([_bag(77, 120.0)], timestamp=t)
        all_events.extend(events)
    assert len(all_events) == 1
    assert all_events[0].bag_id == 77
    assert all_events[0].owner_id == 1


def test_dual_bg_light_switch_and_person_overlap_guards() -> None:
    """Dual-BG suppresses global illumination spikes and static blobs overlapping persons."""
    cfg = DualBGConfig(
        fast_learning_rate=0.1,
        slow_learning_rate=0.00005,
        min_static_frames=3,
        min_area_px=100,
        illumination_spike_ratio=0.25,
        illumination_adapt_frames=5,
        person_overlap_threshold=0.35,
    )
    dual_bg = DualRateBackgroundSubtractor(cfg)
    dark_bg = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(15):
        assert dual_bg.update(dark_bg, []) == []

    # Sudden room light-switch: 100% of pixels jump from 0 to 200 -> suppressed + fast-adapted
    bright_bg = np.full((240, 320, 3), 200, dtype=np.uint8)
    for _ in range(20):
        assert dual_bg.update(bright_bg, []) == []

    # Introduce a dark static package on the bright background while a YOLO person overlaps it
    scene = bright_bg.copy()
    scene[80:140, 100:160] = (20, 20, 20)
    person_det = Detection(
        track_id=1,
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox=(90.0, 40.0, 170.0, 180.0),
    )
    for _ in range(25):
        suppressed = dual_bg.update(scene, [person_det])
        assert suppressed == []

    # Once the person moves out of the overlap zone, the persistent static blob is detected
    emitted = dual_bg.update(scene, [])
    assert len(emitted) == 1
    assert emitted[0].source == "dual_bg"


def test_detector_tracker_imgsz_passthrough() -> None:
    """Verify DetectorTracker passes configured imgsz (e.g. 960) into model.track."""
    mock_model = MagicMock()
    mock_result = MagicMock()
    mock_result.boxes = None
    mock_model.track.return_value = [mock_result]

    with patch("vision_engine.luggage.detector_tracker.YOLO", return_value=mock_model):
        tracker = DetectorTracker(
            DetectorConfig(model_path="yolo26m.pt", imgsz=960, half=False, device="cpu"),
            TrackerConfig(),
        )
        tracker.track_frame(np.zeros((480, 640, 3), dtype=np.uint8))

    assert mock_model.track.call_count == 1
    _, kwargs = mock_model.track.call_args
    assert kwargs["imgsz"] == 960


