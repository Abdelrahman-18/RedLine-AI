"""Unit tests for Path A Track Intrusion & Fall Detection (ST-GCN, Shapely, Tier-1/2)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vision_engine.track_safety.fall_stgcn import (
    FallSTGCN,
    FallSTGCNPredictor,
    preprocess_skeleton_window,
)
from vision_engine.track_safety.intrusion_engine import TrackIntrusionEngine
from vision_engine.track_safety.schemas import (
    AlertTier,
    EscalationConfig,
    FallClassifierConfig,
    PoseDetection,
    TrackIntrusionEvent,
    TrackPolygonConfig,
    TrackSafetyConfig,
)
from vision_engine.track_safety.track_polygon import TrackPolygonManager


def _make_standing_skeleton(cx: float, foot_y: float, height: float = 160.0, conf: float = 0.9) -> np.ndarray:
    """Create a synthetic upright 17-joint COCO skeleton."""
    sk = np.zeros((17, 3), dtype=np.float32)
    sk[:, 2] = conf
    y_head = foot_y - height
    y_sh = foot_y - height * 0.80
    y_el = foot_y - height * 0.62
    y_wr = foot_y - height * 0.48
    y_hip = foot_y - height * 0.48
    y_kn = foot_y - height * 0.24
    y_ank = foot_y

    coords = {
        0: (cx, y_head),
        1: (cx - 4, y_head - 3),
        2: (cx + 4, y_head - 3),
        3: (cx - 7, y_head),
        4: (cx + 7, y_head),
        5: (cx - 18, y_sh),
        6: (cx + 18, y_sh),
        7: (cx - 22, y_el),
        8: (cx + 22, y_el),
        9: (cx - 20, y_wr),
        10: (cx + 20, y_wr),
        11: (cx - 12, y_hip),
        12: (cx + 12, y_hip),
        13: (cx - 12, y_kn),
        14: (cx + 12, y_kn),
        15: (cx - 12, y_ank),
        16: (cx + 12, y_ank),
    }
    for j, (jx, jy) in coords.items():
        sk[j, 0] = jx
        sk[j, 1] = jy
    return sk


def _make_lying_skeleton(cx: float, ground_y: float, length: float = 155.0, conf: float = 0.9) -> np.ndarray:
    """Create a synthetic fallen/horizontal 17-joint COCO skeleton."""
    sk = np.zeros((17, 3), dtype=np.float32)
    sk[:, 2] = conf
    x0 = cx - length * 0.5
    coords = {
        0: (x0, ground_y - 14),
        1: (x0 - 3, ground_y - 16),
        2: (x0 - 3, ground_y - 12),
        3: (x0 + 3, ground_y - 17),
        4: (x0 + 3, ground_y - 11),
        5: (x0 + length * 0.18, ground_y - 18),
        6: (x0 + length * 0.18, ground_y - 6),
        7: (x0 + length * 0.32, ground_y - 22),
        8: (x0 + length * 0.32, ground_y - 4),
        9: (x0 + length * 0.44, ground_y - 18),
        10: (x0 + length * 0.44, ground_y - 2),
        11: (x0 + length * 0.52, ground_y - 16),
        12: (x0 + length * 0.52, ground_y - 6),
        13: (x0 + length * 0.76, ground_y - 14),
        14: (x0 + length * 0.76, ground_y - 5),
        15: (x0 + length, ground_y - 12),
        16: (x0 + length, ground_y - 4),
    }
    for j, (jx, jy) in coords.items():
        sk[j, 0] = jx
        sk[j, 1] = jy
    return sk


def test_aspect_preserving_norm_savgol_and_vel_zeroing() -> None:
    """Verify isotropic scale preserves aspect flip & fall dy, and zeros low-conf velocity."""
    stand = _make_standing_skeleton(300.0, 380.0, height=160.0)
    lie = _make_lying_skeleton(320.0, 380.0, length=155.0)

    seq = np.zeros((30, 17, 3), dtype=np.float32)
    for t in range(30):
        alpha = float(np.clip((t - 8) / 12.0, 0.0, 1.0))
        seq[t] = (1.0 - alpha) * stand + alpha * lie

    # Inject a noisy occluded wrist jump on frames 12..14 with low confidence (< 0.15)
    seq[12:15, 9, 0] = 999.0
    seq[12:15, 9, 1] = 999.0
    seq[12:15, 9, 2] = 0.05

    feat = preprocess_skeleton_window(seq, target_len=30, min_joint_conf=0.15)
    assert feat.shape == (5, 30, 17)
    assert feat.dtype == np.float32

    # 1. Body aspect ratio collapses from tall (frame 0) to wide (frame 29) -> not squashed!
    x0, y0 = feat[0, 0], feat[1, 0]
    x29, y29 = feat[0, 29], feat[1, 29]
    aspect_start = (x0.max() - x0.min()) / max(float(y0.max() - y0.min()), 1e-4)
    aspect_end = (x29.max() - x29.min()) / max(float(y29.max() - y29.min()), 1e-4)
    assert aspect_start < 0.6
    assert aspect_end > 2.5

    # 2. Downward fall velocity dy on Nose (0) during fall (t=10..19) is positive
    mean_nose_dy = float(np.mean(feat[3, 10:20, 0]))
    assert mean_nose_dy > 0.01

    # 3. Low-confidence joint 9 has dx == 0 and dy == 0 at occluded frames & entry boundary
    assert np.all(feat[2, 12:16, 9] == 0.0)
    assert np.all(feat[3, 12:16, 9] == 0.0)


def test_stgcn_forward_shape_and_latency() -> None:
    """Verify FallSTGCN forward shape and sub-10ms inference on GPU/CPU."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = FallSTGCN(in_channels=5).to(device)
    model.eval()

    x = torch.randn(4, 5, 30, 17, device=device)
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()

    weights_path = Path("weights/stgcn_fallvision.pt")
    if weights_path.exists():
        pred = FallSTGCNPredictor(FallClassifierConfig(weights_path=str(weights_path)))
        raw_win = np.stack([_make_standing_skeleton(300.0, 380.0) for _ in range(30)], axis=0)
        # Warmup
        pred.predict_batch([raw_win])
        probs, lat_ms = pred.predict_batch([raw_win, raw_win, raw_win, raw_win])
        assert len(probs) == 4
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert lat_ms < 15.0


def test_track_polygon_filter_buffer_60s_cache_and_manual_override(tmp_path: Path) -> None:
    """Verify track-only mask filter, safety_margin_px buffer, 60s caching, and manual JSON."""
    mask_track = np.zeros((480, 640), dtype=np.float32)
    mask_track[200:400, 100:300] = 1.0
    mask_obstacle = np.zeros((480, 640), dtype=np.float32)
    mask_obstacle[100:200, 400:500] = 1.0

    mock_seg = MagicMock()
    mock_result = SimpleNamespace(
        boxes=SimpleNamespace(cls=torch.tensor([0, 1])),  # class 0=track, class 1=non-track
        masks=SimpleNamespace(data=torch.from_numpy(np.stack([mask_track, mask_obstacle], axis=0))),
    )
    mock_seg.predict.return_value = [mock_result]

    cfg = TrackPolygonConfig(
        track_class_ids=[0],
        refresh_interval_sec=60.0,
        simplify_epsilon_px=2.0,
        safety_margin_px=10.0,
        min_contour_area_px=200.0,
    )
    mgr = TrackPolygonManager(cfg, seg_model=mock_seg)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # t=0: triggers initial segmentation
    geom, seg_ms = mgr.get_polygon(frame, timestamp=0.0)
    assert geom is not None
    assert seg_ms >= 0.0
    assert mgr.refresh_count == 1

    # Class 0 inside & inside +10px safety buffer -> True; outside -> False; Class 1 ignored -> False
    assert mgr.intersects_point(200.0, 300.0) is True
    assert mgr.intersects_point(200.0, 408.0) is True
    assert mgr.intersects_point(200.0, 420.0) is False
    assert mgr.intersects_point(450.0, 150.0) is False

    # t=30 (< 60s): cached without calling seg model again
    _, seg_ms_cached = mgr.get_polygon(frame, timestamp=30.0)
    assert seg_ms_cached == 0.0
    assert mgr.refresh_count == 1

    # t=61 (>= 60s): triggers refresh
    _, _ = mgr.get_polygon(frame, timestamp=61.0)
    assert mgr.refresh_count == 2

    # Manual JSON override works with zero seg model calls
    json_path = tmp_path / "manual_poly.json"
    json_path.write_text(
        json.dumps({"polygon": [[50, 50], [150, 50], [150, 150], [50, 150]], "safety_margin_px": 5.0}),
        encoding="utf-8",
    )
    manual_mgr = TrackPolygonManager(
        TrackPolygonConfig(manual_polygon_path=str(json_path)),
    )
    manual_mgr.get_polygon(frame, timestamp=0.0)
    assert manual_mgr.intersects_point(100.0, 100.0) is True
    assert manual_mgr.intersects_point(153.0, 100.0) is True  # inside +5px margin
    assert manual_mgr.intersects_point(250.0, 250.0) is False

    # Parallel steel rails (x=100..115 and x=240..255) bridge the sleeper gap between them
    rail_left = np.zeros((480, 640), dtype=np.float32)
    rail_left[150:420, 100:115] = 1.0
    rail_right = np.zeros((480, 640), dtype=np.float32)
    rail_right[150:420, 240:255] = 1.0
    mock_rails = MagicMock()
    mock_rails.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(cls=torch.tensor([0, 0])),
            masks=SimpleNamespace(data=torch.from_numpy(np.stack([rail_left, rail_right], axis=0))),
        )
    ]
    corridor_mgr = TrackPolygonManager(
        TrackPolygonConfig(
            track_class_ids=[0],
            fill_corridor_hull=True,
            safety_margin_px=10.0,
            min_contour_area_px=200.0,
        ),
        seg_model=mock_rails,
    )
    corridor_mgr.get_polygon(frame, timestamp=0.0)
    assert corridor_mgr.intersects_point(180.0, 300.0) is True


def test_intrusion_engine_tier1_tier2_safe_and_ankle_fallback(tmp_path: Path) -> None:
    """Verify Tier-1 interlock, Tier-2 warning triage, safe posture, and ankle fallback."""
    poly_path = tmp_path / "track.json"
    poly_path.write_text(
        json.dumps({"polygon": [[100, 300], [300, 300], [300, 450], [100, 450]], "safety_margin_px": 0.0}),
        encoding="utf-8",
    )
    poly_mgr = TrackPolygonManager(TrackPolygonConfig(manual_polygon_path=str(poly_path)))

    mock_pred = MagicMock()
    fall_cfg = FallClassifierConfig(window_size=15, min_frames_for_inference=5)
    esc_cfg = EscalationConfig(
        tier1_fall_prob=0.85,
        tier2_fall_prob=0.55,
        intrusion_dwell_sec=0.5,
        ankle_conf_threshold=0.25,
        alert_cooldown_sec=5.0,
    )
    engine = TrackIntrusionEngine(fall_cfg, esc_cfg, predictor=mock_pred, camera_id="cam_t1")

    def _det(pid: int, cx: float, foot_y: float, ankle_conf: float = 0.9) -> PoseDetection:
        sk = _make_standing_skeleton(cx, foot_y, conf=0.9)
        sk[15, 2] = ankle_conf
        sk[16, 2] = ankle_conf
        kps = [(float(sk[j, 0]), float(sk[j, 1]), float(sk[j, 2])) for j in range(17)]
        return PoseDetection(
            track_id=pid,
            confidence=0.9,
            bbox=(cx - 25.0, foot_y - 160.0, cx + 25.0, foot_y),
            keypoints=kps,
        )

    # 1. Warm up 4 frames (below min_frames=5) outside track -> SAFE
    mock_pred.predict_batch.return_value = ([0.10], 1.0)
    for t in [0.0, 0.1, 0.2, 0.3]:
        snaps, events, _, _ = engine.update([_det(1, 50.0, 200.0)], poly_mgr, timestamp=t)
        assert snaps[0].tier == AlertTier.SAFE
        assert events == []

    # 2. Safe bending outside track (P=0.35 < 0.55) -> SAFE
    mock_pred.predict_batch.return_value = ([0.35], 1.0)
    snaps, events, _, _ = engine.update([_det(1, 50.0, 200.0)], poly_mgr, timestamp=0.4)
    assert snaps[0].tier == AlertTier.SAFE
    assert snaps[0].trigger_interlock is False
    assert events == []

    # 3. Tier-2 warning (0.55 <= P=0.72 < 0.85) -> WARNING_TRIAGE, trigger_interlock=False
    mock_pred.predict_batch.return_value = ([0.72], 1.0)
    snaps, events, _, _ = engine.update([_det(1, 50.0, 200.0)], poly_mgr, timestamp=0.5)
    assert snaps[0].tier == AlertTier.TIER_2_WARNING
    assert snaps[0].trigger_interlock is False
    assert len(events) == 1
    assert events[0].tier == 2
    assert events[0].event_type == "WARNING_TRIAGE"

    # 4. Immediate escalation to Tier-1 when entering track with P=0.92 >= 0.85
    mock_pred.predict_batch.return_value = ([0.92], 1.0)
    snaps, events, _, _ = engine.update([_det(1, 200.0, 380.0)], poly_mgr, timestamp=0.6)
    assert snaps[0].in_track_zone is True
    assert snaps[0].tier == AlertTier.TIER_1_CRITICAL
    assert snaps[0].trigger_interlock is True
    assert len(events) == 1
    assert events[0].tier == 1
    assert events[0].event_type == "CRITICAL_TRACK_INTERLOCK"
    assert events[0].trigger_interlock is True

    # 5. Low-confidence ankles (< 0.25) fall back to bbox bottom-center and trigger Tier-1 dwell >= 0.5s
    mock_pred.predict_batch.return_value = ([0.10], 1.0)
    for t in [1.0, 1.1, 1.2, 1.3, 1.4]:
        snaps, events, _, _ = engine.update([_det(2, 200.0, 380.0, ankle_conf=0.05)], poly_mgr, timestamp=t)
    assert snaps[-1].foot_points == [(200.0, 380.0)]
    assert snaps[-1].in_track_zone is True
    assert snaps[-1].tier == AlertTier.SAFE  # dwell = 0.4s < 0.5s

    snaps, events, _, _ = engine.update([_det(2, 200.0, 380.0, ankle_conf=0.05)], poly_mgr, timestamp=1.6)
    assert snaps[-1].track_dwell_sec >= 0.5
    assert snaps[-1].tier == AlertTier.TIER_1_CRITICAL
    assert len(events) == 1 and events[0].person_id == 2


def test_track_safety_config_and_event_schema() -> None:
    """Verify track_safety_config.yaml loads cleanly and TrackIntrusionEvent serializes."""
    cfg = TrackSafetyConfig.from_yaml("configs/track_safety_config.yaml")
    assert cfg.fall_classifier.window_size == 30
    assert cfg.track_polygon.track_class_ids == [0]
    assert cfg.track_polygon.refresh_interval_sec == pytest.approx(60.0)
    assert cfg.track_polygon.safety_margin_px == pytest.approx(10.0)

    ev = TrackIntrusionEvent(
        camera_id="platform_track_01",
        event_type="CRITICAL_TRACK_INTERLOCK",
        tier=1,
        trigger_interlock=True,
        person_id=7,
        fall_probability=0.94,
        in_track_zone=True,
        bbox=[120.0, 210.0, 240.0, 390.0],
        latency_ms=18.5,
        timestamp=12.4,
    )
    parsed = json.loads(ev.model_dump_json())
    assert parsed["tier"] == 1
    assert parsed["trigger_interlock"] is True
    assert parsed["event_type"] == "CRITICAL_TRACK_INTERLOCK"


def test_track_polygon_filters_stray_upper_and_low_conf_fragments() -> None:
    """Verify low-conf, tiny, and disconnected upper-frame noise blobs never balloon the polygon."""
    h, w = 480, 640
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    rail_main = np.zeros((h, w), dtype=np.float32)
    cv_pts_l = np.array([[220, 460], [240, 460], [310, 180], [295, 180]], dtype=np.int32)
    cv_pts_r = np.array([[380, 460], [400, 460], [345, 180], [330, 180]], dtype=np.int32)
    import cv2

    cv2.fillPoly(rail_main, [cv_pts_l, cv_pts_r], 1.0)

    # Disconnected upper-left pole/roof fragment (even if high confidence) + tiny speck
    upper_noise = np.zeros((h, w), dtype=np.float32)
    upper_noise[20:110, 30:100] = 1.0
    tiny_speck = np.zeros((h, w), dtype=np.float32)
    tiny_speck[300:312, 50:62] = 1.0  # 144 px < 0.15% of 307200 (460.8 px)

    # Low-conf stray sky blob (< 0.35)
    low_conf_sky = np.zeros((h, w), dtype=np.float32)
    low_conf_sky[15:140, 500:590] = 1.0

    mock_seg = MagicMock()
    mock_seg.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(
                cls=torch.tensor([0, 0, 0, 0]),
                conf=torch.tensor([0.65, 0.85, 0.90, 0.27]),
            ),
            masks=SimpleNamespace(
                data=torch.from_numpy(np.stack([rail_main, upper_noise, tiny_speck, low_conf_sky], axis=0)),
            ),
        )
    ]

    cfg = TrackPolygonConfig(
        conf=0.35,
        fallback_conf=0.25,
        min_mask_area_ratio=0.0015,
        min_contour_area_px=200.0,
        warmup_frames=1,
    )
    mgr = TrackPolygonManager(cfg, seg_model=mock_seg)
    geom, _ = mgr.maybe_refresh(frame, timestamp=0.0, person_bboxes=[])

    assert geom is not None
    assert mgr.intersects_point(315.0, 350.0) is True
    assert mgr.intersects_point(60.0, 60.0) is False
    assert mgr.intersects_point(56.0, 306.0) is False
    assert mgr.intersects_point(540.0, 70.0) is False


def test_track_polygon_scanline_bridging_and_lower_rail_extrapolation() -> None:
    """Verify curve-safe horizontal scanline bridging and occluded lower-rail extrapolation."""
    import cv2

    h, w = 480, 640
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Curved track sweeping right at top & bottom while bending left in the middle -> concave C-shape
    curve_mask = np.zeros((h, w), dtype=np.float32)
    ys = np.arange(140, 440)
    center_x = 340.0 - 110.0 * np.sin(np.pi * (ys - 140.0) / 300.0)
    left_pts = np.stack([center_x - 45.0, ys], axis=1).astype(np.int32)
    right_pts = np.stack([center_x + 45.0, ys], axis=1).astype(np.int32)
    for idx in range(len(ys) - 1):
        cv2.line(curve_mask, tuple(left_pts[idx]), tuple(left_pts[idx + 1]), 1.0, thickness=8)
        cv2.line(curve_mask, tuple(right_pts[idx]), tuple(right_pts[idx + 1]), 1.0, thickness=8)

    mock_curve = MagicMock()
    mock_curve.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.80])),
            masks=SimpleNamespace(data=torch.from_numpy(curve_mask[None, ...])),
        )
    ]
    mgr_curve = TrackPolygonManager(
        TrackPolygonConfig(warmup_frames=1, safety_margin_px=8.0, min_contour_area_px=200.0),
        seg_model=mock_curve,
    )
    mgr_curve.maybe_refresh(frame, timestamp=0.0)
    # Inside curved track bed at mid-height (center_x ~ 230) -> True
    assert mgr_curve.intersects_point(230.0, 290.0) is True
    # Inside concave chord (x=340, y=290) that global convex_hull would falsely fill -> False!
    assert mgr_curve.intersects_point(340.0, 290.0) is False

    # Occluded lower-left rail below y=300 while right rail extends to y=430
    occ_mask = np.zeros((h, w), dtype=np.float32)
    occ_mask[160:300, 120:136] = 1.0   # left rail stops early at y=300
    occ_mask[160:430, 260:276] = 1.0   # right rail visible down to y=430
    mock_occ = MagicMock()
    mock_occ.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.75])),
            masks=SimpleNamespace(data=torch.from_numpy(occ_mask[None, ...])),
        )
    ]
    mgr_occ = TrackPolygonManager(
        TrackPolygonConfig(
            warmup_frames=1,
            enable_lower_rail_extrapolation=True,
            safety_margin_px=5.0,
            min_contour_area_px=200.0,
        ),
        seg_model=mock_occ,
    )
    mgr_occ.maybe_refresh(frame, timestamp=0.0)
    assert mgr_occ.intersects_point(190.0, 390.0) is True
    assert mgr_occ.intersects_point(140.0, 390.0) is True


def test_track_polygon_person_protected_refresh_and_warmup() -> None:
    """Verify person-protected refresh guard blocks overwrites and startup warmup unions frames."""
    h, w = 480, 640
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    full_rail = np.zeros((h, w), dtype=np.float32)
    full_rail[160:420, 180:320] = 1.0
    empty_rail = np.zeros((h, w), dtype=np.float32)

    mock_seg = MagicMock()
    mock_seg.predict.side_effect = [
        [SimpleNamespace(boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.8])), masks=SimpleNamespace(data=torch.from_numpy(full_rail[None, ...])))],
        [SimpleNamespace(boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.8])), masks=SimpleNamespace(data=torch.from_numpy(empty_rail[None, ...])))],
    ]
    cfg = TrackPolygonConfig(
        refresh_interval_sec=60.0,
        warmup_frames=1,
        protect_person_refresh=True,
        min_contour_area_px=200.0,
    )
    mgr = TrackPolygonManager(cfg, seg_model=mock_seg)

    # t=0: initializes polygon
    geom0, _ = mgr.maybe_refresh(frame, timestamp=0.0, person_bboxes=[])
    assert geom0 is not None
    assert mgr.refresh_count == 1
    assert mgr.intersects_point(250.0, 300.0) is True

    # t=61: person intersects cached polygon -> refresh must be blocked/deferred (zero seg calls)
    geom_blocked, seg_ms_blocked = mgr.maybe_refresh(
        frame,
        timestamp=61.0,
        person_bboxes=[(220.0, 200.0, 280.0, 360.0)],
    )
    assert seg_ms_blocked == 0.0
    assert mgr.blocked_refresh_count == 1
    assert mgr.refresh_count == 1
    assert geom_blocked is not None and mgr.intersects_point(250.0, 300.0) is True

    # t=62: person has left the track -> deferred refresh executes
    _, _ = mgr.maybe_refresh(frame, timestamp=62.0, person_bboxes=[(10.0, 10.0, 50.0, 120.0)])
    assert mgr.refresh_count == 2

    # Startup multi-frame warmup unions partial detections at t=0.0 and t=0.033
    left_only = np.zeros((h, w), dtype=np.float32)
    left_only[160:420, 150:170] = 1.0
    right_only = np.zeros((h, w), dtype=np.float32)
    right_only[160:420, 290:310] = 1.0
    mock_warmup = MagicMock()
    mock_warmup.predict.side_effect = [
        [SimpleNamespace(boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.8])), masks=SimpleNamespace(data=torch.from_numpy(left_only[None, ...])))],
        [SimpleNamespace(boxes=SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.8])), masks=SimpleNamespace(data=torch.from_numpy(right_only[None, ...])))],
    ]
    mgr_warm = TrackPolygonManager(
        TrackPolygonConfig(warmup_frames=2, refresh_interval_sec=60.0, min_contour_area_px=200.0),
        seg_model=mock_warmup,
    )
    mgr_warm.maybe_refresh(frame, timestamp=0.0)
    assert mgr_warm.intersects_point(230.0, 300.0) is False
    mgr_warm.maybe_refresh(frame, timestamp=0.033)
    assert mgr_warm.refresh_count == 2
    assert mgr_warm.intersects_point(230.0, 300.0) is True
