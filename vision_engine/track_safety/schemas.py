"""Pydantic v2 schemas, COCO keypoint constants, and YAML config models for Track Safety."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "Nose",
    "Left Eye",
    "Right Eye",
    "Left Ear",
    "Right Ear",
    "Left Shoulder",
    "Right Shoulder",
    "Left Elbow",
    "Right Elbow",
    "Left Wrist",
    "Right Wrist",
    "Left Hip",
    "Right Hip",
    "Left Knee",
    "Right Knee",
    "Left Ankle",
    "Right Ankle",
)

COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 5),
    (0, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

COCO_FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)

LEFT_HIP_IDX: int = 11
RIGHT_HIP_IDX: int = 12
LEFT_ANKLE_IDX: int = 15
RIGHT_ANKLE_IDX: int = 16


class AlertTier(IntEnum):
    """Confidence-tiered Path A safety escalation levels."""

    SAFE = 0
    TIER_1_CRITICAL = 1
    TIER_2_WARNING = 2


class PoseDetection(BaseModel):
    """Single tracked person detection with 17 COCO (x, y, conf) keypoints."""

    track_id: int
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, float]] = Field(min_length=17, max_length=17)


class PersonSafetySnapshot(BaseModel):
    """Per-frame state snapshot for a tracked passenger."""

    person_id: int
    bbox: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, float]] = Field(min_length=17, max_length=17)
    fall_probability: float = Field(ge=0.0, le=1.0)
    in_track_zone: bool
    track_dwell_sec: float = Field(ge=0.0)
    tier: AlertTier
    trigger_interlock: bool
    foot_points: list[tuple[float, float]]
    buffer_len: int = Field(ge=0)


class TrackIntrusionEvent(BaseModel):
    """Future-proof Path A alert schema compatible with Redis Pub/Sub & FastAPI."""

    camera_id: str
    event_type: Literal["CRITICAL_TRACK_INTERLOCK", "WARNING_TRIAGE"]
    tier: Literal[1, 2]
    trigger_interlock: bool
    person_id: int
    fall_probability: float = Field(ge=0.0, le=1.0)
    in_track_zone: bool
    bbox: list[float] = Field(min_length=4, max_length=4)
    latency_ms: float = Field(ge=0.0)
    timestamp: float


class PoseTrackerConfig(BaseModel):
    model_path: str = "weights/yolo26n-pose.pt"
    device: int | str = 0
    half: bool = True
    conf: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, gt=0)
    tracker: str = "botsort.yaml"
    persist: bool = True


class FallClassifierConfig(BaseModel):
    weights_path: str = "weights/stgcn_fallvision.pt"
    device: int | str = 0
    window_size: int = Field(default=30, ge=5)
    min_frames_for_inference: int = Field(default=15, ge=1)
    min_joint_conf: float = Field(default=0.15, ge=0.0, le=1.0)
    savgol_window: int = Field(default=7, ge=3)
    savgol_polyorder: int = Field(default=2, ge=1)


class TrackPolygonConfig(BaseModel):
    seg_model_path: str = "weights/yolo26n_railrakshak_seg.pt"
    device: int | str = 0
    half: bool = True
    conf: float = Field(default=0.35, ge=0.0, le=1.0)
    fallback_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, gt=0)
    track_class_ids: list[int] = Field(default_factory=lambda: [0])
    refresh_interval_sec: float = Field(default=60.0, gt=0.0)
    warmup_frames: int = Field(default=5, ge=1)
    protect_person_refresh: bool = True
    min_mask_area_ratio: float = Field(default=0.0015, ge=0.0, le=1.0)
    max_corridor_width_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    simplify_perimeter_ratio: float = Field(default=0.002, ge=0.0)
    simplify_epsilon_px: float = Field(default=4.0, ge=0.0)
    safety_margin_px: float = Field(default=10.0, ge=0.0)
    fill_corridor_hull: bool = True
    enable_scanline_bridging: bool = True
    enable_lower_rail_extrapolation: bool = True
    min_contour_area_px: float = Field(default=500.0, ge=0.0)
    manual_polygon_path: Optional[str] = None


class EscalationConfig(BaseModel):
    tier1_fall_prob: float = Field(default=0.85, ge=0.0, le=1.0)
    tier2_fall_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    intrusion_dwell_sec: float = Field(default=0.5, ge=0.0)
    ankle_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    alert_cooldown_sec: float = Field(default=5.0, ge=0.0)
    max_track_lost_sec: float = Field(default=3.0, ge=0.0)


class TrackVisualizerConfig(BaseModel):
    show_track_polygon: bool = True
    show_skeletons: bool = True
    show_hud: bool = True


class TrackSafetyConfig(BaseModel):
    camera_id: str = "platform_track_01"
    pose_tracker: PoseTrackerConfig = Field(default_factory=PoseTrackerConfig)
    fall_classifier: FallClassifierConfig = Field(default_factory=FallClassifierConfig)
    track_polygon: TrackPolygonConfig = Field(default_factory=TrackPolygonConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    visualizer: TrackVisualizerConfig = Field(default_factory=TrackVisualizerConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrackSafetyConfig":
        """Load and validate Track Safety pipeline configuration from YAML."""
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
