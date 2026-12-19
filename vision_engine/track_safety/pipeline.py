"""Unified Path A Deterministic Track Intrusion & Fall Detection pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vision_engine.track_safety.fall_stgcn import FallSTGCNPredictor
from vision_engine.track_safety.intrusion_engine import TrackIntrusionEngine
from vision_engine.track_safety.pose_tracker import PoseTracker
from vision_engine.track_safety.schemas import (
    PersonSafetySnapshot,
    PoseDetection,
    TrackIntrusionEvent,
    TrackSafetyConfig,
)
from vision_engine.track_safety.track_polygon import TrackPolygonManager
from vision_engine.track_safety.visualizer import TrackSafetyVisualizer


@dataclass
class TrackSafetyFrameResult:
    annotated_frame: Optional[np.ndarray]
    pose_detections: list[PoseDetection]
    snapshots: list[PersonSafetySnapshot]
    events: list[TrackIntrusionEvent]
    grab_ms: float
    pose_ms: float
    seg_ms: float
    stgcn_ms: float
    shapely_ms: float
    total_path_a_ms: float


class TrackSafetyPipeline:
    """Path A local GPU safety reflex (<500ms SLA): Pose + Cached Track Mask + ST-GCN + Shapely."""

    def __init__(
        self,
        config: TrackSafetyConfig,
        allow_uninitialized_stgcn: bool = False,
        seg_model: object | None = None,
    ) -> None:
        self.config = config
        self.pose_tracker = PoseTracker(config.pose_tracker)
        self.polygon_manager = TrackPolygonManager(config.track_polygon, seg_model=seg_model)
        self.stgcn_predictor = FallSTGCNPredictor(
            config.fall_classifier,
            allow_uninitialized=allow_uninitialized_stgcn,
        )
        self.intrusion_engine = TrackIntrusionEngine(
            fall_config=config.fall_classifier,
            escalation_config=config.escalation,
            predictor=self.stgcn_predictor,
            camera_id=config.camera_id,
        )
        self.visualizer = TrackSafetyVisualizer(
            config.visualizer,
            min_joint_conf=config.fall_classifier.min_joint_conf,
        )

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Strictly reset pose tracker, cached polygon, and escalation state between videos."""
        if camera_id is not None:
            self.config.camera_id = camera_id
        self.pose_tracker.reset_tracker()
        self.polygon_manager.reset()
        self.intrusion_engine.reset(camera_id=self.config.camera_id)

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        grab_ms: float = 0.0,
        draw: bool = True,
    ) -> TrackSafetyFrameResult:
        """Process one BGR frame strictly in Path A (zero LLMs, zero DB writes)."""
        t0 = time.perf_counter()
        frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
        pose_dets, pose_ms = self.pose_tracker.track_frame(frame)
        person_bboxes = [det.bbox for det in pose_dets]
        poly_geom, seg_ms = self.polygon_manager.maybe_refresh(
            frame,
            timestamp=timestamp,
            person_bboxes=person_bboxes,
        )
        caution_geom = self.polygon_manager.get_caution_polygon(frame_shape=frame_shape)

        snapshots, events, stgcn_ms, shapely_ms = self.intrusion_engine.update(
            detections=pose_dets,
            polygon_mgr=self.polygon_manager,
            timestamp=timestamp,
            base_latency_ms=grab_ms + pose_ms + seg_ms,
            frame_shape=frame_shape,
        )
        total_compute_ms = (time.perf_counter() - t0) * 1000.0
        total_path_a_ms = grab_ms + total_compute_ms

        annotated = None
        if draw:
            annotated = self.visualizer.draw(
                frame=frame,
                track_polygon=poly_geom,
                caution_polygon=caution_geom,
                snapshots=snapshots,
                camera_id=self.config.camera_id,
                grab_ms=grab_ms,
                pose_ms=pose_ms,
                seg_ms=seg_ms,
                stgcn_ms=stgcn_ms,
                shapely_ms=shapely_ms,
                total_path_a_ms=total_path_a_ms,
            )

        return TrackSafetyFrameResult(
            annotated_frame=annotated,
            pose_detections=pose_dets,
            snapshots=snapshots,
            events=events,
            grab_ms=grab_ms,
            pose_ms=pose_ms,
            seg_ms=seg_ms,
            stgcn_ms=stgcn_ms,
            shapely_ms=shapely_ms,
            total_path_a_ms=total_path_a_ms,
        )
