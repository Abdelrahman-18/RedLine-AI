"""End-to-end 4-stage Abandoned Luggage pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vision_engine.luggage.detector_tracker import DetectorTracker
from vision_engine.luggage.distance_estimator import DistanceEstimator
from vision_engine.luggage.dual_bg import DualRateBackgroundSubtractor
from vision_engine.luggage.schemas import (
    AbandonedLuggageEvent,
    BagTrackSnapshot,
    Detection,
    LuggagePipelineConfig,
)
from vision_engine.luggage.state_machine import LuggageStateMachine
from vision_engine.luggage.visualizer import LuggageVisualizer


@dataclass
class PipelineFrameResult:
    annotated_frame: Optional[np.ndarray]
    detections: list[Detection]
    snapshots: list[BagTrackSnapshot]
    events: list[AbandonedLuggageEvent]
    inference_ms: float
    total_ms: float


class AbandonedLuggagePipeline:
    """Orchestrates detection/tracking, optional dual-BG hybrid, 5m state machine, and overlays."""

    def __init__(self, config: LuggagePipelineConfig) -> None:
        self.config = config
        self.detector_tracker = DetectorTracker(config.detector, config.tracker)
        self.distance_estimator = DistanceEstimator.from_config(config.distance)
        self.dual_bg: Optional[DualRateBackgroundSubtractor] = (
            DualRateBackgroundSubtractor(config.dual_bg_hybrid)
            if config.dual_bg_hybrid.enable_dual_bg_hybrid
            else None
        )
        self.state_machine = LuggageStateMachine(
            config=config.state_machine,
            distance_estimator=self.distance_estimator,
            camera_id=config.camera_id,
        )
        self.visualizer = LuggageVisualizer(
            config=config.visualizer,
            abandon_threshold_sec=config.state_machine.abandon_threshold_sec,
        )

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Strictly reset tracker, optional dual-BG, and state machine between videos."""
        if camera_id is not None:
            self.config.camera_id = camera_id
        self.detector_tracker.reset_tracker()
        if self.dual_bg is not None:
            self.dual_bg.reset()
        self.state_machine.reset(camera_id=self.config.camera_id)

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        draw: bool = True,
    ) -> PipelineFrameResult:
        """Process a single BGR frame through all enabled stages."""
        t0 = time.perf_counter()
        detections, infer_ms = self.detector_tracker.track_frame(frame)

        if self.dual_bg is not None:
            hybrid_dets = self.dual_bg.update(frame, detections)
            if hybrid_dets:
                detections = detections + hybrid_dets

        snapshots, events = self.state_machine.update(detections, timestamp=timestamp)
        annotated = None
        if draw:
            annotated = self.visualizer.draw(
                frame=frame,
                detections=detections,
                snapshots=snapshots,
                camera_id=self.config.camera_id,
                inference_ms=infer_ms,
                avg_fps=self.detector_tracker.avg_fps,
                owner_proximity_radius_m=self.config.state_machine.owner_proximity_radius_m,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineFrameResult(
            annotated_frame=annotated,
            detections=detections,
            snapshots=snapshots,
            events=events,
            inference_ms=infer_ms,
            total_ms=total_ms,
        )
