"""Abandoned Luggage Detection & 5-Meter Owner-Proximity Engine."""

from vision_engine.luggage.detector_tracker import DetectorTracker
from vision_engine.luggage.distance_estimator import DistanceEstimator
from vision_engine.luggage.dual_bg import DualRateBackgroundSubtractor
from vision_engine.luggage.pipeline import AbandonedLuggagePipeline, PipelineFrameResult
from vision_engine.luggage.schemas import (
    BAG_CLASS_IDS,
    COCO_CLASS_NAMES,
    PERSON_CLASS_ID,
    AbandonedLuggageEvent,
    BagState,
    BagTrackSnapshot,
    Detection,
    DistanceConfig,
    DetectorConfig,
    DualBGConfig,
    LuggagePipelineConfig,
    StateMachineConfig,
    TrackerConfig,
    VisualizerConfig,
)
from vision_engine.luggage.state_machine import LuggageStateMachine
from vision_engine.luggage.visualizer import LuggageVisualizer

__all__ = [
    "AbandonedLuggageEvent",
    "AbandonedLuggagePipeline",
    "BAG_CLASS_IDS",
    "BagState",
    "BagTrackSnapshot",
    "COCO_CLASS_NAMES",
    "Detection",
    "DetectorConfig",
    "DetectorTracker",
    "DistanceConfig",
    "DistanceEstimator",
    "DualBGConfig",
    "DualRateBackgroundSubtractor",
    "LuggagePipelineConfig",
    "LuggageStateMachine",
    "LuggageVisualizer",
    "PERSON_CLASS_ID",
    "PipelineFrameResult",
    "StateMachineConfig",
    "TrackerConfig",
    "VisualizerConfig",
]
