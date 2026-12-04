"""End-to-end computer vision pipeline coordinator for ball detection, hand detection, tracking, and round counting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import AppConfig
from counting.state_machine import RoundDetectionStateMachine, StateSnapshot
from detection.ball_detector import BallDetection, HybridBallDetector, RejectedCandidate
from detection.hand_detector import HandDetection, HandDetector
from detection.roi import StationaryBackgroundSuppressor
from tracking.ball_tracker import BallTracker, TrackedBall
from tracking.trajectory import BallTrajectoryState, TrajectoryAnalyzer
from utils.hardware import HardwareProfile, detect_hardware
from utils.metrics import RoundRecord, SessionMetrics


@dataclass
class PipelineOutput:
    """Complete per-frame output produced by RoundDetectorPipeline."""

    detections: List[BallDetection]
    rejected_candidates: List[RejectedCandidate]
    tracks: List[TrackedBall]
    hands: Dict[str, HandDetection]
    trajectories: Dict[int, BallTrajectoryState]
    state_snapshot: StateSnapshot
    new_round: Optional[RoundRecord]
    latency_ms: float
    timestamp: float
    active_roi: Tuple[int, int, int, int] = (0, 0, 0, 0)


class RoundDetectorPipeline:
    """Coordinates independent hand/ball detection, tracking, trajectory analysis, and round counting."""

    def __init__(
        self,
        config: AppConfig,
        hardware: Optional[HardwareProfile] = None,
        hand_detector: Optional[HandDetector] = None,
        auto_warmup: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.hardware = hardware or detect_hardware(config.device_preference)
        self.ball_detector = HybridBallDetector(config.detection, device=self.hardware.device, auto_warmup=auto_warmup)
        self.hand_detector = hand_detector or HandDetector(config.detection)
        self.bg_suppressor = StationaryBackgroundSuppressor(config.detection)
        self.tracker = BallTracker(config.tracking)
        self.trajectory_analyzer = TrajectoryAnalyzer(config.tracking)
        self.state_machine = RoundDetectionStateMachine(config.counting)
        self.metrics = SessionMetrics(device_label=self.hardware.backend_label)
        self._last_confirmed_centers: List[tuple[float, float]] = []
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=2, thread_name_prefix="jc-detect")

    def warmup(self, frame_shape: Tuple[int, int, int] = (720, 1280, 3)) -> float:
        """Warm up the active ball and hand detectors before streaming frames."""
        t0 = time.perf_counter()
        self.ball_detector.warmup(frame_shape)
        return (time.perf_counter() - t0) * 1000.0

    def reset(self, keep_metrics_session: bool = False) -> None:
        self.ball_detector.reset()
        self.hand_detector.reset()
        self.bg_suppressor.reset()
        self.tracker.reset()
        self.trajectory_analyzer.reset()
        self.state_machine.reset()
        self._last_confirmed_centers.clear()
        if not keep_metrics_session:
            self.metrics.reset()

    def close(self) -> None:
        self.hand_detector.close()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> PipelineOutput:
        """Process a single BGR video frame and return tracking + round counting results."""
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else t0

        # Run independent GPU/learned ball detection and CPU MediaPipe hand+pose detection concurrently.
        known = list(self._last_confirmed_centers)
        if self._executor is not None:
            f_balls = self._executor.submit(self.ball_detector.detect_with_debug, frame, known_centers=known)
            f_hands = self._executor.submit(self.hand_detector.detect, frame, timestamp_sec=ts)
            det_result = f_balls.result()
            hands = f_hands.result()
        else:
            det_result = self.ball_detector.detect_with_debug(frame, known_centers=known)
            hands = self.hand_detector.detect(frame, timestamp_sec=ts)

        det_result, active_roi = self.bg_suppressor.filter_detections(
            frame,
            det_result,
            hands=hands,
            known_centers=known,
        )
        detections = det_result.accepted

        tracks = self.tracker.update(detections, timestamp=ts, hands=hands)
        self._last_confirmed_centers = [t.center for t in tracks if t.is_confirmed and not t.is_predicted]

        trajectories = self.trajectory_analyzer.update(
            tracks=tracks,
            hands=hands,
            timestamp=ts,
            hand_margin_px=self.config.counting.hand_proximity_margin_px,
        )
        state_snapshot, round_record = self.state_machine.update(
            tracks=tracks,
            trajectories=trajectories,
            hands=hands,
            timestamp=ts,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        confirmed_count = sum(1 for t in tracks if t.is_confirmed)
        self.metrics.record_frame(
            latency_ms=latency_ms,
            tracked_balls=confirmed_count,
            confidence=state_snapshot.confidence,
            state_name=state_snapshot.state.value,
            interruption_delta=self.tracker.interruptions_last_step,
        )
        if round_record is not None:
            self.metrics.record_round(round_record)

        return PipelineOutput(
            detections=detections,
            rejected_candidates=det_result.rejected,
            tracks=tracks,
            hands=hands,
            trajectories=trajectories,
            state_snapshot=state_snapshot,
            new_round=round_record,
            latency_ms=latency_ms,
            timestamp=ts,
            active_roi=active_roi,
        )
