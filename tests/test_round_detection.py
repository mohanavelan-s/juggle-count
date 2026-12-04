"""Tests for round detection state machine and all counting invariants across 10 scenarios."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from config import AppConfig
from counting.round_detector import RoundDetectorPipeline
from counting.state_machine import RoundState
from detection.hand_detector import HandDetection, HandDetector
from tests.synthetic import SyntheticCascadeScenario


class _ScenarioHandProxy(HandDetector):
    def __init__(self, cfg, scenario: SyntheticCascadeScenario) -> None:
        self.config = cfg
        self._scenario = scenario
        self._landmarker = None
        self._backend = "mock"
        self._last_hands = {}
        self._missed_counts = {"left": 0, "right": 0}

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> Dict[str, HandDetection]:
        return self._scenario.current_hands()


def _run_scenario(scenario: SyntheticCascadeScenario, duration_sec: float, cfg: Optional[AppConfig] = None) -> Tuple[int, RoundDetectorPipeline]:
    app_cfg = cfg or AppConfig()
    app_cfg.detection.strategy = "motion_hsv"
    app_cfg.counting.reference_color_preference = "red"
    pipeline = RoundDetectorPipeline(app_cfg, hand_detector=_ScenarioHandProxy(app_cfg.detection, scenario))

    total_frames = int(round(duration_sec * scenario.fps))
    for i in range(total_frames):
        frame, truth = scenario.generate_step(i)
        pipeline.process_frame(frame, timestamp=truth.timestamp)

    count = pipeline.state_machine.round_count
    pipeline.close()
    return count, pipeline


def test_three_ball_cascade_counts_exact_rounds() -> None:
    # 3 complete rounds (warmup 0.2s + 3 * 1.16s = 3.68s)
    scen = SyntheticCascadeScenario(fps=30, num_rounds=3)
    total_time = scen.warmup_dur + 3 * scen.round_period + 0.15
    count, pipeline = _run_scenario(scen, total_time)
    assert count == 3
    assert len(pipeline.metrics.round_records) == 3


def test_stationary_balls_never_increment() -> None:
    scen = SyntheticCascadeScenario(fps=30, stationary_only=True)
    count, pipeline = _run_scenario(scen, 3.0)
    assert count == 0
    assert pipeline.state_machine.state == RoundState.REFERENCE_BALL_IDENTIFIED


def test_opposite_hand_catch_does_not_increment() -> None:
    scen = SyntheticCascadeScenario(fps=30, incomplete_half_round_only=True)
    count, pipeline = _run_scenario(scen, 1.5)
    assert count == 0
    assert pipeline.state_machine.state == RoundState.OPPOSITE_HAND_CATCH_CONFIRMED


def test_different_speeds_count_accurately() -> None:
    for speed in (0.75, 1.35):
        scen = SyntheticCascadeScenario(fps=30, num_rounds=2, speed_multiplier=speed)
        total_time = scen.warmup_dur + 2 * scen.round_period + 0.15
        count, _ = _run_scenario(scen, total_time)
        assert count == 2, f"Expected 2 rounds at speed={speed}, got {count}"


def test_temporary_occlusion_and_overlapping_balls() -> None:
    scen = SyntheticCascadeScenario(
        fps=30,
        num_rounds=2,
        force_crossing_overlap=True,
        occlusion_window=(0.35, 0.52),  # 5 frames occluded mid-air
    )
    total_time = scen.warmup_dur + 2 * scen.round_period + 0.15
    count, _ = _run_scenario(scen, total_time)
    assert count == 2


def test_prolonged_tracking_loss_pauses_without_false_positive() -> None:
    # Ball vanishes for 0.8s during first throw -> must pause/reset, not invent a round
    scen = SyntheticCascadeScenario(
        fps=30,
        num_rounds=2,
        incomplete_half_round_only=True,
        drop_tracking_window=(0.35, 1.15),
    )
    count, pipeline = _run_scenario(scen, 2.0)
    assert count == 0
    assert pipeline.state_machine.state in (RoundState.IDLE, RoundState.REFERENCE_BALL_IDENTIFIED)


def test_hand_detection_failure_pauses_without_false_positive() -> None:
    # Hands vanish right before expected return catch -> must pause/reset, never count
    scen = SyntheticCascadeScenario(
        fps=30,
        num_rounds=1,
        hide_hands_window=(0.85, 1.65),
    )
    count, _ = _run_scenario(scen, 1.8)
    assert count == 0
