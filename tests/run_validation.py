"""Quantitative validation & performance suite across all 10 required test scenarios."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np

from config import AppConfig
from counting.round_detector import RoundDetectorPipeline
from detection.benchmark import run_detection_benchmark
from detection.hand_detector import HandDetection, HandDetector
from tests.synthetic import SyntheticCascadeScenario
from utils.camera import AsyncVideoSource
from utils.hardware import detect_hardware


class _ValHandProxy(HandDetector):
    def __init__(self, cfg, scenario: SyntheticCascadeScenario) -> None:
        self.config = cfg
        self._scenario = scenario
        self._landmarker = None
        self._backend = "mock"
        self._last_hands = {}
        self._missed_counts = {"left": 0, "right": 0}

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> Dict[str, HandDetection]:
        return self._scenario.current_hands()


def run_all_validations() -> Dict[str, object]:
    hw = detect_hardware("auto")
    detection_bench = run_detection_benchmark()

    scenarios = [
        ("1_three_ball_cascade_5rounds", SyntheticCascadeScenario(fps=30, num_rounds=5), 5, None),
        ("2_stationary_balls", SyntheticCascadeScenario(fps=30, stationary_only=True), 0, 3.0),
        ("3_slow_and_fast_speeds", SyntheticCascadeScenario(fps=30, num_rounds=3, speed_multiplier=1.35), 3, None),
        ("4_overlapping_crossing_balls", SyntheticCascadeScenario(fps=30, num_rounds=3, force_crossing_overlap=True), 3, None),
        ("5_temporary_ball_occlusion", SyntheticCascadeScenario(fps=30, num_rounds=3, occlusion_window=(0.35, 0.52)), 3, None),
        ("6_motion_blur", SyntheticCascadeScenario(fps=30, num_rounds=3, motion_blur_ksize=9), 3, None),
        ("7_low_lighting", SyntheticCascadeScenario(fps=30, num_rounds=3, brightness_scale=0.52), 3, None),
        ("8_prolonged_tracking_loss", SyntheticCascadeScenario(fps=30, incomplete_half_round_only=True, drop_tracking_window=(0.35, 1.15)), 0, 2.0),
        ("9_hand_detection_failure", SyntheticCascadeScenario(fps=30, num_rounds=1, hide_hands_window=(0.85, 1.65)), 0, 1.8),
        ("10_incomplete_half_round", SyntheticCascadeScenario(fps=30, incomplete_half_round_only=True), 0, 1.5),
    ]

    tp_events = 0
    fp_events = 0
    fn_events = 0
    tn_scenarios = 0
    scenario_results: List[Dict[str, object]] = []
    all_latencies: List[float] = []

    for name, scen, expected_rounds, fixed_dur in scenarios:
        cfg = AppConfig()
        cfg.detection.strategy = "motion_hsv"
        cfg.counting.reference_color_preference = "red"
        pipeline = RoundDetectorPipeline(cfg, hardware=hw, hand_detector=_ValHandProxy(cfg.detection, scen))

        dur = fixed_dur if fixed_dur is not None else (scen.warmup_dur + expected_rounds * scen.round_period + 0.15)
        n_frames = int(round(dur * scen.fps))
        t_start = time.perf_counter()
        for i in range(n_frames):
            frame, truth = scen.generate_step(i)
            out = pipeline.process_frame(frame, timestamp=truth.timestamp)
            all_latencies.append(out.latency_ms)
        wall_sec = time.perf_counter() - t_start
        observed = pipeline.state_machine.round_count
        avg_lat = pipeline.metrics.overall_avg_latency_ms
        pipeline.close()

        if expected_rounds == 0:
            if observed == 0:
                tn_scenarios += 1
            else:
                fp_events += observed
        else:
            tp = min(expected_rounds, observed)
            fp = max(0, observed - expected_rounds)
            fn = max(0, expected_rounds - observed)
            tp_events += tp
            fp_events += fp
            fn_events += fn

        scenario_results.append(
            {
                "scenario": name,
                "expected_rounds": expected_rounds,
                "observed_rounds": observed,
                "passed": observed == expected_rounds,
                "avg_latency_ms": round(avg_lat, 2),
                "throughput_fps": round(n_frames / max(1e-6, wall_sec), 1),
            }
        )

    # Check webcam disconnection resilience separately
    from config import CameraConfig

    bad_cam = AsyncVideoSource(CameraConfig(camera_index=99), source_mode="webcam")
    cam_opened = bad_cam.start()
    cam_status = bad_cam.status
    bad_cam.stop()
    scenario_results.append(
        {
            "scenario": "11_webcam_disconnection",
            "expected_rounds": 0,
            "observed_rounds": 0,
            "passed": (not cam_opened) and cam_status == "disconnected",
            "avg_latency_ms": 0.0,
            "throughput_fps": 0.0,
        }
    )

    precision = tp_events / max(1, tp_events + fp_events)
    recall = tp_events / max(1, tp_events + fn_events)
    miss_rate = fn_events / max(1, tp_events + fn_events)
    neg_scenarios = sum(1 for _, _, exp, _ in scenarios if exp == 0)
    fpr = fp_events / max(1, neg_scenarios + tp_events)

    report = {
        "hardware": hw.backend_label,
        "summary": {
            "total_expected_positive_rounds": tp_events + fn_events,
            "true_positives": tp_events,
            "false_positives": fp_events,
            "false_negatives": fn_events,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "false_positive_rate": round(fpr, 4),
            "missed_event_rate": round(miss_rate, 4),
            "overall_avg_frame_latency_ms": round(sum(all_latencies) / max(1, len(all_latencies)), 2),
        },
        "scenarios": scenario_results,
        "detector_benchmark": detection_bench,
    }
    return report


if __name__ == "__main__":
    rep = run_all_validations()
    out_path = Path(__file__).resolve().parent.parent / "exports" / "validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["summary"], indent=2))
    for s in rep["scenarios"]:
        print(f"  [{'PASS' if s['passed'] else 'FAIL'}] {s['scenario']}: exp={s['expected_rounds']} obs={s['observed_rounds']} ({s['avg_latency_ms']} ms/frame, {s['throughput_fps']} FPS)")
