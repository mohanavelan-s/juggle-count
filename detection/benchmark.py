"""Strategy comparison benchmark evaluating HSV+Contour, Motion-Gated HSV, and YOLO."""

from __future__ import annotations

import math
import time
from typing import Dict, List

from config import DetectionConfig
from detection.ball_detector import (
    BaseBallDetector,
    HSVContourBallDetector,
    MotionHSVBallDetector,
    YOLOBallDetector,
)
from tests.synthetic import SyntheticCascadeScenario
from utils.hardware import detect_hardware


def evaluate_detector(
    detector: BaseBallDetector,
    scenario: SyntheticCascadeScenario,
    num_frames: int = 120,
) -> Dict[str, float]:
    """Measure precision, recall, F1, and per-frame latency on a synthetic sequence."""
    tp = 0
    fp = 0
    fn = 0
    latencies_ms: List[float] = []

    for i in range(num_frames):
        frame, truth = scenario.generate_step(i)
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gt_points = [
            truth.ball_centers[c]
            for c, vis in truth.visible_balls.items()
            if vis
        ]
        matched_gt = set()
        for det in dets:
            best_idx = None
            best_dist = float("inf")
            for idx, gt in enumerate(gt_points):
                if idx in matched_gt:
                    continue
                d = math.hypot(det.center[0] - gt[0], det.center[1] - gt[1])
                if d <= 26.0 and d < best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx is not None:
                matched_gt.add(best_idx)
                tp += 1
            else:
                fp += 1
        fn += len(gt_points) - len(matched_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / max(1e-9, precision + recall)) if (precision + recall) > 0 else 0.0
    avg_ms = sum(latencies_ms) / max(1, len(latencies_ms))
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "avg_latency_ms": round(avg_ms, 3),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def run_detection_benchmark() -> Dict[str, Dict[str, float]]:
    """Compare ball detection strategies across clean, cluttered, and motion-blurred conditions."""
    cfg = DetectionConfig()
    hw = detect_hardware("auto")

    results: Dict[str, Dict[str, float]] = {}
    scenarios = {
        "clean_cascade": lambda: SyntheticCascadeScenario(fps=30, num_rounds=3),
        "cluttered_bg": lambda: SyntheticCascadeScenario(fps=30, num_rounds=3, add_background_clutter=True),
        "motion_blur_dim": lambda: SyntheticCascadeScenario(fps=30, num_rounds=3, motion_blur_ksize=9, brightness_scale=0.55),
    }

    for scen_name, make_scen in scenarios.items():
        detectors: List[BaseBallDetector] = [
            HSVContourBallDetector(cfg),
            MotionHSVBallDetector(cfg),
        ]
        yolo = YOLOBallDetector(cfg, device=hw.device)
        if yolo.is_ready:
            detectors.append(yolo)

        for det in detectors:
            scen = make_scen()
            metrics = evaluate_detector(det, scen, num_frames=90)
            results[f"{det.name}@{scen_name}"] = metrics

    return results


if __name__ == "__main__":
    summary = run_detection_benchmark()
    for key, stats in summary.items():
        print(f"{key:35s} -> P={stats['precision']:.3f} R={stats['recall']:.3f} F1={stats['f1']:.3f} Latency={stats['avg_latency_ms']:.2f} ms")
