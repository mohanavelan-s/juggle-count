"""Tests for ball detection strategies, motion gating, blur, lighting, and hand detection."""

from __future__ import annotations

import numpy as np

from config import DetectionConfig
from detection.ball_detector import HSVContourBallDetector, HybridBallDetector, MotionHSVBallDetector
from detection.hand_detector import HandDetector
from tests.synthetic import SyntheticCascadeScenario


def test_hsv_and_motion_detection_on_clean_cascade() -> None:
    cfg = DetectionConfig(strategy="motion_hsv")
    scen = SyntheticCascadeScenario(fps=30, num_rounds=2)
    det = HybridBallDetector(cfg, device="cpu")

    detected_counts = []
    for i in range(60):
        frame, _ = scen.generate_step(i)
        dets = det.detect(frame)
        if i >= 6:
            detected_counts.append(len(dets))

    assert sum(detected_counts) / len(detected_counts) >= 2.6


def test_motion_hsv_rejects_static_background_clutter() -> None:
    cfg = DetectionConfig(strategy="motion_hsv")
    scen = SyntheticCascadeScenario(fps=30, num_rounds=2, add_background_clutter=True)
    hsv_only = HSVContourBallDetector(cfg)
    motion_hsv = MotionHSVBallDetector(cfg)

    # Warm up motion background model over 15 frames
    frame = None
    for i in range(25):
        frame, _ = scen.generate_step(i)
        motion_hsv.detect(frame)

    assert frame is not None
    dets_hsv = hsv_only.detect(frame)
    dets_motion = motion_hsv.detect(frame)

    # HSV-only picks up static clutter (5 objects: 3 balls + 2 wall shapes), motion_hsv suppresses clutter
    assert len(dets_hsv) >= 4
    assert len(dets_motion) <= 3


def test_motion_blur_and_varying_lighting_detection() -> None:
    cfg = DetectionConfig(strategy="hsv_contour", adaptive_clahe=True)
    det = HSVContourBallDetector(cfg)

    for blur_k, bright in ((7, 0.55), (9, 1.35)):
        scen = SyntheticCascadeScenario(fps=30, motion_blur_ksize=blur_k, brightness_scale=bright)
        frame, _ = scen.generate_step(15)
        dets = det.detect(frame)
        assert len(dets) >= 2, f"Expected >=2 balls under blur={blur_k}, bright={bright}, got {len(dets)}"


def test_hand_detector_handles_failure_and_empty_frame() -> None:
    cfg = DetectionConfig(enable_hand_fallback=False)
    hd = HandDetector(cfg)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    hands = hd.detect(blank, timestamp_sec=0.1)
    assert hands == {}
    hd.close()
