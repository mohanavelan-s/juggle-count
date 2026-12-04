"""Tests for multi-ball tracking, crossing trajectories, occlusion coasting, and camera failure handling."""

from __future__ import annotations

from config import CameraConfig, DetectionConfig, TrackingConfig
from detection.ball_detector import HybridBallDetector
from tracking.ball_tracker import BallTracker
from tests.synthetic import SyntheticCascadeScenario
from utils.camera import AsyncVideoSource


def test_tracker_preserves_ids_during_crossing_and_occlusion() -> None:
    det_cfg = DetectionConfig(strategy="hsv_contour")
    trk_cfg = TrackingConfig(max_missed_frames=12)
    detector = HybridBallDetector(det_cfg, device="cpu")
    tracker = BallTracker(trk_cfg)

    # Occlude red ball briefly for ~0.23s (7 frames at 30fps) during mid-flight
    scen = SyntheticCascadeScenario(
        fps=30,
        num_rounds=2,
        force_crossing_overlap=True,
        occlusion_window=(0.40, 0.63),
    )

    red_ids = set()
    for i in range(60):
        frame, truth = scen.generate_step(i)
        dets = detector.detect(frame)
        tracks = tracker.update(dets, timestamp=truth.timestamp)
        for t in tracks:
            if t.is_confirmed and t.color_label == "red":
                red_ids.add(t.track_id)

    # Red ball should retain a single persistent track ID across crossing & brief occlusion
    assert len(red_ids) == 1


def test_webcam_disconnection_handled_cleanly() -> None:
    cam_cfg = CameraConfig(camera_index=99, reconnect_interval_sec=0.1, max_read_failures=2)
    src = AsyncVideoSource(cam_cfg, source_mode="webcam")
    opened = src.start()
    assert not opened
    assert src.status == "disconnected"
    src.stop()
    assert src.status == "stopped"


def test_bytetrack_five_state_lifecycle_and_low_conf_recovery() -> None:
    from detection.ball_detector import BallDetection
    from tracking.ball_tracker import TrackLifecycleState

    cfg = TrackingConfig(
        min_hits_to_confirm=3,
        new_track_confidence=0.45,
        recovery_confidence=0.20,
        max_occluded_frames=3,
        max_lost_frames=5,
    )
    tracker = BallTracker(cfg)

    def _det(x: float, y: float, conf: float) -> BallDetection:
        return BallDetection(
            bbox=(int(x - 16), int(y - 16), 32, 32),
            center=(x, y),
            radius=16.0,
            confidence=conf,
            color_label="red",
            detector_source="test",
            area=800.0,
        )

    # 1. Low-confidence detection must NOT create a new track
    tracks = tracker.update([_det(200.0, 200.0, 0.25)], timestamp=0.0)
    assert tracks == []

    # 2. High-confidence detections create TENTATIVE -> CONFIRMED after 3 hits
    t1 = tracker.update([_det(200.0, 200.0, 0.80)], timestamp=0.03)
    assert len(t1) == 1 and t1[0].lifecycle_state == TrackLifecycleState.TENTATIVE
    t2 = tracker.update([_det(210.0, 190.0, 0.80)], timestamp=0.06)
    assert t2[0].lifecycle_state == TrackLifecycleState.TENTATIVE
    t3 = tracker.update([_det(220.0, 180.0, 0.80)], timestamp=0.09)
    assert t3[0].lifecycle_state == TrackLifecycleState.CONFIRMED
    assert not t3[0].is_predicted

    # 3. Missed detection -> OCCLUDED (is_predicted=True)
    t4 = tracker.update([], timestamp=0.12)
    assert t4[0].lifecycle_state == TrackLifecycleState.OCCLUDED
    assert t4[0].is_predicted

    # 4. Low-confidence detection (0.24) recovers existing OCCLUDED track via Stage 2!
    t5 = tracker.update([_det(240.0, 165.0, 0.24)], timestamp=0.15)
    assert len(t5) == 1
    assert t5[0].track_id == t3[0].track_id
    assert t5[0].lifecycle_state == TrackLifecycleState.CONFIRMED
    assert not t5[0].is_predicted

    # 5. Extended loss transitions OCCLUDED -> LOST -> REMOVED
    for step in range(1, 7):
        ts = 0.15 + step * 0.03
        res = tracker.update([], timestamp=ts)
        if step <= 3:
            assert res[0].lifecycle_state == TrackLifecycleState.OCCLUDED
        elif step <= 5:
            assert res[0].lifecycle_state == TrackLifecycleState.LOST
        else:
            assert res == []


def test_roi_stationary_bg_suppression_and_confidence_fields() -> None:
    """Verify ROI gating, stationary scenery suppression outside hands, and separated confidence metrics."""
    import numpy as np
    from config import DetectionConfig
    from detection.ball_detector import BallDetection, DetectionResult
    from detection.hand_detector import HandDetection
    from detection.roi import StationaryBackgroundSuppressor

    cfg = DetectionConfig(roi_enabled=True, roi_mode="adaptive", stationary_bg_suppression=True, stationary_bg_frames=5)
    supp = StationaryBackgroundSuppressor(cfg)
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)

    hands = {
        "left": HandDetection(side="left", bbox=(420, 420, 90, 90), palm_center=(465.0, 465.0), zone_radius=75.0, confidence=0.9),
        "right": HandDetection(side="right", bbox=(740, 420, 90, 90), palm_center=(785.0, 465.0), zone_radius=75.0, confidence=0.9),
    }

    # Candidate far outside ROI (top-left wall corner) + static candidate inside ROI outside hands + held ball in hand
    cands = DetectionResult(
        accepted=[
            BallDetection((20, 20, 32, 32), (36.0, 36.0), 16.0, 0.70, "orange", "rfdetr", 1024.0),
            BallDetection((620, 280, 32, 32), (636.0, 296.0), 16.0, 0.75, "orange", "rfdetr", 1024.0),
            BallDetection((450, 450, 32, 32), (466.0, 466.0), 16.0, 0.85, "red", "rfdetr", 1024.0),
        ]
    )
    last_res = None
    for _ in range(7):
        last_res, roi = supp.filter_detections(frame, cands, hands=hands)

    assert roi[0] > 0 and roi[2] < 1280
    reasons = [r.reason for r in last_res.rejected]
    assert "outside_roi" in reasons
    assert "stationary_bg" in reasons
    # Held ball inside left hand must remain preserved
    assert len(last_res.accepted) == 1
    assert last_res.accepted[0].color_label == "red"

    # Also verify separated confidence metrics on TrackedBall
    trk = BallTracker(TrackingConfig(min_hits_to_confirm=3, min_temporal_consistency=0.5, min_appearance_consistency=0.4))
    out = []
    for step in range(3):
        out = trk.update(
            [BallDetection((450 + step * 8, 450, 32, 32), (466.0 + step * 8, 466.0), 16.0, 0.82, "red", "rfdetr", 1024.0)],
            timestamp=step * 0.033,
            hands=hands,
        )
    assert len(out) == 1 and out[0].is_confirmed
    assert out[0].temporal_consistency >= 0.5
    assert out[0].appearance_consistency >= 0.4
    assert out[0].event_confidence > 0.0
    assert out[0].observed_center is not None
