"""Regression tests for startup caching, staged startup readiness, and reference ball visual highlighting."""

from __future__ import annotations

import json
from pathlib import Path
import threading

import numpy as np

from config import AppConfig
from counting.round_detector import PipelineOutput
from counting.state_machine import RoundState, StateSnapshot
from detection.rfdetr_detector import RFDETRBallDetector, clear_rfdetr_session_cache
from interface.visualizer import FrameVisualizer, _REF_GOLD_BGR, _REF_UNCERTAIN_BGR
from tracking.ball_tracker import TrackLifecycleState, TrackedBall
from tracking.trajectory import BallTrajectoryState, TrajectoryPoint
from utils.metrics import SessionMetrics


def _make_track(track_id: int, cx: float, cy: float, color: str, state: TrackLifecycleState = TrackLifecycleState.CONFIRMED) -> TrackedBall:
    r = 22.0
    is_pred = state in (TrackLifecycleState.OCCLUDED, TrackLifecycleState.LOST)
    return TrackedBall(
        track_id=track_id,
        lifecycle_state=state,
        center=(cx, cy),
        bbox=(int(cx - r), int(cy - r), int(2 * r), int(2 * r)),
        radius=r,
        velocity=(40.0, -80.0),
        speed=89.4,
        color_label=color,
        detection_confidence=0.95,
        confidence=0.95 if not is_pred else 0.70,
        hits=10,
        missed_frames=2 if is_pred else 0,
        is_confirmed=(state != TrackLifecycleState.TENTATIVE),
        is_occluded=(state == TrackLifecycleState.OCCLUDED),
        is_uncertain=is_pred,
        is_predicted=is_pred,
        mean_bgr=(20, 20, 220),
        observed_center=None if is_pred else (cx, cy),
    )


def _make_output(tracks, ref_id: int, uncertain: bool = False) -> PipelineOutput:
    trajs = {
        t.track_id: BallTrajectoryState(
            track_id=t.track_id,
            history=[
                TrajectoryPoint(x=t.center[0] - 40, y=t.center[1] + 50, vx=0.0, vy=0.0, speed=0.0, timestamp=0.1),
                TrajectoryPoint(x=t.center[0] - 20, y=t.center[1] + 20, vx=0.0, vy=0.0, speed=0.0, timestamp=0.2),
                TrajectoryPoint(x=t.center[0], y=t.center[1], vx=0.0, vy=0.0, speed=0.0, timestamp=0.3),
            ],
            vertical_phase="rising",
            velocity=(40.0, -80.0),
            speed=89.4,
            is_plausible_flight=True,
            current_hand=None,
            last_hand="right",
            released_from_hand="right",
            caught_by_hand=None,
            peak_y=t.center[1],
        )
        for t in tracks
    }
    ref_t = next((t for t in tracks if t.track_id == ref_id), None)
    snap = StateSnapshot(
        state=RoundState.FIRST_THROW_DETECTED,
        round_count=1,
        reference_ball_id=ref_id,
        reference_color="red",
        starting_hand="right",
        opposite_hand="left",
        current_ball_position=ref_t.center if ref_t else (320.0, 240.0),
        last_known_hand="right",
        first_throw_time=0.1,
        return_throw_time=None,
        last_counted_event_time=None,
        confidence=0.92,
        is_uncertain=uncertain,
        status_reason="Tracking reference ball",
    )
    return PipelineOutput(
        detections=[],
        rejected_candidates=[],
        tracks=tracks,
        hands={},
        trajectories=trajs,
        state_snapshot=snap,
        new_round=None,
        latency_ms=8.0,
        timestamp=0.3,
        active_roi=(40, 20, 600, 460),
    )


def test_reference_ball_highlighted_exclusively_in_normal_mode() -> None:
    cfg = AppConfig()
    cfg.debug_detection_mode = False
    viz = FrameVisualizer(cfg)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t_ref = _make_track(2, 320, 160, "red", TrackLifecycleState.CONFIRMED)
    t_other1 = _make_track(1, 160, 340, "blue", TrackLifecycleState.CONFIRMED)
    t_other2 = _make_track(3, 480, 340, "green", TrackLifecycleState.CONFIRMED)
    out = _make_output([t_other1, t_ref, t_other2], ref_id=2, uncertain=False)

    rendered = viz.render(frame, out, fps=60.0)

    # Amber/gold pixels appear around reference ball #2 bbox border
    b, g, r = _REF_GOLD_BGR
    gold_mask = (np.abs(rendered[:, :, 0].astype(int) - b) < 15) & (np.abs(rendered[:, :, 1].astype(int) - g) < 15) & (np.abs(rendered[:, :, 2].astype(int) - r) < 15)
    assert gold_mask[100:200, 280:390].sum() > 80, "Reference ball must have amber/gold border & label"
    assert gold_mask[300:400, 110:210].sum() == 0, "Other ball #1 must NOT receive gold highlight"
    assert gold_mask[300:400, 430:530].sum() == 0, "Other ball #3 must NOT receive gold highlight"


def test_reference_ball_uncertainty_never_transfers_highlight() -> None:
    cfg = AppConfig()
    cfg.debug_detection_mode = False
    viz = FrameVisualizer(cfg)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t_ref_occ = _make_track(2, 320, 180, "red", TrackLifecycleState.OCCLUDED)
    t_other = _make_track(1, 160, 340, "blue", TrackLifecycleState.CONFIRMED)
    out = _make_output([t_other, t_ref_occ], ref_id=2, uncertain=True)

    rendered = viz.render(frame, out, fps=60.0)

    b, g, r = _REF_UNCERTAIN_BGR
    uncertain_mask = (np.abs(rendered[:, :, 0].astype(int) - b) < 18) & (np.abs(rendered[:, :, 1].astype(int) - g) < 18) & (np.abs(rendered[:, :, 2].astype(int) - r) < 18)
    assert uncertain_mask[110:220, 280:460].sum() > 50, "Occluded reference ball must show amber uncertainty indicator"
    assert uncertain_mask[300:400, 110:210].sum() == 0, "Uncertainty must NOT transfer highlight to another ball"


def test_invalid_rfdetr_cache_triggers_safe_fallback(tmp_path: Path) -> None:
    ckpt = Path("models/juggle_ball_rfdetr.pth")
    if not ckpt.exists():
        return

    clear_rfdetr_session_cache()
    cfg = AppConfig().detection
    cfg.model_cache_dir = str(tmp_path / "cache")
    det_helper = RFDETRBallDetector.__new__(RFDETRBallDetector)
    det_helper.config = cfg
    det_helper.device = "cpu"
    det_helper.allow_coco_audit = False
    cache_key, _ = det_helper._compat_spec(ckpt)

    cache_dir = Path(cfg.model_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    bad_ts = cache_dir / f"rfdetr_{cache_key}.ts.pt"
    bad_meta = cache_dir / f"rfdetr_{cache_key}.meta.json"
    bad_ts.write_bytes(b"corrupt_not_a_torchscript_archive")
    bad_meta.write_text(json.dumps({"compat_spec": {"wrong": True}}), encoding="utf-8")

    # Should reject mismatched/corrupt cache safely without raising
    det_helper.startup_profile = {"cache_fallback_reason": None}
    res = det_helper._try_load_disk_cache(cache_key, {"schema_version": 999})
    assert res is None
    assert det_helper.startup_profile["cache_fallback_reason"] == "compat_mismatch"

    # Matching metadata with corrupt TorchScript binary triggers fallback and purges invalid artifact
    _, valid_spec = det_helper._compat_spec(ckpt)
    bad_meta.write_text(json.dumps({"compat_spec": valid_spec, "model_config": {}, "resolution": 384, "class_names": ["ball"], "means": [0.485, 0.456, 0.406], "stds": [0.229, 0.224, 0.225]}), encoding="utf-8")
    res2 = det_helper._try_load_disk_cache(cache_key, valid_spec)
    assert res2 is None
    assert str(det_helper.startup_profile["cache_fallback_reason"]).startswith("cache_load_failed:")
    assert not bad_ts.exists()


def test_metrics_csv_and_json_export(tmp_path: Path) -> None:
    metrics = SessionMetrics(device_label="TEST")
    metrics.start_session()
    metrics.record_frame(12.0, 3, 0.95, "REFERENCE_BALL_IDENTIFIED", 0)
    csv_out = metrics.export_csv(tmp_path / "session.csv")
    json_out = metrics.export_json(tmp_path / "session.json")
    assert csv_out.exists()
    assert json_out.exists()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["summary"]["device"] == "TEST"


def test_counter_text_color_adapts_to_background_brightness(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from interface.dashboard import MainWindow, choose_contrast_text_color

    bright_patch = np.full((64, 64, 3), 235, dtype=np.uint8)
    dark_patch = np.full((64, 64, 3), 20, dtype=np.uint8)
    assert choose_contrast_text_color(bright_patch) == "#000000"
    assert choose_contrast_text_color(dark_patch) == "#FFFFFF"

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    win = MainWindow(cfg, start_background_init=False)
    win.show()
    app.processEvents()

    # 16:9 frame covers top-right counter overlay area directly
    light_rgb = np.full((720, 1280, 3), 240, dtype=np.uint8)
    q_light = QImage(light_rgb.data, 1280, 720, 1280 * 3, QImage.Format.Format_RGB888).copy()
    win._update_video_frame(q_light)
    assert win._counter_text_color == "#000000"

    dark_rgb = np.full((720, 1280, 3), 18, dtype=np.uint8)
    q_dark = QImage(dark_rgb.data, 1280, 720, 1280 * 3, QImage.Format.Format_RGB888).copy()
    win._update_video_frame(q_dark)
    assert win._counter_text_color == "#FFFFFF"
    win.close()


def test_hardware_detection_and_resource_resolution() -> None:
    from config import resolve_cache_dir, resolve_resource_path
    from utils.hardware import detect_hardware

    cpu_prof = detect_hardware("cpu")
    assert cpu_prof.device == "cpu"
    assert cpu_prof.cv_threads >= 2

    auto_prof = detect_hardware("auto")
    assert auto_prof.device == "cpu" or auto_prof.device.startswith("cuda") or auto_prof.device == "mps"

    yolo_path = resolve_resource_path("models/juggle_ball_best.pt")
    assert yolo_path is not None and yolo_path.exists()
    hand_path = resolve_resource_path("models/hand_landmarker.task")
    assert hand_path is not None and hand_path.exists()
    cache_path = resolve_cache_dir("models/.cache")
    assert cache_path.name == ".cache"
