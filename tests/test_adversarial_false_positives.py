"""Mandatory false-positive, recall, shirt/foliage rejection, and session-split tests."""

from __future__ import annotations

import math
from typing import Dict, Optional

import cv2
import numpy as np

from config import AppConfig
from counting.round_detector import RoundDetectorPipeline
from detection.hand_detector import HandDetection, HandDetector
from tests.synthetic import SyntheticCascadeScenario


class _MockHandsProxy(HandDetector):
    """Supplies synthetic hand positions without loading MediaPipe LiteRT threads in unit tests."""

    def __init__(self, cfg, hand_fn) -> None:
        self.config = cfg
        self._hand_fn = hand_fn
        self._landmarker = None
        self._backend = "mock"
        self._last_hands = {}
        self._missed_counts = {"left": 0, "right": 0}

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> Dict[str, HandDetection]:
        return self._hand_fn(timestamp_sec or 0.0)


def _draw_skin_hand(frame: np.ndarray, cx: int, cy: int) -> HandDetection:
    # Realistic human skin tone in BGR: warm beige/tan (92, 122, 178)
    cv2.ellipse(frame, (cx, cy), (34, 42), 0, 0, 360, (92, 122, 178), -1, cv2.LINE_AA)
    for dx in (-22, -10, 2, 14, 24):
        cv2.ellipse(frame, (cx + dx, cy - 38), (6, 20), 0, 0, 360, (92, 122, 178), -1, cv2.LINE_AA)
    return HandDetection(
        side="left" if cx < frame.shape[1] // 2 else "right",
        bbox=(cx - 42, cy - 62, 84, 110),
        palm_center=(float(cx), float(cy)),
        zone_radius=82.0,
        confidence=0.95,
    )


def test_case_a_person_holding_phone_no_balls() -> None:
    """A. Person holding a phone (warm screen reflection + skin hand), no balls visible -> 0 balls, 0 rounds."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"

    def make_hands(t: float) -> Dict[str, HandDetection]:
        return {"right": HandDetection("right", (380, 220, 110, 140), (435.0, 290.0), 85.0, 0.94)}

    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, make_hands))
    total_dets = 0
    total_confirmed = 0

    for i in range(45):
        t = i / 30.0
        frame = np.full((480, 640, 3), 38, dtype=np.uint8)
        hx = int(435 + 18 * math.sin(t * 4.0))
        hy = int(290 + 12 * math.cos(t * 3.0))
        _draw_skin_hand(frame, hx, hy)
        cv2.rectangle(frame, (hx - 28, hy - 58), (hx + 28, hy + 48), (35, 35, 42), -1)
        cv2.rectangle(frame, (hx - 23, hy - 48), (hx + 23, hy + 38), (55, 65, 165), -1)
        cv2.circle(frame, (hx, hy - 10), 12, (220, 225, 250), -1)
        out = pipe.process_frame(frame, timestamp=t)
        total_dets += len(out.detections)
        total_confirmed += sum(1 for tr in out.tracks if tr.is_confirmed)

    rounds = pipe.state_machine.round_count
    pipe.close()
    assert total_dets == 0
    assert total_confirmed == 0
    assert rounds == 0


def test_case_b_empty_hand_no_balls() -> None:
    """B. Person showing an empty hand -> 0 balls, 0 tracks, 0 rounds."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    pipe = RoundDetectorPipeline(
        cfg,
        hand_detector=_MockHandsProxy(
            cfg.detection,
            lambda _t: {"left": HandDetection("left", (150, 220, 90, 115), (195.0, 275.0), 82.0, 0.96)},
        ),
    )

    for i in range(40):
        frame = np.full((480, 640, 3), 34, dtype=np.uint8)
        _draw_skin_hand(frame, 195, 275)
        out = pipe.process_frame(frame, timestamp=i / 30.0)
        assert len(out.detections) == 0
        assert sum(1 for tr in out.tracks if tr.is_confirmed) == 0

    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_case_c_rapid_empty_hand_movement() -> None:
    """C. Person moving both empty hands rapidly across the frame -> 0 balls, 0 rounds."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"

    def moving_hands(t: float) -> Dict[str, HandDetection]:
        lx = 180.0 + 95.0 * math.sin(t * 7.0)
        rx = 460.0 - 95.0 * math.sin(t * 7.0)
        ly = 310.0 - 90.0 * abs(math.sin(t * 5.0))
        ry = 310.0 - 90.0 * abs(math.cos(t * 5.0))
        return {
            "left": HandDetection("left", (int(lx) - 42, int(ly) - 62, 84, 110), (lx, ly), 82.0, 0.94),
            "right": HandDetection("right", (int(rx) - 42, int(ry) - 62, 84, 110), (rx, ry), 82.0, 0.94),
        }

    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, moving_hands))
    for i in range(90):
        t = i / 30.0
        frame = np.full((480, 640, 3), 32, dtype=np.uint8)
        hs = moving_hands(t)
        _draw_skin_hand(frame, int(hs["left"].palm_center[0]), int(hs["left"].palm_center[1]))
        _draw_skin_hand(frame, int(hs["right"].palm_center[0]), int(hs["right"].palm_center[1]))
        out = pipe.process_frame(frame, timestamp=t)
        assert len(out.detections) == 0
        assert sum(1 for tr in out.tracks if tr.is_confirmed) == 0

    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_case_d_three_stationary_balls_detected_zero_rounds() -> None:
    """D. Three physical juggling balls stationary in view -> detects balls, 0 rounds."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    scen = SyntheticCascadeScenario(fps=30, stationary_only=True)
    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, lambda _t: scen.current_hands()))

    seen_confirmed = 0
    for i in range(25):
        frame, truth = scen.generate_step(i)
        out = pipe.process_frame(frame, timestamp=truth.timestamp)
        if i >= 4:
            seen_confirmed = max(seen_confirmed, sum(1 for tr in out.tracks if tr.is_confirmed))

    assert seen_confirmed >= 2
    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_case_e_three_balls_juggling_sequence() -> None:
    """E. Three balls moving through a juggling cascade -> tracks balls and counts exact rounds."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    cfg.counting.reference_color_preference = "red"
    scen = SyntheticCascadeScenario(fps=30, num_rounds=2)
    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, lambda _t: scen.current_hands()))

    dur = scen.warmup_dur + 2 * scen.round_period + 0.15
    for i in range(int(round(dur * 30))):
        frame, truth = scen.generate_step(i)
        pipe.process_frame(frame, timestamp=truth.timestamp)

    assert pipe.state_machine.round_count == 2
    pipe.close()


def test_case_f_ball_hidden_behind_hand_never_fabricates_catch() -> None:
    """F. Ball temporarily hidden behind hand during return throw -> maintains uncertain track, never fabricates catch."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    cfg.counting.reference_color_preference = "red"
    scen = SyntheticCascadeScenario(
        fps=30,
        num_rounds=1,
        incomplete_half_round_only=False,
        occlusion_window=(0.95, 1.85),
    )
    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, lambda _t: scen.current_hands()))

    saw_uncertain = False
    for i in range(int(round(1.65 * 30))):
        frame, truth = scen.generate_step(i)
        out = pipe.process_frame(frame, timestamp=truth.timestamp)
        if any(tr.is_uncertain for tr in out.tracks) or out.state_snapshot.is_uncertain:
            saw_uncertain = True

    assert saw_uncertain
    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_case_g_extended_no_detections_zero_increments() -> None:
    """G. Extended period with zero valid ball detections -> zero tracks, zero increments."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, lambda _t: {}))

    for i in range(150):
        frame = np.full((480, 640, 3), 30, dtype=np.uint8)
        noise = np.random.default_rng(i).integers(-4, 5, size=frame.shape, dtype=np.int16)
        noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        out = pipe.process_frame(noisy, timestamp=i / 30.0)
        assert len(out.detections) == 0
        assert len(out.tracks) == 0

    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_shirt_graphics_logos_and_foliage_rejected() -> None:
    """Moving printed shirt logo/text and swaying green tree foliage must be rejected by core texture/purity filters."""
    cfg = AppConfig()
    cfg.detection.strategy = "motion_hsv"
    pipe = RoundDetectorPipeline(cfg, hand_detector=_MockHandsProxy(cfg.detection, lambda _t: {}))

    dets_total = 0
    for i in range(35):
        t = i / 30.0
        frame = np.full((480, 640, 3), 38, dtype=np.uint8)
        sx = int(310 + 18 * math.sin(t * 5.0))
        cv2.circle(frame, (sx, 330), 26, (40, 40, 215), -1)
        cv2.putText(frame, "PRO", (sx - 21, 338), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2)
        cv2.line(frame, (sx - 18, 315), (sx + 18, 345), (30, 30, 30), 2)

        fx = int(120 + 12 * math.cos(t * 4.0))
        for dx, dy in ((-14, -10), (10, -14), (0, 6), (-10, 14), (14, 10)):
            cv2.ellipse(frame, (fx + dx, 140 + dy), (15, 9), 30, 0, 360, (45, 165, 55), -1)
            cv2.line(frame, (fx + dx - 10, 140 + dy), (fx + dx + 10, 140 + dy), (25, 90, 30), 2)

        out = pipe.process_frame(frame, timestamp=t)
        dets_total += len(out.detections)

    assert dets_total == 0
    assert pipe.state_machine.round_count == 0
    pipe.close()


def test_partially_occluded_ball_in_hand_detected() -> None:
    """Real juggling ball overlapping a hand (partially occluded by fingers) must NOT be rejected."""
    cfg = AppConfig()
    cfg.detection.strategy = "hsv_contour"
    pipe = RoundDetectorPipeline(
        cfg,
        hand_detector=_MockHandsProxy(
            cfg.detection,
            lambda _t: {"left": HandDetection("left", (150, 220, 105, 115), (202.0, 277.0), 85.0, 0.95)},
        ),
    )

    frame = np.full((480, 640, 3), 36, dtype=np.uint8)
    _draw_skin_hand(frame, 202, 277)
    cv2.circle(frame, (202, 268), 22, (220, 115, 40), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (214, 280), (9, 14), 25, 0, 360, (92, 122, 178), -1, cv2.LINE_AA)

    out = pipe.process_frame(frame, timestamp=0.1)
    assert len(out.detections) >= 1
    assert any(d.color_label == "blue" for d in out.detections)
    pipe.close()


def test_session_split_prevents_frame_leakage(tmp_path) -> None:
    """Sessions must be assigned atomically to train/val/test without mixing adjacent frames."""
    from data.dataset_tools import build_session_split_dataset

    raw = tmp_path / "raw_sessions"
    out = tmp_path / "juggle_dataset"
    for sname, env in (
        ("sess_indoor_1", "indoor"),
        ("sess_outdoor_1", "outdoor"),
        ("sess_indoor_2", "indoor"),
        ("sess_neg_1", "indoor"),
    ):
        sdir = raw / sname
        (sdir / "images").mkdir(parents=True)
        (sdir / "labels").mkdir(parents=True)
        (sdir / "session_meta.json").write_text(
            f'{{"session_id": "{sname}", "environment": "{env}", "category": "positive_juggling", "split_hint": "auto", "frame_count": 3, "fps": 30.0}}',
            encoding="utf-8",
        )
        for f_idx in range(3):
            cv2.imwrite(str(sdir / "images" / f"{sname}_{f_idx:03d}.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
            (sdir / "labels" / f"{sname}_{f_idx:03d}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    manifest = build_session_split_dataset(raw_dir=raw, out_dir=out)
    assert len(manifest["train"]) >= 1 and len(manifest["val"]) >= 1 and len(manifest["test"]) >= 1
    train_stems = {p.stem.rsplit("_", 1)[0] for p in (out / "images" / "train").glob("*.jpg")}
    val_stems = {p.stem.rsplit("_", 1)[0] for p in (out / "images" / "val").glob("*.jpg")}
    test_stems = {p.stem.rsplit("_", 1)[0] for p in (out / "images" / "test").glob("*.jpg")}
    assert train_stems.isdisjoint(val_stems)
    assert train_stems.isdisjoint(test_stems)
    assert val_stems.isdisjoint(test_stems)
