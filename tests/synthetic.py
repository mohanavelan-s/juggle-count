"""Physics-based synthetic 3-ball cascade generator with ground truth for deterministic testing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from detection.hand_detector import HandDetection


@dataclass
class SyntheticFrameTruth:
    """Ground truth positions and events for one synthetic frame."""

    timestamp: float
    ball_centers: Dict[str, Tuple[float, float]]
    visible_balls: Dict[str, bool]
    hands: Dict[str, HandDetection]
    round_completed_now: bool


class SyntheticCascadeScenario:
    """Generates realistic 3-ball cascade video frames with configurable edge cases."""

    def __init__(
        self,
        width: int = 800,
        height: int = 560,
        fps: int = 30,
        num_rounds: int = 10,
        stationary_only: bool = False,
        incomplete_half_round_only: bool = False,
        speed_multiplier: float = 1.0,
        occlusion_window: Optional[Tuple[float, float]] = None,
        drop_tracking_window: Optional[Tuple[float, float]] = None,
        hide_hands_window: Optional[Tuple[float, float]] = None,
        motion_blur_ksize: int = 1,
        brightness_scale: float = 1.0,
        add_background_clutter: bool = False,
        force_crossing_overlap: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.num_rounds = num_rounds
        self.stationary_only = stationary_only
        self.incomplete_half_round_only = incomplete_half_round_only
        self.speed_multiplier = max(0.4, speed_multiplier)
        self.occlusion_window = occlusion_window
        self.drop_tracking_window = drop_tracking_window
        self.hide_hands_window = hide_hands_window
        self.motion_blur_ksize = motion_blur_ksize
        self.brightness_scale = brightness_scale
        self.add_background_clutter = add_background_clutter
        self.force_crossing_overlap = force_crossing_overlap

        self.left_pos = (width * 0.27, height * 0.77)
        self.right_pos = (width * 0.73, height * 0.77)
        self.ball_radius = max(14, int(round(min(width, height) * 0.032)))

        # Period of one full round (L -> R -> L) for the reference ball A
        self.flight_dur = 0.44 / self.speed_multiplier
        self.dwell_dur = 0.14 / self.speed_multiplier
        self.half_dur = self.flight_dur + self.dwell_dur
        self.round_period = 2.0 * self.half_dur
        self.warmup_dur = 0.20

        self._last_hands: Dict[str, HandDetection] = {}
        self._counted_rounds_truth = 0

        # Precompute subtle studio backdrop once for fast generation
        self._backdrop = self._build_backdrop()

    def _build_backdrop(self) -> np.ndarray:
        bg = np.full((self.height, self.width, 3), 26, dtype=np.uint8)
        # Subtle radial studio vignette
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        cx, cy = self.width * 0.5, self.height * 0.48
        dist = np.sqrt(((xx - cx) / (self.width * 0.6)) ** 2 + ((yy - cy) / (self.height * 0.6)) ** 2)
        vig = np.clip(1.15 - 0.55 * dist, 0.45, 1.0)
        bg = np.clip(bg.astype(np.float32) * vig[:, :, None] + 18.0, 0, 255).astype(np.uint8)

        # Juggler silhouette (dark torso + head so balls pop realistically)
        head_c = (int(self.width * 0.5), int(self.height * 0.36))
        cv2.circle(bg, head_c, int(self.height * 0.075), (42, 46, 54), -1, cv2.LINE_AA)
        cv2.ellipse(
            bg,
            (int(self.width * 0.5), int(self.height * 0.72)),
            (int(self.width * 0.14), int(self.height * 0.26)),
            0,
            0,
            360,
            (36, 40, 48),
            -1,
            cv2.LINE_AA,
        )

        if self.add_background_clutter:
            # Static colored wall shapes to challenge non-motion-gated HSV detectors
            cv2.rectangle(bg, (30, 40), (85, 95), (45, 45, 210), -1)
            cv2.circle(bg, (self.width - 65, 70), 24, (215, 115, 40), -1)

        return bg

    def _parabolic_arc(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        u: float,
        apex_y: float,
    ) -> Tuple[float, float]:
        u = max(0.0, min(1.0, u))
        x = start[0] + (end[0] - start[0]) * u
        # Quadratic Bezier arc peaking at apex_y at u=0.5
        mid_y = 0.5 * (start[1] + end[1])
        ctrl_y = 2.0 * apex_y - mid_y
        y = ((1 - u) ** 2) * start[1] + 2 * (1 - u) * u * ctrl_y + (u**2) * end[1]
        return x, y

    def _ball_position_at(
        self,
        t: float,
        phase_offset: float,
        start_on_left: bool,
        apex_ratio: float,
        is_reference: bool,
    ) -> Tuple[float, float]:
        if self.stationary_only:
            return self.left_pos if start_on_left else self.right_pos

        if is_reference and self.incomplete_half_round_only:
            if t < self.warmup_dur:
                return self.left_pos
            t_rel = t - self.warmup_dur
            if t_rel <= self.flight_dur:
                return self._parabolic_arc(
                    self.left_pos,
                    self.right_pos,
                    t_rel / self.flight_dur,
                    self.height * apex_ratio,
                )
            return self.right_pos

        if t < self.warmup_dur:
            return self.left_pos if start_on_left else self.right_pos

        t_eff = max(0.0, (t - self.warmup_dur) - phase_offset)
        if t_eff <= 0.0:
            return self.left_pos if start_on_left else self.right_pos

        cycle_t = t_eff % self.round_period
        first_src = self.left_pos if start_on_left else self.right_pos
        first_dst = self.right_pos if start_on_left else self.left_pos

        if cycle_t < self.flight_dur:
            return self._parabolic_arc(first_src, first_dst, cycle_t / self.flight_dur, self.height * apex_ratio)
        if cycle_t < self.half_dur:
            return first_dst
        if cycle_t < self.half_dur + self.flight_dur:
            u = (cycle_t - self.half_dur) / self.flight_dur
            return self._parabolic_arc(first_dst, first_src, u, self.height * apex_ratio)
        return first_src

    def current_hands(self) -> Dict[str, HandDetection]:
        return dict(self._last_hands)

    def generate_step(self, frame_idx: int, timestamp: Optional[float] = None) -> Tuple[np.ndarray, SyntheticFrameTruth]:
        t = timestamp if timestamp is not None else (frame_idx / float(self.fps))
        frame = self._backdrop.copy()

        # Draw hands unless hidden
        hands_hidden = self.hide_hands_window is not None and (self.hide_hands_window[0] <= t <= self.hide_hands_window[1])
        hands: Dict[str, HandDetection] = {}
        if not hands_hidden:
            for side, pos in (("left", self.left_pos), ("right", self.right_pos)):
                cx, cy = int(pos[0]), int(pos[1])
                cv2.ellipse(frame, (cx, cy + 12), (42, 22), 0, 0, 180, (145, 165, 200), -1, cv2.LINE_AA)
                hands[side] = HandDetection(
                    side=side,
                    bbox=(cx - 52, cy - 35, 104, 80),
                    palm_center=pos,
                    zone_radius=max(62.0, self.ball_radius * 3.4),
                    confidence=0.96,
                    landmarks_px=[],
                    is_coasted=False,
                )
        self._last_hands = hands

        # Ball A (red): starts left, phase=0
        # Ball B (blue): starts right, phase=round_period/3 (or overlapping if force_crossing_overlap)
        # Ball C (green): starts left (offset slightly in hand at start), phase=2*round_period/3
        b_phase = 0.0 if self.force_crossing_overlap else (self.round_period / 3.0)
        pos_a = self._ball_position_at(t, 0.0, True, 0.22, is_reference=True)
        pos_b = self._ball_position_at(t, b_phase, False, 0.22 if self.force_crossing_overlap else 0.26, is_reference=False)
        pos_c = self._ball_position_at(t, 2.0 * self.round_period / 3.0, True, 0.30, is_reference=False)
        if t < self.warmup_dur + 0.05:
            pos_a = (pos_a[0] - self.ball_radius * 1.15, pos_a[1])
            pos_c = (pos_c[0] + self.ball_radius * 1.15, pos_c[1])

        specs = [
            ("red", pos_a, (40, 40, 235)),
            ("blue", pos_b, (235, 115, 35)),
            ("green", pos_c, (55, 205, 45)),
        ]
        visible_balls = {"red": True, "blue": True, "green": True}
        centers = {"red": pos_a, "blue": pos_b, "green": pos_c}

        if self.occlusion_window is not None and (self.occlusion_window[0] <= t <= self.occlusion_window[1]):
            visible_balls["red"] = False
        if self.drop_tracking_window is not None and (self.drop_tracking_window[0] <= t <= self.drop_tracking_window[1]):
            visible_balls["red"] = False
            visible_balls["blue"] = False
            visible_balls["green"] = False

        for cname, (bx, by), bgr in specs:
            if not visible_balls[cname]:
                continue
            ix, iy = int(round(bx)), int(round(by))
            cv2.circle(frame, (ix, iy), self.ball_radius, bgr, -1, cv2.LINE_AA)
            # Specular highlight for realism
            cv2.circle(
                frame,
                (ix - self.ball_radius // 3, iy - self.ball_radius // 3),
                max(3, self.ball_radius // 4),
                (min(255, bgr[0] + 65), min(255, bgr[1] + 65), min(255, bgr[2] + 65)),
                -1,
                cv2.LINE_AA,
            )

        if self.motion_blur_ksize > 1:
            k = self.motion_blur_ksize
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            frame = cv2.filter2D(frame, -1, kernel)

        if abs(self.brightness_scale - 1.0) > 1e-3:
            frame = np.clip(frame.astype(np.float32) * self.brightness_scale, 0, 255).astype(np.uint8)

        # Determine exact ground truth round completion moment for Ball A
        completed_now = False
        if not self.stationary_only and not self.incomplete_half_round_only and t > self.warmup_dur:
            completed_rounds_so_far = int(math.floor((t - self.warmup_dur + 1e-6) / self.round_period))
            # Check when Ball A returns to left hand (end of return flight = round_period - dwell_dur)
            t_since_warm = t - self.warmup_dur
            completed_returns = int(
                math.floor((t_since_warm + self.dwell_dur + 1e-6) / self.round_period)
            )
            if completed_returns > self._counted_rounds_truth:
                self._counted_rounds_truth = completed_returns
                completed_now = True

        truth = SyntheticFrameTruth(
            timestamp=t,
            ball_centers=centers,
            visible_balls=visible_balls,
            hands=hands,
            round_completed_now=completed_now,
        )
        return frame, truth

    def generate_frame(self, frame_idx: int, elapsed_sec: float) -> np.ndarray:
        frame, _ = self.generate_step(frame_idx, timestamp=elapsed_sec)
        return frame
