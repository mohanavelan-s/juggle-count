"""Trajectory estimation, motion phase classification, and throw/catch event analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple

from config import TrackingConfig
from detection.hand_detector import HandDetection
from tracking.ball_tracker import TrackedBall


@dataclass
class TrajectoryPoint:
    """Single timestamped sample along a ball's trajectory."""

    x: float
    y: float
    vx: float
    vy: float
    speed: float
    timestamp: float
    in_hand: Optional[str] = None  # "left" | "right" | None


@dataclass
class BallTrajectoryState:
    """Estimated trajectory kinetics and hand-interaction cues for a tracked ball."""

    track_id: int
    history: List[TrajectoryPoint]
    vertical_phase: str  # "rising" | "apex" | "falling" | "held" | "unknown"
    velocity: Tuple[float, float]
    speed: float
    is_plausible_flight: bool
    current_hand: Optional[str]
    last_hand: Optional[str]
    released_from_hand: Optional[str]
    caught_by_hand: Optional[str]
    peak_y: Optional[float]


class TrajectoryAnalyzer:
    """Maintains position histories, estimates velocities, and identifies release/catch events."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._histories: Dict[int, Deque[TrajectoryPoint]] = {}
        self._last_confirmed_hand: Dict[int, Optional[str]] = {}
        self._recent_hand: Dict[int, Tuple[str, float, float]] = {}
        self._in_hand_dwell: Dict[int, Tuple[Optional[str], int]] = {}
        self._active_flight_peak_y: Dict[int, float] = {}

    def reset(self) -> None:
        self._histories.clear()
        self._last_confirmed_hand.clear()
        self._recent_hand.clear()
        self._in_hand_dwell.clear()
        self._active_flight_peak_y.clear()

    def update(
        self,
        tracks: List[TrackedBall],
        hands: Dict[str, HandDetection],
        timestamp: float,
        hand_margin_px: float = 24.0,
    ) -> Dict[int, BallTrajectoryState]:
        """Update trajectory histories and infer release/catch events for active tracks."""
        active_ids = {t.track_id for t in tracks}
        for stale_id in list(self._histories.keys()):
            if stale_id not in active_ids:
                self._histories.pop(stale_id, None)
                self._last_confirmed_hand.pop(stale_id, None)
                self._recent_hand.pop(stale_id, None)
                self._in_hand_dwell.pop(stale_id, None)
                self._active_flight_peak_y.pop(stale_id, None)

        states: Dict[int, BallTrajectoryState] = {}
        for track in tracks:
            if not track.is_confirmed:
                continue

            hist = self._histories.setdefault(track.track_id, deque(maxlen=self.config.history_length))
            vx, vy = self._estimate_velocity(hist, track, timestamp)
            speed = math.hypot(vx, vy)
            in_hand = self._closest_containing_hand(track.center, hands, hand_margin_px)

            pt = TrajectoryPoint(
                x=track.center[0],
                y=track.center[1],
                vx=vx,
                vy=vy,
                speed=speed,
                timestamp=timestamp,
                in_hand=in_hand,
            )
            hist.append(pt)

            prev_confirmed_hand = self._last_confirmed_hand.get(track.track_id)
            dwell_hand, dwell_count = self._in_hand_dwell.get(track.track_id, (None, 0))

            if in_hand is not None:
                hand_ref = hands.get(in_hand)
                palm_y = hand_ref.palm_center[1] if hand_ref is not None else track.center[1]
                self._recent_hand[track.track_id] = (in_hand, timestamp, palm_y)
                if in_hand == dwell_hand:
                    dwell_count += 1
                else:
                    dwell_hand = in_hand
                    dwell_count = 1
            else:
                dwell_hand = None
                dwell_count = 0
            self._in_hand_dwell[track.track_id] = (dwell_hand, dwell_count)

            released_from_hand: Optional[str] = None
            caught_by_hand: Optional[str] = None

            # Confirm catch as soon as ball enters hand zone and dwells for configured frames.
            if dwell_hand is not None and dwell_count >= self.config.dwell_frames_for_catch:
                if prev_confirmed_hand != dwell_hand:
                    if prev_confirmed_hand is None and len(hist) >= 2:
                        caught_by_hand = dwell_hand
                self._last_confirmed_hand[track.track_id] = dwell_hand
                self._active_flight_peak_y.pop(track.track_id, None)

            # Confirm release when ball leaves its confirmed or recent hand with upward/throw motion.
            src_hand: Optional[str] = prev_confirmed_hand
            src_palm_y: float = track.center[1]
            if src_hand is None and track.track_id in self._recent_hand:
                rec_side, rec_ts, rec_py = self._recent_hand[track.track_id]
                if (timestamp - rec_ts) <= 0.45:
                    src_hand = rec_side
                    src_palm_y = rec_py

            if in_hand is None and src_hand is not None:
                hand_obj = hands.get(src_hand)
                moving_away = True
                if hand_obj is not None and len(hist) >= 2:
                    d_now = hand_obj.distance_to(track.center)
                    d_prev = hand_obj.distance_to((hist[-2].x, hist[-2].y))
                    moving_away = d_now >= d_prev - 2.0
                if moving_away and (
                    speed >= self.config.min_throw_speed_px_per_sec
                    or vy <= self.config.min_upward_vy_px_per_sec
                    or (src_palm_y - track.center[1]) >= 18.0
                ):
                    released_from_hand = src_hand
                    self._last_confirmed_hand[track.track_id] = None
                    self._recent_hand.pop(track.track_id, None)
                    self._active_flight_peak_y[track.track_id] = track.center[1]

            last_hand_out = prev_confirmed_hand or (
                self._recent_hand[track.track_id][0] if track.track_id in self._recent_hand else None
            )

            # Update flight peak (minimum y in screen coordinates)
            if self._last_confirmed_hand.get(track.track_id) is None:
                prev_peak = self._active_flight_peak_y.get(track.track_id, track.center[1])
                self._active_flight_peak_y[track.track_id] = min(prev_peak, track.center[1])

            phase = self._classify_vertical_phase(vy, speed, in_hand)
            plausible = self._check_plausible_flight(hist)

            states[track.track_id] = BallTrajectoryState(
                track_id=track.track_id,
                history=list(hist),
                vertical_phase=phase,
                velocity=(vx, vy),
                speed=speed,
                is_plausible_flight=plausible,
                current_hand=self._last_confirmed_hand.get(track.track_id) or in_hand,
                last_hand=last_hand_out,
                released_from_hand=released_from_hand,
                caught_by_hand=caught_by_hand,
                peak_y=self._active_flight_peak_y.get(track.track_id),
            )

        return states

    def _estimate_velocity(
        self,
        hist: Deque[TrajectoryPoint],
        track: TrackedBall,
        timestamp: float,
    ) -> Tuple[float, float]:
        if len(hist) < 2:
            return track.velocity
        ref = hist[-2] if len(hist) >= 2 else hist[-1]
        dt = timestamp - ref.timestamp
        if dt <= 1e-4:
            return track.velocity
        raw_vx = (track.center[0] - ref.x) / dt
        raw_vy = (track.center[1] - ref.y) / dt
        # Blend Kalman velocity with recent finite-difference velocity for responsive yet smooth arcs.
        vx = 0.55 * track.velocity[0] + 0.45 * raw_vx
        vy = 0.55 * track.velocity[1] + 0.45 * raw_vy
        return vx, vy

    def _closest_containing_hand(
        self,
        point: Tuple[float, float],
        hands: Dict[str, HandDetection],
        margin_px: float,
    ) -> Optional[str]:
        best_side: Optional[str] = None
        best_dist = float("inf")
        for side, hand in hands.items():
            if hand.contains_point(point, margin_px=margin_px):
                dist = hand.distance_to(point)
                if dist < best_dist:
                    best_dist = dist
                    best_side = side
        return best_side

    def _classify_vertical_phase(
        self,
        vy: float,
        speed: float,
        in_hand: Optional[str],
    ) -> str:
        if in_hand is not None and speed < self.config.min_throw_speed_px_per_sec:
            return "held"
        if vy < self.config.min_upward_vy_px_per_sec:
            return "rising"
        if vy > abs(self.config.min_upward_vy_px_per_sec):
            return "falling"
        if speed > 40.0:
            return "apex"
        return "held" if in_hand is not None else "unknown"

    def _check_plausible_flight(self, hist: Deque[TrajectoryPoint]) -> bool:
        """Check whether recent airborne samples exhibit physically plausible juggling motion."""
        if len(hist) < 4:
            return True
        recent = list(hist)[-6:]
        # In image space (+y down), gravity causes vy to increase over time (ay >= -tolerance).
        vy_start = recent[0].vy
        vy_end = recent[-1].vy
        dt = recent[-1].timestamp - recent[0].timestamp
        if dt <= 1e-3:
            return True
        ay = (vy_end - vy_start) / dt
        # Reject impossible single-frame teleportation spikes while permitting occlusion recovery.
        max_implied_speed = max(
            math.hypot(recent[i].x - recent[i - 1].x, recent[i].y - recent[i - 1].y)
            / max(0.015, recent[i].timestamp - recent[i - 1].timestamp)
            for i in range(1, len(recent))
        )
        return ay > -2500.0 and max_implied_speed < 12000.0
