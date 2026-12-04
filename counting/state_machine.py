"""Explicit 7-state juggling round detection state machine with temporal validation and duplicate-event protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from config import CountingConfig
from detection.hand_detector import HandDetection
from tracking.ball_tracker import TrackedBall
from tracking.trajectory import BallTrajectoryState, TrajectoryPoint
from utils.metrics import RoundRecord


class RoundState(str, Enum):
    """Explicit states for one complete reference-ball juggling round."""

    IDLE = "IDLE"
    REFERENCE_BALL_IDENTIFIED = "REFERENCE_BALL_IDENTIFIED"
    FIRST_THROW_DETECTED = "FIRST_THROW_DETECTED"
    OPPOSITE_HAND_CATCH_CONFIRMED = "OPPOSITE_HAND_CATCH_CONFIRMED"
    RETURN_THROW_DETECTED = "RETURN_THROW_DETECTED"
    ORIGINAL_HAND_CATCH_CONFIRMED = "ORIGINAL_HAND_CATCH_CONFIRMED"
    ROUND_COMPLETED = "ROUND_COMPLETED"


@dataclass
class StateSnapshot:
    """Observable state of the round detection state machine."""

    state: RoundState
    round_count: int
    reference_ball_id: Optional[int]
    reference_color: str
    starting_hand: Optional[str]
    opposite_hand: Optional[str]
    current_ball_position: Optional[Tuple[float, float]]
    last_known_hand: Optional[str]
    first_throw_time: Optional[float]
    return_throw_time: Optional[float]
    last_counted_event_time: Optional[float]
    confidence: float
    is_uncertain: bool
    status_reason: str
    trajectory_history: List[TrajectoryPoint] = field(default_factory=list)


class RoundDetectionStateMachine:
    """Counts complete juggling rounds when a reference ball leaves and returns to its starting hand."""

    def __init__(self, config: CountingConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.state: RoundState = RoundState.IDLE
        self.round_count: int = 0
        self.reference_ball_id: Optional[int] = None
        self.reference_color: str = "unknown"
        self.starting_hand: Optional[str] = None
        self.current_ball_position: Optional[Tuple[float, float]] = None
        self.last_known_hand: Optional[str] = None
        self.state_entered_at: float = 0.0
        self.round_started_at: Optional[float] = None
        self.first_throw_time: Optional[float] = None
        self.opposite_catch_time: Optional[float] = None
        self.return_throw_time: Optional[float] = None
        self.last_counted_event_time: Optional[float] = None
        self.confidence: float = 0.0
        self.uncertain_frames: int = 0
        self.is_uncertain: bool = False
        self.status_reason: str = "Waiting for reference ball in hand"
        self.trajectory_history: List[TrajectoryPoint] = []
        self._first_flight_peak_y: Optional[float] = None
        self._return_flight_peak_y: Optional[float] = None
        self._counted_token: Optional[Tuple[int, float]] = None

    @property
    def opposite_hand(self) -> Optional[str]:
        if self.starting_hand == "left":
            return "right"
        if self.starting_hand == "right":
            return "left"
        return None

    def _enter_state(self, new_state: RoundState, timestamp: float, reason: str) -> None:
        self.state = new_state
        self.state_entered_at = timestamp
        self.status_reason = reason

    def _reset_to_idle(self, timestamp: float, reason: str) -> None:
        self.reference_ball_id = None
        self.reference_color = "unknown"
        self.starting_hand = None
        self.current_ball_position = None
        self.last_known_hand = None
        self.round_started_at = None
        self.first_throw_time = None
        self.opposite_catch_time = None
        self.return_throw_time = None
        self._first_flight_peak_y = None
        self._return_flight_peak_y = None
        self.trajectory_history = []
        self.uncertain_frames = 0
        self.is_uncertain = False
        self.confidence = 0.0
        self._enter_state(RoundState.IDLE, timestamp, reason)

    def update(
        self,
        tracks: List[TrackedBall],
        trajectories: Dict[int, BallTrajectoryState],
        hands: Dict[str, HandDetection],
        timestamp: float,
    ) -> Tuple[StateSnapshot, Optional[RoundRecord]]:
        """Advance state machine by one frame. Returns updated snapshot and optional RoundRecord."""
        emitted_record: Optional[RoundRecord] = None
        track_map: Dict[int, TrackedBall] = {t.track_id: t for t in tracks if t.is_confirmed}

        # Automatically advance ROUND_COMPLETED back to REFERENCE_BALL_IDENTIFIED for continuous rounds.
        if self.state == RoundState.ROUND_COMPLETED:
            if (
                self.reference_ball_id in track_map
                and self.starting_hand is not None
            ):
                self.round_started_at = timestamp
                self.first_throw_time = None
                self.opposite_catch_time = None
                self.return_throw_time = None
                self._first_flight_peak_y = None
                self._return_flight_peak_y = None
                self._enter_state(
                    RoundState.REFERENCE_BALL_IDENTIFIED,
                    timestamp,
                    f"Ready for next round (Ball #{self.reference_ball_id} in {self.starting_hand} hand)",
                )
            else:
                self._reset_to_idle(timestamp, "Round completed; re-acquiring reference ball")

        # Require hand evidence whenever we are not already mid-air; if hands vanish entirely, flag uncertainty.
        if not hands:
            self.uncertain_frames += 1
            self.is_uncertain = self.uncertain_frames > 3
            if self.state != RoundState.IDLE and self.uncertain_frames > self.config.max_uncertain_frames:
                self._reset_to_idle(timestamp, "Paused: hand detection lost")
                return self.snapshot(), None
        else:
            if self.state == RoundState.IDLE:
                self.uncertain_frames = 0
                self.is_uncertain = False

        # State: IDLE -> lock immediately onto first ball launched from a hand, or select a held ball
        if self.state == RoundState.IDLE:
            launched = self._select_launched_ball(track_map, trajectories)
            if launched is not None:
                ball, launch_hand = launched
                self.reference_ball_id = ball.track_id
                self.reference_color = ball.color_label
                self.starting_hand = launch_hand
                self.last_known_hand = launch_hand
                self.current_ball_position = ball.center
                self.round_started_at = timestamp
                self.first_throw_time = timestamp
                self._first_flight_peak_y = ball.center[1]
                self.uncertain_frames = 0
                self.is_uncertain = False
                traj = trajectories.get(ball.track_id)
                self.trajectory_history = list(traj.history) if traj else []
                self.confidence = self._compute_confidence(ball, hands, traj)
                self._enter_state(
                    RoundState.FIRST_THROW_DETECTED,
                    timestamp,
                    f"First throw detected: Ball #{ball.track_id} left {launch_hand} hand",
                )
                return self.snapshot(), None

            candidate = self._select_reference_ball(track_map, trajectories, hands)
            if candidate is not None:
                ball, hand_side = candidate
                self.reference_ball_id = ball.track_id
                self.reference_color = ball.color_label
                self.starting_hand = hand_side
                self.last_known_hand = hand_side
                self.current_ball_position = ball.center
                self.round_started_at = timestamp
                self.uncertain_frames = 0
                self.is_uncertain = False
                traj = trajectories.get(ball.track_id)
                self.trajectory_history = list(traj.history) if traj else []
                self.confidence = self._compute_confidence(ball, hands, traj)
                self._enter_state(
                    RoundState.REFERENCE_BALL_IDENTIFIED,
                    timestamp,
                    f"Tracking Ball #{ball.track_id} ({ball.color_label}) from {hand_side} hand",
                )
            return self.snapshot(), None

        # All active states require tracking the reference ball
        assert self.reference_ball_id is not None
        ref_ball = track_map.get(self.reference_ball_id)
        ref_traj = trajectories.get(self.reference_ball_id)

        if ref_ball is None or ref_traj is None:
            self.uncertain_frames += 1
            self.is_uncertain = True
            self.confidence = max(0.0, self.confidence * 0.9)
            if self.uncertain_frames > self.config.max_uncertain_frames:
                self._reset_to_idle(timestamp, "Paused: reference ball tracking lost")
            else:
                self.status_reason = f"Tracking uncertain ({self.uncertain_frames}/{self.config.max_uncertain_frames})"
            return self.snapshot(), None

        # Reference ball is visible (or briefly Kalman-coasted)
        if ref_ball.is_occluded:
            self.uncertain_frames += 1
            self.is_uncertain = self.uncertain_frames >= 2
        else:
            self.uncertain_frames = max(0, self.uncertain_frames - 1)
            self.is_uncertain = False

        if self.uncertain_frames > self.config.max_uncertain_frames:
            self._reset_to_idle(timestamp, "Paused: prolonged occlusion / uncertain tracking")
            return self.snapshot(), None

        self.current_ball_position = ref_ball.center
        self.trajectory_history = list(ref_traj.history)
        self.confidence = self._compute_confidence(ref_ball, hands, ref_traj)

        start_hand = self.starting_hand
        opp_hand = self.opposite_hand
        if start_hand is None or opp_hand is None:
            self._reset_to_idle(timestamp, "Invalid starting hand")
            return self.snapshot(), None

        in_cooldown = (
            self.last_counted_event_time is not None
            and (timestamp - self.last_counted_event_time) < self.config.round_cooldown_sec
        )

        # ------------------------------------------------------------------
        # 2. REFERENCE_BALL_IDENTIFIED -> FIRST_THROW_DETECTED
        # ------------------------------------------------------------------
        if self.state == RoundState.REFERENCE_BALL_IDENTIFIED:
            # If user has no fixed color preference and ANOTHER ball leaves a hand first, follow that launched ball!
            if not self.config.reference_color_preference and ref_traj.speed < 100.0:
                other_launched = self._select_launched_ball(track_map, trajectories, exclude_id=ref_ball.track_id)
                if other_launched is not None:
                    l_ball, l_hand = other_launched
                    self.reference_ball_id = l_ball.track_id
                    self.reference_color = l_ball.color_label
                    self.starting_hand = l_hand
                    self.last_known_hand = l_hand
                    self.first_throw_time = timestamp
                    self.round_started_at = timestamp
                    self._first_flight_peak_y = l_ball.center[1]
                    self._enter_state(
                        RoundState.FIRST_THROW_DETECTED,
                        timestamp,
                        f"First throw detected: Ball #{l_ball.track_id} left {l_hand} hand",
                    )
                    return self.snapshot(), None

            dwell_ok = (timestamp - self.state_entered_at) >= self.config.min_hand_dwell_sec
            released_from_start = ref_traj.released_from_hand == start_hand
            # Also detect release if ball was in start hand and exited zone with upward/cross velocity.
            start_hand_obj = hands.get(start_hand)
            exited_zone = (
                start_hand_obj is not None
                and not start_hand_obj.contains_point(ref_ball.center, margin_px=self.config.hand_proximity_margin_px)
                and (ref_traj.vertical_phase == "rising" or ref_traj.speed >= 120.0)
                and self.last_known_hand == start_hand
            )

            if dwell_ok and (released_from_start or exited_zone):
                self.first_throw_time = timestamp
                self.round_started_at = timestamp
                self._first_flight_peak_y = ref_ball.center[1]
                self._enter_state(
                    RoundState.FIRST_THROW_DETECTED,
                    timestamp,
                    f"First throw detected from {start_hand} hand",
                )
            elif ref_traj.current_hand == opp_hand and (timestamp - self.state_entered_at) > 1.5:
                # Ball somehow started sitting in opposite hand without a tracked throw; re-anchor cleanly.
                self.starting_hand = opp_hand
                self.last_known_hand = opp_hand
                self._enter_state(
                    RoundState.REFERENCE_BALL_IDENTIFIED,
                    timestamp,
                    f"Re-anchored Ball #{ref_ball.track_id} in {opp_hand} hand",
                )

        # ------------------------------------------------------------------
        # 3. FIRST_THROW_DETECTED -> OPPOSITE_HAND_CATCH_CONFIRMED
        # ------------------------------------------------------------------
        elif self.state == RoundState.FIRST_THROW_DETECTED:
            assert self.first_throw_time is not None
            flight_dt = timestamp - self.first_throw_time
            if self._first_flight_peak_y is None:
                self._first_flight_peak_y = ref_ball.center[1]
            else:
                self._first_flight_peak_y = min(self._first_flight_peak_y, ref_ball.center[1])

            if flight_dt > self.config.max_flight_duration_sec:
                self._reset_to_idle(timestamp, "First throw timed out (drop or tracking loss)")
                return self.snapshot(), None

            opp_hand_obj = hands.get(opp_hand)
            start_hand_obj = hands.get(start_hand)
            in_opp_zone = (
                opp_hand_obj is not None
                and opp_hand_obj.contains_point(ref_ball.center, margin_px=self.config.hand_proximity_margin_px)
            )
            # Also recognize fast opposite-hand scoop turnaround inside slightly wider pocket when descending/reversing
            in_opp_pocket_turn = (
                opp_hand_obj is not None
                and ref_traj.vertical_phase in ("held", "apex", "falling", "rising")
                and opp_hand_obj.contains_point(ref_ball.center, margin_px=self.config.hand_proximity_margin_px * 1.45)
                and flight_dt >= self.config.min_flight_duration_sec * 1.5
            )
            caught_opp = (not ref_ball.is_predicted) and (
                ref_ball.confidence >= self.config.min_event_confidence
            ) and (
                ref_traj.caught_by_hand == opp_hand
                or ref_traj.current_hand == opp_hand
                or in_opp_zone
                or in_opp_pocket_turn
            )
            hand_sep_ok = (
                start_hand_obj is None
                or opp_hand_obj is None
                or start_hand_obj.distance_to(opp_hand_obj.palm_center) >= self.config.min_hand_separation_px
            )
            arc_ok = True
            if self.config.require_upward_arc_or_crossing and start_hand_obj is not None and self._first_flight_peak_y is not None:
                arc_ok = (start_hand_obj.palm_center[1] - self._first_flight_peak_y) >= self.config.min_arc_rise_px

            if (
                caught_opp
                and hand_sep_ok
                and arc_ok
                and flight_dt >= self.config.min_flight_duration_sec
                and ref_traj.is_plausible_flight
            ):
                self.opposite_catch_time = timestamp
                self.last_known_hand = opp_hand
                self._enter_state(
                    RoundState.OPPOSITE_HAND_CATCH_CONFIRMED,
                    timestamp,
                    f"Ball caught by {opp_hand} hand (halfway; awaiting return)",
                )
            elif (
                (ref_traj.caught_by_hand == start_hand or ref_traj.current_hand == start_hand)
                and flight_dt < self.config.min_round_duration_sec
            ):
                # Ball never reached opposite hand (same-hand toss or boundary jitter) -> do NOT count!
                self.first_throw_time = None
                self.last_known_hand = start_hand
                self._enter_state(
                    RoundState.REFERENCE_BALL_IDENTIFIED,
                    timestamp,
                    "Returned to starting hand without opposite-hand catch (not counted)",
                )

        # ------------------------------------------------------------------
        # 4. OPPOSITE_HAND_CATCH_CONFIRMED -> RETURN_THROW_DETECTED
        # ------------------------------------------------------------------
        elif self.state == RoundState.OPPOSITE_HAND_CATCH_CONFIRMED:
            dwell_dt = timestamp - self.state_entered_at
            if dwell_dt > self.config.max_flight_duration_sec * 1.5:
                # Juggler paused holding the ball in the opposite hand; wait safely or reset without counting.
                self._reset_to_idle(timestamp, "Paused in opposite hand; round aborted")
                return self.snapshot(), None

            opp_hand_obj = hands.get(opp_hand)
            released_from_opp = ref_traj.released_from_hand == opp_hand
            exited_opp_zone = (
                opp_hand_obj is not None
                and not opp_hand_obj.contains_point(ref_ball.center, margin_px=self.config.hand_proximity_margin_px)
                and (ref_traj.vertical_phase == "rising" or ref_traj.speed >= 120.0)
            )

            if dwell_dt >= self.config.min_opposite_dwell_sec and (released_from_opp or exited_opp_zone):
                self.return_throw_time = timestamp
                self._return_flight_peak_y = ref_ball.center[1]
                self._enter_state(
                    RoundState.RETURN_THROW_DETECTED,
                    timestamp,
                    f"Return throw detected from {opp_hand} hand",
                )

        # ------------------------------------------------------------------
        # 5. RETURN_THROW_DETECTED -> ORIGINAL_HAND_CATCH_CONFIRMED -> ROUND_COMPLETED
        # ------------------------------------------------------------------
        elif self.state == RoundState.RETURN_THROW_DETECTED:
            assert self.return_throw_time is not None
            return_dt = timestamp - self.return_throw_time
            total_dt = timestamp - (self.first_throw_time or timestamp)
            if self._return_flight_peak_y is None:
                self._return_flight_peak_y = ref_ball.center[1]
            else:
                self._return_flight_peak_y = min(self._return_flight_peak_y, ref_ball.center[1])

            if return_dt > self.config.max_flight_duration_sec:
                self._reset_to_idle(timestamp, "Return throw timed out (drop or tracking loss)")
                return self.snapshot(), None

            start_hand_obj = hands.get(start_hand)
            opp_hand_obj = hands.get(opp_hand)
            in_start_zone = (
                start_hand_obj is not None
                and start_hand_obj.contains_point(ref_ball.center, margin_px=self.config.hand_proximity_margin_px)
            )
            caught_start = (
                (not ref_ball.is_predicted)
                and (not ref_ball.is_uncertain)
                and (not ref_ball.is_occluded)
                and ref_ball.confidence >= self.config.min_event_confidence
                and ref_ball.event_confidence >= self.config.min_event_confidence
                and (
                    ref_traj.caught_by_hand == start_hand or ref_traj.current_hand == start_hand or in_start_zone
                )
            )
            return_arc_ok = True
            if self.config.require_upward_arc_or_crossing and opp_hand_obj is not None and self._return_flight_peak_y is not None:
                return_arc_ok = (opp_hand_obj.palm_center[1] - self._return_flight_peak_y) >= self.config.min_arc_rise_px

            if (
                caught_start
                and return_arc_ok
                and return_dt >= self.config.min_flight_duration_sec
                and total_dt >= self.config.min_round_duration_sec
                and not in_cooldown
                and ref_traj.is_plausible_flight
            ):
                event_token = (self.reference_ball_id, round(self.return_throw_time, 3))
                if self._counted_token != event_token:
                    self._counted_token = event_token
                    self.last_known_hand = start_hand
                    self._enter_state(
                        RoundState.ORIGINAL_HAND_CATCH_CONFIRMED,
                        timestamp,
                        f"Original {start_hand} hand catch confirmed",
                    )
                    self.round_count += 1
                    self.last_counted_event_time = timestamp
                    self._enter_state(
                        RoundState.ROUND_COMPLETED,
                        timestamp,
                        f"Round #{self.round_count} completed ({start_hand} -> {opp_hand} -> {start_hand})",
                    )
                    emitted_record = RoundRecord(
                        round_index=self.round_count,
                        reference_ball_id=self.reference_ball_id,
                        ball_color=self.reference_color,
                        starting_hand=start_hand,
                        duration_sec=round(total_dt, 3),
                        confidence=round(self.confidence, 3),
                        timestamp_sec=round(timestamp, 3),
                    )
            elif (
                (ref_traj.caught_by_hand == opp_hand or ref_traj.current_hand == opp_hand)
                and return_dt < self.config.min_flight_duration_sec * 1.5
                and ref_traj.speed < 120.0
            ):
                # False throw jitter back into opposite hand; wait in OPPOSITE_HAND_CATCH_CONFIRMED.
                self.return_throw_time = None
                self._enter_state(
                    RoundState.OPPOSITE_HAND_CATCH_CONFIRMED,
                    timestamp,
                    f"Ball settled back in {opp_hand} hand",
                )

        return self.snapshot(), emitted_record

    def _select_launched_ball(
        self,
        track_map: Dict[int, TrackedBall],
        trajectories: Dict[int, BallTrajectoryState],
        exclude_id: Optional[int] = None,
    ) -> Optional[Tuple[TrackedBall, str]]:
        """Lock onto the first ball that just left a hand and launched into the air."""
        pref = (self.config.reference_color_preference or "").lower().strip()
        best: Optional[Tuple[float, TrackedBall, str]] = None
        for track_id, ball in track_map.items():
            if exclude_id is not None and track_id == exclude_id:
                continue
            if ball.confidence < self.config.min_event_confidence or ball.is_predicted:
                continue
            if pref and ball.color_label != pref:
                continue
            traj = trajectories.get(track_id)
            if traj is None:
                continue
            launch_hand: Optional[str] = traj.released_from_hand
            if (
                launch_hand is None
                and traj.last_hand is not None
                and traj.current_hand is None
                and (traj.vertical_phase == "rising" or traj.speed >= 120.0)
            ):
                launch_hand = traj.last_hand
            if launch_hand is None:
                continue
            score = ball.confidence + (0.4 if traj.released_from_hand else 0.0)
            if best is None or score > best[0]:
                best = (score, ball, launch_hand)
        return (best[1], best[2]) if best is not None else None

    def _select_reference_ball(
        self,
        track_map: Dict[int, TrackedBall],
        trajectories: Dict[int, BallTrajectoryState],
        hands: Dict[str, HandDetection],
    ) -> Optional[Tuple[TrackedBall, str]]:
        """Choose a reliable reference ball currently held in a detected hand."""
        candidates: List[Tuple[float, TrackedBall, str]] = []
        pref = (self.config.reference_color_preference or "").lower().strip()

        for track_id, ball in track_map.items():
            if ball.confidence < self.config.min_reference_confidence or ball.is_occluded or ball.is_predicted:
                continue
            traj = trajectories.get(track_id)
            if traj is None:
                continue

            # Determine if ball is cleanly in a hand zone
            hand_side: Optional[str] = traj.current_hand
            if hand_side is None:
                best_d = float("inf")
                for side, hand in hands.items():
                    if hand.contains_point(ball.center, margin_px=self.config.hand_proximity_margin_px):
                        d = hand.distance_to(ball.center)
                        if d < best_d:
                            best_d = d
                            hand_side = side

            if hand_side is None:
                continue

            score = ball.confidence * 2.0
            if pref and ball.color_label == pref:
                score += 2.5
            elif ball.color_label == "red":
                score += 0.35
            if ball.hits >= 3:
                score += 0.3
            candidates.append((score, ball, hand_side))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_ball, best_hand = candidates[0]
        return best_ball, best_hand

    def _compute_confidence(
        self,
        ball: TrackedBall,
        hands: Dict[str, HandDetection],
        traj: Optional[BallTrajectoryState],
    ) -> float:
        hand_conf = (
            sum(h.confidence for h in hands.values()) / max(1, len(hands))
            if hands
            else 0.25
        )
        plausibility = 1.0 if (traj is None or traj.is_plausible_flight) else 0.55
        occlusion_penalty = max(0.3, 1.0 - 0.08 * ball.missed_frames)
        conf = (0.48 * ball.confidence + 0.32 * hand_conf + 0.20 * plausibility) * occlusion_penalty
        return max(0.0, min(0.99, conf))

    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            state=self.state,
            round_count=self.round_count,
            reference_ball_id=self.reference_ball_id,
            reference_color=self.reference_color,
            starting_hand=self.starting_hand,
            opposite_hand=self.opposite_hand,
            current_ball_position=self.current_ball_position,
            last_known_hand=self.last_known_hand,
            first_throw_time=self.first_throw_time,
            return_throw_time=self.return_throw_time,
            last_counted_event_time=self.last_counted_event_time,
            confidence=self.confidence,
            is_uncertain=self.is_uncertain,
            status_reason=self.status_reason,
            trajectory_history=list(self.trajectory_history),
        )
