"""ByteTrack-style two-stage ball tracker with explicit 5-state lifecycle (TENTATIVE -> CONFIRMED -> OCCLUDED -> LOST -> REMOVED)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import TrackingConfig
from detection.ball_detector import BallDetection


class TrackLifecycleState(str, Enum):
    """Explicit 5-state lifecycle for each tracked ball."""

    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    REMOVED = "REMOVED"


@dataclass
class TrackedBall:
    """Public snapshot of a tracked juggling ball."""

    track_id: int
    lifecycle_state: TrackLifecycleState
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    radius: float
    velocity: Tuple[float, float]  # px / sec
    speed: float
    color_label: str
    detection_confidence: float
    confidence: float
    hits: int
    missed_frames: int
    is_confirmed: bool
    is_occluded: bool
    is_uncertain: bool
    is_predicted: bool
    mean_bgr: Tuple[int, int, int]
    temporal_consistency: float = 0.0
    appearance_consistency: float = 0.0
    event_confidence: float = 0.0
    predicted_center: Tuple[float, float] = (0.0, 0.0)
    observed_center: Optional[Tuple[float, float]] = None


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = max(1, aw * ah + bw * bh - inter)
    return float(inter) / float(union)


class _KalmanBallState:
    """Internal 2D parabolic Kalman filter state [x, y, vx, vy, ay] with ByteTrack lifecycle."""

    def __init__(
        self,
        track_id: int,
        detection: BallDetection,
        timestamp: float,
        config: TrackingConfig,
    ) -> None:
        self.track_id = track_id
        self.config = config
        self.lifecycle_state = TrackLifecycleState.TENTATIVE
        self.has_ever_confirmed = False

        # State vector: [x, y, vx, vy, ay]
        self.x = np.array(
            [detection.center[0], detection.center[1], 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        self.P = np.diag([25.0, 25.0, 4000.0, 4000.0, 50000.0])
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        r_var = config.kalman_measurement_noise**2
        self.R = np.diag([r_var, r_var])

        self.bbox = detection.bbox
        self.radius = detection.radius
        self._radius_ema = float(detection.radius)
        self._circularity_ema = float(detection.circularity) if detection.circularity > 0.0 else 0.75
        self._radius_stability = 1.0
        self._last_det_center = detection.center
        self._predicted_center = detection.center
        self._last_observed_center: Optional[Tuple[float, float]] = detection.center
        self._total_path_px = 0.0
        self.last_detection_conf = detection.confidence
        self.track_confidence = detection.confidence * 0.65
        self.mean_bgr = detection.mean_bgr
        self.color_votes: Dict[str, float] = {}
        self._vote_color(detection.color_label, detection.confidence)

        self.hits = 1
        self.consecutive_hits = 1
        self.missed_frames = 0
        self.last_timestamp = timestamp
        self.age_frames = 1
        self.updated_this_frame = True
        self.temporal_consistency = min(1.0, 1.0 / float(max(1, config.min_hits_to_confirm)))
        self.appearance_consistency = self._compute_appearance_consistency()

    def _vote_color(self, label: str, weight: float) -> None:
        if not label or label == "unknown":
            return
        for k in list(self.color_votes.keys()):
            self.color_votes[k] *= 0.90
        self.color_votes[label] = self.color_votes.get(label, 0.0) + max(0.1, weight)

    @property
    def color_label(self) -> str:
        if not self.color_votes:
            return "unknown"
        return max(self.color_votes.items(), key=lambda kv: kv[1])[0]

    def _compute_appearance_consistency(self) -> float:
        total_votes = sum(self.color_votes.values())
        if total_votes > 0.0:
            color_purity = max(self.color_votes.values()) / total_votes
        else:
            color_purity = 0.65
        shape_score = 0.55 + 0.45 * max(0.0, min(1.0, self._circularity_ema))
        app = 0.35 * color_purity + 0.35 * self._radius_stability + 0.30 * shape_score
        return float(max(0.0, min(1.0, app)))

    def predict(self, dt: float) -> Tuple[float, float]:
        dt = max(0.004, min(0.15, dt))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0, 0.0],
                [0.0, 1.0, 0.0, dt, 0.5 * dt * dt],
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, dt],
                [0.0, 0.0, 0.0, 0.0, 0.98],
            ],
            dtype=np.float64,
        )
        q_xy = self.config.kalman_process_noise * 8000.0
        q_ay = self.config.kalman_process_noise * 2_500_000.0
        Q = np.diag([
            0.25 * (dt**4) * q_xy + 1.0,
            0.25 * (dt**4) * q_xy + 1.0,
            (dt**2) * q_xy * 25.0,
            (dt**2) * q_xy * 25.0,
            (dt**2) * q_ay,
        ])

        self.x = F @ self.x
        self.x[4] = float(np.clip(self.x[4], 0.0, 18000.0))
        speed_now = math.hypot(float(self.x[2]), float(self.x[3]))
        if self.missed_frames > 0:
            if speed_now > 140.0 and self.missed_frames <= 4:
                if self.x[4] < 2200.0:
                    self.x[4] = 2200.0
            else:
                # Avoid downward gravity overshoot when a ball is held/paused behind a hand
                self.x[2] *= 0.88
                self.x[3] *= 0.88
                self.x[4] = 0.0
        self.x[1] = max(0.0, float(self.x[1]))
        self.P = F @ self.P @ F.T + Q
        self.age_frames += 1
        self.updated_this_frame = False
        self._predicted_center = (float(self.x[0]), float(self.x[1]))
        return self._predicted_center

    def update(
        self,
        detection: BallDetection,
        timestamp: float,
        inside_hand: bool = False,
    ) -> None:
        dt_obs = max(0.004, timestamp - self.last_timestamp) if self.hits > 0 else 0.033
        prev_det = self._last_det_center
        step_disp = math.hypot(detection.center[0] - prev_det[0], detection.center[1] - prev_det[1])
        self._total_path_px += step_disp
        self._last_det_center = detection.center
        self._last_observed_center = detection.center

        z = np.array([detection.center[0], detection.center[1]], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[4] = float(np.clip(self.x[4], 0.0, 18000.0))
        I = np.eye(5, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        # When raw ball displacement shows it is resting in a hand, clear free-fall gravity & catch overshoot
        obs_speed = math.hypot(detection.center[0] - prev_det[0], detection.center[1] - prev_det[1]) / dt_obs
        if obs_speed < 65.0 and self.missed_frames == 0:
            self.x[0] = 0.25 * self.x[0] + 0.75 * detection.center[0]
            self.x[1] = 0.25 * self.x[1] + 0.75 * detection.center[1]
            self.x[2] *= 0.20
            self.x[3] *= 0.20
            self.x[4] = 0.0

        self.bbox = detection.bbox
        rad_err = abs(float(detection.radius) - self._radius_ema) / max(6.0, self._radius_ema)
        self._radius_stability = 0.70 * self._radius_stability + 0.30 * max(0.2, 1.0 - rad_err)
        self._radius_ema = 0.75 * self._radius_ema + 0.25 * float(detection.radius)
        if detection.circularity > 0.0:
            self._circularity_ema = 0.75 * self._circularity_ema + 0.25 * float(detection.circularity)
        self.radius = 0.7 * self.radius + 0.3 * detection.radius
        self.last_detection_conf = detection.confidence
        # Track confidence accumulates evidence across frames rather than trusting single-frame detector raw scores
        hit_bonus = min(0.15, 0.04 * self.hits)
        self.track_confidence = min(0.99, 0.60 * self.track_confidence + 0.40 * detection.confidence + hit_bonus * 0.25)
        self.mean_bgr = detection.mean_bgr
        self._vote_color(detection.color_label, detection.confidence)
        self.hits += 1
        self.consecutive_hits += 1
        self.missed_frames = 0
        self.last_timestamp = timestamp
        self.updated_this_frame = True

        hit_ratio = float(self.hits) / max(1.0, float(self.age_frames))
        warmup_factor = min(1.0, float(self.hits) / float(max(1, self.config.min_hits_to_confirm)))
        self.temporal_consistency = float(max(0.0, min(1.0, hit_ratio * warmup_factor)))
        self.appearance_consistency = self._compute_appearance_consistency()

        moving_or_in_hand = inside_hand or (self._total_path_px >= 6.0)
        if (
            self.hits >= self.config.min_hits_to_confirm
            and self.track_confidence >= self.config.min_confirm_confidence
            and self.temporal_consistency >= self.config.min_temporal_consistency
            and self.appearance_consistency >= self.config.min_appearance_consistency
            and moving_or_in_hand
        ):
            self.lifecycle_state = TrackLifecycleState.CONFIRMED
            self.has_ever_confirmed = True
        elif self.has_ever_confirmed:
            self.lifecycle_state = TrackLifecycleState.CONFIRMED
        else:
            self.lifecycle_state = TrackLifecycleState.TENTATIVE

    def mark_missed(self, timestamp: float) -> None:
        self.missed_frames += 1
        self.consecutive_hits = 0
        self.updated_this_frame = False
        self._last_observed_center = None
        bw, bh = self.bbox[2], self.bbox[3]
        self.bbox = (int(self.x[0] - 0.5 * bw), int(self.x[1] - 0.5 * bh), bw, bh)
        self.track_confidence = max(0.08, self.track_confidence * 0.90)
        hit_ratio = float(self.hits) / max(1.0, float(self.age_frames))
        self.temporal_consistency = float(max(0.0, min(1.0, hit_ratio * 0.85 ** self.missed_frames)))
        self.last_timestamp = timestamp

        if not self.has_ever_confirmed:
            # Unconfirmed tentative noise expires quickly (never becomes OCCLUDED/CONFIRMED)
            if self.missed_frames > 2:
                self.lifecycle_state = TrackLifecycleState.REMOVED
        else:
            if self.missed_frames <= self.config.max_occluded_frames:
                self.lifecycle_state = TrackLifecycleState.OCCLUDED
            elif self.missed_frames <= self.config.max_lost_frames:
                self.lifecycle_state = TrackLifecycleState.LOST
            else:
                self.lifecycle_state = TrackLifecycleState.REMOVED

    def to_snapshot(self) -> TrackedBall:
        vx, vy = float(self.x[2]), float(self.x[3])
        is_pred = not self.updated_this_frame
        is_conf = self.has_ever_confirmed and self.lifecycle_state in (
            TrackLifecycleState.CONFIRMED,
            TrackLifecycleState.OCCLUDED,
        )
        ev_conf = (
            0.0
            if (is_pred or not is_conf)
            else min(
                0.99,
                0.42 * self.track_confidence + 0.30 * self.temporal_consistency + 0.28 * self.appearance_consistency,
            )
        )
        return TrackedBall(
            track_id=self.track_id,
            lifecycle_state=self.lifecycle_state,
            center=(float(self.x[0]), float(self.x[1])),
            bbox=self.bbox,
            radius=float(self.radius),
            velocity=(vx, vy),
            speed=float(math.hypot(vx, vy)),
            color_label=self.color_label,
            detection_confidence=float(self.last_detection_conf) if self.updated_this_frame else 0.0,
            confidence=float(self.track_confidence),
            hits=self.hits,
            missed_frames=self.missed_frames,
            is_confirmed=is_conf,
            is_occluded=self.lifecycle_state in (TrackLifecycleState.OCCLUDED, TrackLifecycleState.LOST),
            is_uncertain=self.missed_frames >= 2,
            is_predicted=is_pred,
            mean_bgr=self.mean_bgr,
            temporal_consistency=float(self.temporal_consistency),
            appearance_consistency=float(self.appearance_consistency),
            event_confidence=float(ev_conf),
            predicted_center=self._predicted_center,
            observed_center=self._last_observed_center,
        )


class BallTracker:
    """ByteTrack two-stage tracker: high-confidence Stage 1 + low-confidence Stage 2 recovery."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._tracks: List[_KalmanBallState] = []
        self._next_id = 1
        self._prev_timestamp: Optional[float] = None
        self.interruptions_last_step: int = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._prev_timestamp = None
        self.interruptions_last_step = 0

    def _point_in_any_hand(self, point: Tuple[float, float], hands: Optional[Dict[str, Any]]) -> bool:
        if not hands:
            return False
        for hand in hands.values():
            if hand.contains_point(point, margin_px=42.0):
                return True
        return False

    def _associate_subset(
        self,
        track_indices: List[int],
        det_indices: List[int],
        detections: List[BallDetection],
        predicted_centers: List[Tuple[float, float]],
        dt: float,
        stage_gate_scale: float = 1.0,
        timestamp: float = 0.0,
        hands: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Set[int], Set[int]]:
        matched_tracks: Set[int] = set()
        matched_dets: Set[int] = set()
        if not track_indices or not det_indices:
            return matched_tracks, matched_dets

        cost_matrix = np.full((len(track_indices), len(det_indices)), 1e6, dtype=np.float64)

        for r_i, t_idx in enumerate(track_indices):
            track = self._tracks[t_idx]
            px, py = predicted_centers[t_idx]
            vx, vy = float(track.x[2]), float(track.x[3])
            speed = math.hypot(vx, vy)
            early_boost = 1.60 if track.hits <= 2 else 1.0
            gate = self.config.max_association_distance_px * stage_gate_scale * early_boost * (1.0 + 0.16 * track.missed_frames)
            pred_bbox = (
                int(px - 0.5 * track.bbox[2]),
                int(py - 0.5 * track.bbox[3]),
                track.bbox[2],
                track.bbox[3],
            )

            for c_j, d_idx in enumerate(det_indices):
                det = detections[d_idx]
                dist_pred = math.hypot(det.center[0] - px, det.center[1] - py)
                if track.missed_frames > 0:
                    dist_last = math.hypot(
                        det.center[0] - track._last_det_center[0],
                        det.center[1] - track._last_det_center[1],
                    )
                    dist = min(dist_pred, dist_last * 1.15)
                else:
                    dist = dist_pred
                if dist > gate:
                    continue

                radius_ratio = det.radius / max(1.0, track.radius)
                if radius_ratio < 0.40 or radius_ratio > 2.15:
                    continue

                t_color = track.color_label
                d_color = det.color_label
                color_adj_penalty = 0.0
                if t_color != "unknown" and d_color != "unknown" and t_color != d_color:
                    pair = frozenset((t_color, d_color))
                    # Warm lighting/shadow shifts (e.g. orange <-> red or orange <-> yellow) stay trackable
                    if pair in (frozenset(("red", "orange")), frozenset(("orange", "yellow"))):
                        color_adj_penalty = 18.0
                    else:
                        # Distinct non-adjacent colors (e.g. red vs blue/green) do not hijack IDs
                        continue

                iou = _bbox_iou(pred_bbox, det.bbox)
                cost = dist + abs(det.radius - track.radius) * 1.1 - iou * 40.0 + color_adj_penalty
                if t_color != "unknown" and d_color == t_color:
                    cost -= 14.0
                elif t_color != "unknown" and d_color == "unknown":
                    cost += 20.0

                if track.hits >= 3 and speed > 90.0:
                    dx = det.center[0] - (px - vx * dt)
                    dy = det.center[1] - (py - vy * dt)
                    disp = math.hypot(dx, dy)
                    if disp > 8.0:
                        cos_sim = (dx * vx + dy * vy) / (disp * speed)
                        if cos_sim < -0.25:
                            cost += 45.0 * self.config.velocity_weight

                cost_matrix[r_i, c_j] = max(0.0, cost)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r_i, c_j in zip(row_ind, col_ind):
            if cost_matrix[r_i, c_j] < 1e5:
                t_idx = track_indices[r_i]
                d_idx = det_indices[c_j]
                det = detections[d_idx]
                self._tracks[t_idx].update(det, timestamp, inside_hand=self._point_in_any_hand(det.center, hands))
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)

        return matched_tracks, matched_dets

    def update(
        self,
        detections: List[BallDetection],
        timestamp: float,
        hands: Optional[Dict[str, Any]] = None,
    ) -> List[TrackedBall]:
        dt = (timestamp - self._prev_timestamp) if self._prev_timestamp is not None else (1.0 / 30.0)
        dt = max(0.004, min(0.15, dt))
        self._prev_timestamp = timestamp
        self.interruptions_last_step = 0

        predicted_centers: List[Tuple[float, float]] = [t.predict(dt) for t in self._tracks]

        # Partition detections by confidence (ByteTrack style)
        high_det_indices = [j for j, d in enumerate(detections) if d.confidence >= self.config.new_track_confidence]
        low_det_indices = [
            j
            for j, d in enumerate(detections)
            if self.config.recovery_confidence <= d.confidence < self.config.new_track_confidence
        ]

        # Stage 1A: High-confidence detections <-> Confirmed & Occluded tracks
        confirmed_pool = [
            i
            for i, t in enumerate(self._tracks)
            if t.lifecycle_state in (TrackLifecycleState.CONFIRMED, TrackLifecycleState.OCCLUDED)
        ]
        m_t1, m_d1 = self._associate_subset(
            confirmed_pool, high_det_indices, detections, predicted_centers, dt, stage_gate_scale=1.0, timestamp=timestamp, hands=hands
        )

        # Stage 1B: Remaining high-confidence detections <-> Tentative & Lost tracks
        rem_high = [j for j in high_det_indices if j not in m_d1]
        tentative_pool = [
            i
            for i, t in enumerate(self._tracks)
            if i not in m_t1 and t.lifecycle_state in (TrackLifecycleState.TENTATIVE, TrackLifecycleState.LOST)
        ]
        m_t2, m_d2 = self._associate_subset(
            tentative_pool, rem_high, detections, predicted_centers, dt, stage_gate_scale=1.0, timestamp=timestamp, hands=hands
        )

        matched_tracks = m_t1 | m_t2
        matched_dets = m_d1 | m_d2

        # Stage 2 (ByteTrack Recovery): Low-confidence detections <-> remaining Confirmed/Occluded/Lost tracks
        rem_active = [
            i
            for i, t in enumerate(self._tracks)
            if i not in matched_tracks and t.has_ever_confirmed
        ]
        if rem_active and low_det_indices:
            m_t3, m_d3 = self._associate_subset(
                rem_active, low_det_indices, detections, predicted_centers, dt, stage_gate_scale=0.85, timestamp=timestamp, hands=hands
            )
            matched_tracks |= m_t3
            matched_dets |= m_d3

        # Stage 3: Airborne unique-color occlusion recovery ONLY for confirmed fast tracks matched with high dets
        rem_high_after = [j for j in high_det_indices if j not in matched_dets]
        color_track_counts: Dict[str, int] = {}
        for t in self._tracks:
            if t.color_label != "unknown":
                color_track_counts[t.color_label] = color_track_counts.get(t.color_label, 0) + 1

        for j in rem_high_after:
            det = detections[j]
            if det.color_label == "unknown" or color_track_counts.get(det.color_label, 0) != 1:
                continue
            for i, track in enumerate(self._tracks):
                if (
                    i not in matched_tracks
                    and track.has_ever_confirmed
                    and track.color_label == det.color_label
                    and track.missed_frames > 0
                ):
                    speed = math.hypot(float(track.x[2]), float(track.x[3]))
                    radius_ratio = det.radius / max(1.0, track.radius)
                    if speed < 140.0 or radius_ratio < 0.60 or radius_ratio > 1.55:
                        continue
                    dx_pred = abs(det.center[0] - predicted_centers[i][0])
                    dist = math.hypot(det.center[0] - predicted_centers[i][0], det.center[1] - predicted_centers[i][1])
                    if dx_pred <= self.config.max_association_distance_px * 1.65 or dist <= self.config.max_association_distance_px * 2.4:
                        track.update(det, timestamp, inside_hand=self._point_in_any_hand(det.center, hands))
                        matched_tracks.add(i)
                        matched_dets.add(j)
                        break

        # Advance missed tracks along lifecycle (CONFIRMED -> OCCLUDED -> LOST -> REMOVED)
        surviving_tracks: List[_KalmanBallState] = []
        for idx, track in enumerate(self._tracks):
            if idx not in matched_tracks:
                if track.missed_frames == 0 and track.has_ever_confirmed:
                    self.interruptions_last_step += 1
                track.mark_missed(timestamp)
            if track.lifecycle_state != TrackLifecycleState.REMOVED:
                surviving_tracks.append(track)
        self._tracks = surviving_tracks

        # Spawn new TENTATIVE tracks strictly from unmatched HIGH-confidence detections only
        unmatched_high = [detections[j] for j in high_det_indices if j not in matched_dets]
        unmatched_high.sort(key=lambda d: d.confidence, reverse=True)
        for det in unmatched_high:
            if len(self._tracks) >= self.config.max_tracks:
                break
            merged = False
            for existing in self._tracks:
                dist = math.hypot(det.center[0] - existing.x[0], det.center[1] - existing.x[1])
                pair = frozenset((existing.color_label, det.color_label))
                same_or_adj = (
                    existing.color_label == det.color_label
                    or det.color_label == "unknown"
                    or existing.color_label == "unknown"
                    or pair in (frozenset(("red", "orange")), frozenset(("orange", "yellow")))
                )
                if dist < max(26.0, existing.radius * 1.5) and same_or_adj:
                    if not existing.updated_this_frame:
                        existing.update(det, timestamp, inside_hand=self._point_in_any_hand(det.center, hands))
                    merged = True
                    break
            if not merged:
                self._tracks.append(_KalmanBallState(self._next_id, det, timestamp, self.config))
                self._next_id += 1

        return [t.to_snapshot() for t in self._tracks]
