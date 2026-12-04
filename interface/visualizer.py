"""Clean debug and live visualization for JuggleCount AI."""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from config import AppConfig, DEFAULT_BALL_COLORS
from counting.round_detector import PipelineOutput
from counting.state_machine import RoundState
from detection.hand_detector import HAND_CONNECTIONS
from tracking.ball_tracker import TrackLifecycleState


_LETTER_TAGS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_REF_GOLD_BGR: Tuple[int, int, int] = (20, 190, 255)
_REF_TRAIL_BGR: Tuple[int, int, int] = (40, 210, 255)
_REF_UNCERTAIN_BGR: Tuple[int, int, int] = (0, 165, 255)


class FrameVisualizer:
    """Renders confirmed tracks, tentative boxes, predicted positions, trails, and optional rejections."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._round_flash_until: float = 0.0
        self._last_flash_round: int = 0

    def _color_for_ball(self, color_label: str, track_id: int) -> Tuple[int, int, int]:
        if color_label in DEFAULT_BALL_COLORS:
            return DEFAULT_BALL_COLORS[color_label].bgr_display
        palette = (
            (68, 68, 239),
            (246, 130, 59),
            (129, 185, 16),
            (11, 185, 245),
            (239, 102, 168),
        )
        return palette[(track_id - 1) % len(palette)]

    def render(self, frame: np.ndarray, output: PipelineOutput, fps: float) -> np.ndarray:
        canvas = frame.copy()
        snap = output.state_snapshot

        if output.new_round is not None:
            self._round_flash_until = output.timestamp + 0.9
            self._last_flash_round = output.new_round.round_index

        # 1. Debug-only ROI boundary & candidate rejection diagnostics (Red)
        if self.config.debug_detection_mode and output.active_roi != (0, 0, 0, 0):
            rx1, ry1, rx2, ry2 = output.active_roi
            _draw_dashed_rect(canvas, (rx1, ry1), (rx2, ry2), (210, 180, 40), thickness=1, dash_len=10)
            _draw_pill(
                canvas,
                f"ACTIVE ROI ({self.config.detection.roi_mode})",
                (rx1 + 6, max(24, ry1 + 22)),
                (210, 180, 40),
                scale=0.38,
            )

        if self.config.debug_detection_mode or self.config.show_rejected_debug:
            for rej in output.rejected_candidates[:20]:
                rx, ry, rw, rh = rej.bbox
                _draw_dashed_rect(canvas, (rx, ry), (rx + rw, ry + rh), (65, 65, 230), thickness=1, dash_len=5)
                _draw_pill(
                    canvas,
                    f"REJ: {rej.reason}",
                    (rx, min(canvas.shape[0] - 6, ry + rh + 14)),
                    (65, 65, 230),
                    scale=0.38,
                )

        # 2. Preserved MediaPipe Left / Right Hand visualization
        for side, hand in output.hands.items():
            hand_color = (239, 70, 217) if side == "left" else (248, 189, 56)
            hx, hy, hw, hh = hand.bbox

            if self.config.debug_detection_mode and self.config.show_hand_zones:
                overlay = canvas.copy()
                cv2.circle(
                    overlay,
                    (int(hand.palm_center[0]), int(hand.palm_center[1])),
                    int(hand.zone_radius),
                    hand_color,
                    1,
                    cv2.LINE_AA,
                )
                cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0, canvas)

            if self.config.debug_detection_mode:
                thickness = 1 if hand.is_coasted else 2
                cv2.rectangle(canvas, (hx, hy), (hx + hw, hy + hh), hand_color, thickness, cv2.LINE_AA)

            if self.config.show_hand_landmarks and hand.landmarks_px:
                for i, j in HAND_CONNECTIONS:
                    if i < len(hand.landmarks_px) and j < len(hand.landmarks_px):
                        cv2.line(canvas, hand.landmarks_px[i], hand.landmarks_px[j], hand_color, 1, cv2.LINE_AA)
                for px, py in hand.landmarks_px:
                    cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

            if self.config.debug_detection_mode:
                tag = f"{side.capitalize()} Hand" + (" (coast)" if hand.is_coasted else "")
                _draw_pill(canvas, tag, (hx, max(22, hy - 8)), hand_color)
            elif self.config.show_hand_landmarks:
                _draw_pill(canvas, side[0].upper(), (hx, max(22, hy - 8)), hand_color, scale=0.38)

        # 3. Trajectory trails for confirmed tracks (reference ball highlighted bright gold)
        if self.config.show_trajectories:
            for track in output.tracks:
                if not track.is_confirmed:
                    continue
                traj = output.trajectories.get(track.track_id)
                if traj is None or len(traj.history) < 2:
                    continue
                is_ref_traj = snap.reference_ball_id is not None and track.track_id == snap.reference_ball_id
                base_col = _REF_TRAIL_BGR if is_ref_traj else self._color_for_ball(track.color_label, track.track_id)
                pts = traj.history[-24:] if is_ref_traj else traj.history[-16:]
                for idx in range(1, len(pts)):
                    alpha = idx / len(pts)
                    p1 = (int(pts[idx - 1].x), int(pts[idx - 1].y))
                    p2 = (int(pts[idx].x), int(pts[idx].y))
                    if is_ref_traj:
                        col = tuple(int(c * (0.55 + 0.45 * alpha)) for c in base_col)
                        cv2.line(canvas, p1, p2, col, 3, cv2.LINE_AA)
                    else:
                        col = tuple(int(c * (0.35 + 0.45 * alpha)) for c in base_col)
                        if idx % 2 == 0:
                            cv2.line(canvas, p1, p2, col, 1, cv2.LINE_AA)

        # 4. Tracks: highlight ONLY the counting engine's reference ball in Normal Mode; keep full IDs/stats in Debug Mode
        ref_drawn = False
        for track in output.tracks:
            bx, by, bw, bh = track.bbox
            bgr = self._color_for_ball(track.color_label, track.track_id)
            is_ref = snap.reference_ball_id is not None and track.track_id == snap.reference_ball_id
            ref_uncertain = is_ref and (track.is_uncertain or track.is_occluded or track.is_predicted or snap.is_uncertain)
            letter = _LETTER_TAGS[(track.track_id - 1) % len(_LETTER_TAGS)]

            if track.lifecycle_state == TrackLifecycleState.TENTATIVE:
                if self.config.debug_detection_mode:
                    _draw_dashed_rect(canvas, (bx, by), (bx + bw, by + bh), (60, 185, 245), thickness=1)
                    _draw_pill(
                        canvas,
                        f"TENT #{track.track_id} ({track.hits}/{self.config.tracking.min_hits_to_confirm}) det:{track.detection_confidence:.2f} trk:{track.confidence:.2f}",
                        (bx, max(24, by - 8)),
                        (60, 185, 245),
                        scale=0.39,
                    )
                continue

            if track.is_predicted or track.lifecycle_state in (TrackLifecycleState.OCCLUDED, TrackLifecycleState.LOST):
                if is_ref:
                    ref_drawn = True
                    _draw_dashed_rect(canvas, (bx, by), (bx + bw, by + bh), _REF_UNCERTAIN_BGR, thickness=3, dash_len=7)
                    cx_i, cy_i = int(round(track.center[0])), int(round(track.center[1]))
                    cv2.drawMarker(canvas, (cx_i, cy_i), _REF_UNCERTAIN_BGR, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                    if self.config.debug_detection_mode:
                        label = f"REF PRED #{track.track_id} ({track.lifecycle_state.value} miss={track.missed_frames} trk:{track.confidence:.2f})"
                        _draw_pill(canvas, label, (bx, max(24, by - 8)), _REF_UNCERTAIN_BGR, scale=0.40)
                    else:
                        _draw_pill(canvas, "COUNTING BALL (UNCERTAIN)", (bx, max(24, by - 8)), _REF_UNCERTAIN_BGR, scale=0.40)
                elif self.config.debug_detection_mode:
                    _draw_dashed_rect(canvas, (bx, by), (bx + bw, by + bh), (235, 190, 50), thickness=2)
                    cx_i, cy_i = int(round(track.center[0])), int(round(track.center[1]))
                    cv2.drawMarker(canvas, (cx_i, cy_i), (235, 190, 50), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
                    label = f"PRED #{track.track_id} ({track.lifecycle_state.value} miss={track.missed_frames} trk:{track.confidence:.2f})"
                    _draw_pill(canvas, label, (bx, max(24, by - 8)), (235, 190, 50), scale=0.40)
                continue

            # Confirmed actual detection
            if is_ref:
                ref_drawn = True
                box_col = _REF_UNCERTAIN_BGR if ref_uncertain else _REF_GOLD_BGR
                if ref_uncertain:
                    _draw_dashed_rect(canvas, (bx, by), (bx + bw, by + bh), box_col, thickness=3, dash_len=8)
                else:
                    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), box_col, 4, cv2.LINE_AA)
                obs_i = (int(round(track.center[0])), int(round(track.center[1])))
                cv2.circle(canvas, obs_i, 4, box_col, -1, cv2.LINE_AA)
            else:
                box_col = bgr
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), box_col, 2 if self.config.debug_detection_mode else 1, cv2.LINE_AA)
                obs_i = (int(round(track.center[0])), int(round(track.center[1])))
                cv2.circle(canvas, obs_i, 2, box_col, -1, cv2.LINE_AA)

            # Debug Mode: show Predicted vs Observed position marker
            if self.config.debug_detection_mode and track.observed_center is not None:
                pred_i = (int(round(track.predicted_center[0])), int(round(track.predicted_center[1])))
                if math.hypot(pred_i[0] - obs_i[0], pred_i[1] - obs_i[1]) >= 2.0:
                    cv2.line(canvas, pred_i, obs_i, (235, 220, 60), 1, cv2.LINE_AA)
                cv2.drawMarker(canvas, pred_i, (235, 220, 60), cv2.MARKER_DIAMOND, 9, 1, cv2.LINE_AA)

            if self.config.debug_detection_mode:
                prefix = "REF " if is_ref else ""
                label = (
                    f"{prefix}{letter} #{track.track_id} | "
                    f"det:{track.detection_confidence:.2f} trk:{track.confidence:.2f} app:{track.appearance_consistency:.2f}"
                )
                _draw_pill(canvas, label, (bx, max(24, by - 8)), box_col, scale=0.45)
            elif is_ref:
                ref_label = "COUNTING BALL (UNCERTAIN)" if ref_uncertain else "COUNTING BALL"
                _draw_pill(canvas, ref_label, (bx, max(24, by - 8)), box_col, scale=0.41)

        if snap.reference_ball_id is not None and not ref_drawn and snap.is_uncertain and snap.current_ball_position is not None:
            ux, uy = int(round(snap.current_ball_position[0])), int(round(snap.current_ball_position[1]))
            cv2.drawMarker(canvas, (ux, uy), _REF_UNCERTAIN_BGR, cv2.MARKER_DIAMOND, 18, 2, cv2.LINE_AA)
            _draw_pill(
                canvas,
                "COUNTING BALL (UNCERTAIN)",
                (max(4, ux - 70), max(24, uy - 18)),
                _REF_UNCERTAIN_BGR,
                scale=0.40,
            )

        # 5. Clean debug HUD (bottom-left in Debug Mode so top corner pills & ROI never overlap)
        if self.config.debug_detection_mode and self.config.show_debug_hud:
            confirmed_n = sum(1 for t in output.tracks if t.lifecycle_state == TrackLifecycleState.CONFIRMED)
            occluded_n = sum(
                1 for t in output.tracks if t.lifecycle_state in (TrackLifecycleState.OCCLUDED, TrackLifecycleState.LOST)
            )
            tentative_n = sum(1 for t in output.tracks if t.lifecycle_state == TrackLifecycleState.TENTATIVE)
            hud_text = (
                f"FPS: {fps:.1f} | Lat: {output.latency_ms:.1f}ms | "
                f"Conf: {confirmed_n} Occ: {occluded_n} Tent: {tentative_n} | {snap.state.value}"
            )
            bar_w = min(canvas.shape[1] - 20, 680)
            y1 = max(10, canvas.shape[0] - 40)
            y2 = y1 + 30
            cv2.rectangle(canvas, (10, y1), (10 + bar_w, y2), (17, 24, 39), -1)
            cv2.rectangle(canvas, (10, y1), (10 + bar_w, y2), (55, 65, 81), 1)
            cv2.putText(canvas, hud_text, (18, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (229, 231, 235), 1, cv2.LINE_AA)

        # 6. Round completion banner flash (Debug Mode only — Normal Mode uses the crisp floating UI counter animation)
        if self.config.debug_detection_mode and (
            output.timestamp <= self._round_flash_until or snap.state == RoundState.ROUND_COMPLETED
        ):
            msg = f"+1 ROUND COMPLETED (Total: {self._last_flash_round or snap.round_count})"
            tw = min(canvas.shape[1] - 40, 420)
            x1 = max(20, (canvas.shape[1] - tw) // 2)
            cv2.rectangle(canvas, (x1, 14), (x1 + tw, 50), (16, 120, 80), -1)
            cv2.rectangle(canvas, (x1, 14), (x1 + tw, 50), (129, 235, 180), 2)
            cv2.putText(canvas, msg, (x1 + 18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        return canvas


def _draw_pill(
    img: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    bgr: Tuple[int, int, int],
    scale: float = 0.45,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = origin
    x = max(4, min(img.shape[1] - tw - 14, x))
    y = max(th + 8, y)
    cv2.rectangle(img, (x, y - th - 7), (x + tw + 10, y + 3), (15, 23, 42), -1)
    cv2.rectangle(img, (x, y - th - 7), (x + tw + 10, y + 3), bgr, 1)
    cv2.putText(img, text, (x + 5, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (243, 244, 246), 1, cv2.LINE_AA)


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for p_start, p_end in edges:
        dist = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
        steps = max(1, int(dist / max(2, dash_len)))
        for s in range(0, steps, 2):
            t1 = s / steps
            t2 = min(1.0, (s + 1) / steps)
            a = (int(p_start[0] + (p_end[0] - p_start[0]) * t1), int(p_start[1] + (p_end[1] - p_start[1]) * t1))
            b = (int(p_start[0] + (p_end[0] - p_start[0]) * t2), int(p_start[1] + (p_end[1] - p_start[1]) * t2))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
