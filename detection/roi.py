"""Active juggling Region-of-Interest (ROI) and stationary background suppression."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import DetectionConfig
from detection.ball_detector import BallDetection, DetectionResult, RejectedCandidate
from detection.hand_detector import HandDetection


def compute_active_roi(
    frame_shape: Tuple[int, ...],
    config: DetectionConfig,
    hands: Optional[Dict[str, HandDetection]] = None,
    known_centers: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[int, int, int, int]:
    """Compute pixel ROI (x1, y1, x2, y2) covering active hand zones and juggling arc headroom."""
    fh, fw = frame_shape[:2]
    if (not config.roi_enabled) or (config.roi_mode or "off").lower().strip() == "off":
        return (0, 0, fw, fh)

    nx1, ny1, nx2, ny2 = config.roi_norm_box
    mx1 = max(0, min(fw - 2, int(round(nx1 * fw))))
    my1 = max(0, min(fh - 2, int(round(ny1 * fh))))
    mx2 = max(mx1 + 2, min(fw, int(round(nx2 * fw))))
    my2 = max(my1 + 2, min(fh, int(round(ny2 * fh))))

    mode = (config.roi_mode or "adaptive").lower().strip()
    if mode == "manual" or not hands:
        if known_centers:
            xs = [c[0] for c in known_centers]
            ys = [c[1] for c in known_centers]
            mx1 = max(0, min(mx1, int(min(xs) - 90)))
            my1 = max(0, min(my1, int(min(ys) - 90)))
            mx2 = min(fw, max(mx2, int(max(xs) + 90)))
            my2 = min(fh, max(my2, int(max(ys) + 90)))
        return (mx1, my1, mx2, my2)

    hand_xs = [h.palm_center[0] for h in hands.values()]
    hand_ys = [h.palm_center[1] for h in hands.values()]
    hand_radii = [h.zone_radius for h in hands.values()]
    max_zr = max(hand_radii) if hand_radii else 90.0

    pad_x = max(120.0, config.roi_hand_expand_x * fw)
    min_half_w = max(240.0, 0.30 * fw)
    cx_hands = 0.5 * (min(hand_xs) + max(hand_xs))

    x1 = min(min(hand_xs) - pad_x, cx_hands - min_half_w)
    x2 = max(max(hand_xs) + pad_x, cx_hands + min_half_w)
    y1 = min(hand_ys) - max(180.0, config.roi_top_headroom * fh)
    y2 = max(hand_ys) + max(95.0, max_zr * 1.45, 0.15 * fh)

    # Never crop out balls already tracked in flight
    if known_centers:
        for bx, by in known_centers:
            x1 = min(x1, bx - 90.0)
            y1 = min(y1, by - 90.0)
            x2 = max(x2, bx + 90.0)
            y2 = max(y2, by + 90.0)

    ix1 = max(0, min(fw - 2, int(round(x1))))
    iy1 = max(0, min(fh - 2, int(round(y1))))
    ix2 = max(ix1 + 2, min(fw, int(round(x2))))
    iy2 = max(iy1 + 2, min(fh, int(round(y2))))
    return (ix1, iy1, ix2, iy2)


@dataclass
class _StaticCandidateSlot:
    cx: float
    cy: float
    radius: float
    streak: int
    last_frame: int


class StationaryBackgroundSuppressor:
    """Filters persistent stationary scenery false positives outside hand zones while sparing held balls."""

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        self._bg_small: Optional[np.ndarray] = None
        self._slots: List[_StaticCandidateSlot] = []
        self._frame_idx: int = 0

    def reset(self) -> None:
        self._bg_small = None
        self._slots.clear()
        self._frame_idx = 0

    def filter_detections(
        self,
        frame: np.ndarray,
        det_result: DetectionResult,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> Tuple[DetectionResult, Tuple[int, int, int, int]]:
        """Apply ROI gating, soft appearance scoring, and stationary scenery suppression."""
        self._frame_idx += 1
        fh, fw = frame.shape[:2]
        roi = compute_active_roi(frame.shape, self.config, hands=hands, known_centers=known_centers)
        rx1, ry1, rx2, ry2 = roi

        # Fast 160x90 grayscale EMA background model (~0.15 ms)
        sw, sh = 160, 90
        gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        if self._bg_small is None or self._bg_small.shape != gray_small.shape:
            self._bg_small = gray_small.copy()
            diff_small = np.zeros_like(gray_small)
        else:
            diff_small = np.abs(gray_small - self._bg_small)
            self._bg_small = 0.96 * self._bg_small + 0.04 * gray_small

        sx = sw / max(1.0, float(fw))
        sy = sh / max(1.0, float(fh))

        kept: List[BallDetection] = []
        rejected: List[RejectedCandidate] = list(det_result.rejected)

        # Prune stale stationary slots
        self._slots = [s for s in self._slots if (self._frame_idx - s.last_frame) <= 4]

        for det in det_result.accepted:
            cx, cy = det.center
            in_roi = (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)
            inside_hand = False
            if hands:
                for hand in hands.values():
                    if hand.contains_point((cx, cy), margin_px=42.0):
                        inside_hand = True
                        break

            # 1. Configurable ROI gating (never drops balls inside hands)
            if not in_roi and not inside_hand:
                rejected.append(
                    RejectedCandidate(
                        bbox=det.bbox,
                        center=det.center,
                        radius=det.radius,
                        color_label=det.color_label,
                        reason="outside_roi",
                    )
                )
                continue

            # 2. Soft circularity/compactness enrichment (never rejects held/blurred balls)
            if det.circularity <= 0.0:
                bx, by, bw, bh = det.bbox
                ar = max(bw, bh) / max(1.0, float(min(bw, bh)))
                # Elliptical blur-friendly soft circularity approximation from aspect ratio
                soft_circ = max(0.35, min(0.95, 1.0 - 0.18 * max(0.0, ar - 1.15)))
                det = BallDetection(
                    bbox=det.bbox,
                    center=det.center,
                    radius=det.radius,
                    confidence=det.confidence,
                    color_label=det.color_label,
                    detector_source=det.detector_source,
                    area=det.area,
                    mean_bgr=det.mean_bgr,
                    circularity=soft_circ,
                    solidity=det.solidity if det.solidity > 0.0 else soft_circ,
                )

            # 3. Stationary background suppression strictly outside hand zones
            if self.config.stationary_bg_suppression and not inside_hand:
                bx, by, bw, bh = det.bbox
                gx1 = max(0, min(sw - 1, int(bx * sx)))
                gy1 = max(0, min(sh - 1, int(by * sy)))
                gx2 = max(gx1 + 1, min(sw, int((bx + bw) * sx)))
                gy2 = max(gy1 + 1, min(sh, int((by + bh) * sy)))
                patch_motion = float(diff_small[gy1:gy2, gx1:gx2].mean()) if gx2 > gx1 and gy2 > gy1 else 0.0

                matched_slot: Optional[_StaticCandidateSlot] = None
                for slot in self._slots:
                    if math.hypot(cx - slot.cx, cy - slot.cy) <= 5.5 and abs(det.radius - slot.radius) <= 6.0:
                        matched_slot = slot
                        break

                if matched_slot is None:
                    self._slots.append(_StaticCandidateSlot(cx=cx, cy=cy, radius=det.radius, streak=1, last_frame=self._frame_idx))
                else:
                    matched_slot.last_frame = self._frame_idx
                    if patch_motion < self.config.stationary_bg_motion_thresh:
                        matched_slot.streak += 1
                    else:
                        matched_slot.streak = max(1, matched_slot.streak - 2)
                    matched_slot.cx = 0.7 * matched_slot.cx + 0.3 * cx
                    matched_slot.cy = 0.7 * matched_slot.cy + 0.3 * cy

                    if matched_slot.streak >= self.config.stationary_bg_frames:
                        rejected.append(
                            RejectedCandidate(
                                bbox=det.bbox,
                                center=det.center,
                                radius=det.radius,
                                color_label=det.color_label,
                                reason="stationary_bg",
                            )
                        )
                        continue

            kept.append(det)

        return DetectionResult(accepted=kept, rejected=rejected), roi
