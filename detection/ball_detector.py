"""Dedicated physical juggling ball detection & post-processing (Custom YOLO, Hough+HSV, Texture/Skin filters)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import ColorRange, DEFAULT_BALL_COLORS, DetectionConfig, resolve_resource_path
from detection.hand_detector import HandDetection


@dataclass
class BallDetection:
    """Validated physical juggling ball detection in image coordinates."""

    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[float, float]
    radius: float
    confidence: float
    color_label: str
    detector_source: str
    area: float
    mean_bgr: Tuple[int, int, int] = (255, 255, 255)
    circularity: float = 1.0
    solidity: float = 1.0


@dataclass
class RejectedCandidate:
    """Candidate contour or region rejected during post-processing (for debug visualization)."""

    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    radius: float
    color_label: str
    reason: str
    circularity: float = 0.0
    solidity: float = 0.0
    skin_ratio: float = 0.0


@dataclass
class DetectionResult:
    """Full detector output including both validated balls and rejected debug candidates."""

    accepted: List[BallDetection] = field(default_factory=list)
    rejected: List[RejectedCandidate] = field(default_factory=list)


def _build_color_mask(hsv: np.ndarray, color_range: ColorRange) -> np.ndarray:
    mask = cv2.inRange(
        hsv,
        np.array(color_range.lower1, dtype=np.uint8),
        np.array(color_range.upper1, dtype=np.uint8),
    )
    if color_range.lower2 is not None and color_range.upper2 is not None:
        mask2 = cv2.inRange(
            hsv,
            np.array(color_range.lower2, dtype=np.uint8),
            np.array(color_range.upper2, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask, mask2)
    return mask


def _compute_skin_mask(bgr_patch: np.ndarray, hsv_patch: np.ndarray) -> np.ndarray:
    """Identify pixels likely belonging to human skin rather than physical juggling balls."""
    ycrcb = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2YCrCb)
    ycrcb_skin = cv2.inRange(
        ycrcb,
        np.array([40, 133, 77], dtype=np.uint8),
        np.array([255, 175, 128], dtype=np.uint8),
    )
    s_ch = hsv_patch[:, :, 1]
    b_ch = bgr_patch[:, :, 0].astype(np.int16)
    g_ch = bgr_patch[:, :, 1].astype(np.int16)
    r_ch = bgr_patch[:, :, 2].astype(np.int16)
    # Real red/orange juggling balls have stronger saturation or R-dominance than skin
    vivid_ball = (s_ch >= 140) & ((r_ch - np.maximum(g_ch, b_ch)) >= 45)
    return (ycrcb_skin > 0) & (~vivid_ball)


def _compute_core_texture_and_purity(
    bgr_patch: np.ndarray,
    hsv_patch: np.ndarray,
    inside_mask: np.ndarray,
    color_range: Optional[ColorRange] = None,
) -> Tuple[float, float, float]:
    """Measure inner-core Canny edge density, hue spread, and color purity.

    Physical solid juggling balls have smooth radial shading inside their core
    (low edge density, low hue variance), whereas printed shirt logos, symbols,
    and tree foliage exhibit high internal edge density and multi-hue fragmentation.
    """
    ph, pw = bgr_patch.shape[:2]
    if ph < 8 or pw < 8:
        return 0.0, 0.0, 1.0

    # Erode inside mask so the ball's outer silhouette edge is excluded
    erode_k = max(3, min(ph, pw) // 5)
    if erode_k % 2 == 0:
        erode_k += 1
    core_mask = cv2.erode(
        inside_mask.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
    ) > 0
    core_px = int(np.count_nonzero(core_mask))
    if core_px < 12:
        core_mask = inside_mask
        core_px = int(np.count_nonzero(core_mask))
    if core_px == 0:
        return 0.0, 0.0, 0.0

    gray = cv2.GaussianBlur(cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 45, 120)
    edge_density = float(np.count_nonzero((edges > 0) & core_mask)) / float(core_px)

    hues = hsv_patch[:, :, 0][core_mask].astype(np.float32)
    # Circular hue standard deviation (for red wrap-around near 0/180)
    angles = hues * (2.0 * math.pi / 180.0)
    mean_cos = float(np.cos(angles).mean())
    mean_sin = float(np.sin(angles).mean())
    r_vec = math.hypot(mean_cos, mean_sin)
    hue_std = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(1e-6, min(1.0, r_vec)))))) * 0.5

    purity = 1.0
    if color_range is not None:
        cmask = _build_color_mask(hsv_patch, color_range) > 0
        purity = float(np.count_nonzero(cmask & core_mask)) / float(core_px)

    return edge_density, hue_std, purity


def classify_patch_color(
    bgr_frame: np.ndarray,
    center: Tuple[float, float],
    radius: float,
    color_profiles: Dict[str, ColorRange],
) -> Tuple[str, float]:
    """Classify the dominant color profile of a ball patch."""
    h, w = bgr_frame.shape[:2]
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = max(4, int(round(radius * 0.72)))
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r), min(h, cy + r)
    if x2 <= x1 or y2 <= y1:
        return "unknown", 0.0

    patch = bgr_frame[y1:y2, x1:x2]
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    total_px = float(patch.shape[0] * patch.shape[1])
    best_color = "unknown"
    best_ratio = 0.0

    for name, cr in color_profiles.items():
        mask = _build_color_mask(hsv_patch, cr)
        ratio = float(cv2.countNonZero(mask)) / max(1.0, total_px)
        if ratio > best_ratio:
            best_ratio = ratio
            best_color = name

    return (best_color if best_ratio >= 0.16 else "unknown"), best_ratio


class BaseBallDetector:
    """Abstract interface for ball detectors."""

    name: str = "base"

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> DetectionResult:
        raise NotImplementedError

    def detect(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> List[BallDetection]:
        return self.detect_with_debug(frame, hands=hands, known_centers=known_centers).accepted

    def warmup(self, frame_shape: Tuple[int, int, int] = (720, 1280, 3)) -> float:
        return 0.0

    def reset(self) -> None:
        pass


class HSVContourBallDetector(BaseBallDetector):
    """Multi-cue physical ball detector combining HSV, Hough circles, core texture, and hand-aware validation."""

    name = "hsv_contour"

    def __init__(
        self,
        config: DetectionConfig,
        color_profiles: Optional[Dict[str, ColorRange]] = None,
    ) -> None:
        self.config = config
        self.color_profiles: Dict[str, ColorRange] = (
            dict(color_profiles)
            if color_profiles is not None
            else {k: DEFAULT_BALL_COLORS[k] for k in config.active_colors if k in DEFAULT_BALL_COLORS}
        )
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))

    def set_color_profile(self, color_range: ColorRange) -> None:
        self.color_profiles[color_range.name] = color_range

    def _preprocess_hsv(self, frame: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        if self.config.adaptive_clahe:
            h, s, v = cv2.split(hsv)
            v = self._clahe.apply(v)
            hsv = cv2.merge((h, s, v))
        return hsv

    def _is_near_hand(self, center: Tuple[float, float], hands: Optional[Dict[str, HandDetection]]) -> Optional[Tuple[str, HandDetection]]:
        if not hands:
            return None
        for side, hand in hands.items():
            hx, hy, hw, hh = hand.bbox
            pad = 16
            if (hx - pad <= center[0] <= hx + hw + pad) and (hy - pad <= center[1] <= hy + hh + pad):
                return side, hand
        return None

    def _validate_candidate(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        cnt: np.ndarray,
        color_name: str,
        source_tag: str,
        hands: Optional[Dict[str, HandDetection]],
        strict_static: bool = False,
    ) -> Tuple[Optional[BallDetection], Optional[RejectedCandidate]]:
        area = float(cv2.contourArea(cnt))
        if area < self.config.min_ball_area_px or area > self.config.max_ball_area_px:
            return None, None

        x, y, w, h = cv2.boundingRect(cnt)
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < self.config.min_ball_radius_px or radius > self.config.max_ball_radius_px:
            return None, None

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 1e-3:
            return None, None

        circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / max(1.0, hull_area)
        aspect = max(w, h) / max(1.0, float(min(w, h)))
        extent = area / max(1.0, float(w * h))

        hand_match = self._is_near_hand((cx, cy), hands)
        in_hand = hand_match is not None

        def _reject(reason: str, skin_r: float = 0.0) -> Tuple[None, RejectedCandidate]:
            return None, RejectedCandidate(
                bbox=(x, y, w, h),
                center=(float(cx), float(cy)),
                radius=float(radius),
                color_label=color_name,
                reason=reason,
                circularity=circularity,
                solidity=solidity,
                skin_ratio=skin_r,
            )

        # 1. Aspect ratio gate (allow motion blur, reject extreme lines/arms)
        is_blurred = aspect > self.config.max_aspect_ratio
        if aspect > self.config.max_blur_aspect_ratio:
            return _reject(f"elongated({aspect:.2f})")

        # 2. Soft circularity & solidity (relaxed when held in hand or motion-blurred!)
        min_circ = self.config.min_circularity
        if in_hand or is_blurred:
            min_circ = max(0.34, min_circ - 0.10)
        elif strict_static:
            min_circ = max(min_circ, 0.58)

        if circularity < min_circ:
            return _reject(f"low_circ({circularity:.2f})")
        min_solid = 0.58 if in_hand else self.config.min_solidity
        if solidity < min_solid:
            return _reject(f"low_solid({solidity:.2f})")

        # 3. Enclosing-circle fill & rectangular extent (rejects rectangular phones/signs)
        eff_radius = max(float(self.config.min_ball_radius_px), min(w, h) * 0.55) if is_blurred else float(radius)
        fill_ratio = area / max(1.0, math.pi * eff_radius * eff_radius)
        min_fill = 0.36 if in_hand else self.config.min_fill_ratio
        if fill_ratio < min_fill:
            return _reject(f"low_fill({fill_ratio:.2f})")
        if extent > 0.875 or (not is_blurred and not in_hand and extent < 0.42):
            return _reject(f"non_circular_extent({extent:.2f})")

        # 4. Patch color, saturation, glare, and skin rejection
        fh, fw = frame.shape[:2]
        px1, py1 = max(0, x), max(0, y)
        px2, py2 = min(fw, x + w), min(fh, y + h)
        if px2 <= px1 or py2 <= py1:
            return None, None

        bgr_patch = frame[py1:py2, px1:px2]
        hsv_patch = hsv[py1:py2, px1:px2]
        local_mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([[[px1, py1]]])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, -1)
        inside = local_mask > 0
        px_count = int(np.count_nonzero(inside))
        if px_count == 0:
            return None, None

        mean_s = float(hsv_patch[:, :, 1][inside].mean())
        mean_v = float(hsv_patch[:, :, 2][inside].mean())
        if mean_s < self.config.min_saturation_mean:
            return _reject(f"low_sat({mean_s:.0f})")
        if mean_v > 242.0 and mean_s < 110.0:
            return _reject("specular_glare")

        skin_mask = _compute_skin_mask(bgr_patch, hsv_patch)
        skin_ratio = float(np.count_nonzero(skin_mask & inside)) / float(px_count)
        if skin_ratio > self.config.max_skin_overlap_ratio:
            return _reject(f"skin_tone({skin_ratio:.2f})", skin_r=skin_ratio)

        # 5. Core texture & color purity filter (rejects shirt graphics, logos, printed symbols, and tree foliage)
        cr = self.color_profiles.get(color_name)
        edge_density, hue_std, purity = _compute_core_texture_and_purity(bgr_patch, hsv_patch, inside, cr)
        if edge_density > self.config.max_core_edge_density:
            return _reject(f"textured_logo_or_foliage(edge={edge_density:.2f})", skin_r=skin_ratio)
        if purity < self.config.min_core_color_purity:
            return _reject(f"fragmented_color(purity={purity:.2f})", skin_r=skin_ratio)
        if hue_std > 24.0:
            return _reject(f"multicolor_pattern(hstd={hue_std:.1f})", skin_r=skin_ratio)

        # 6. Radial boundary contrast against surrounding ring
        ring_pad = max(6, int(round(eff_radius * 0.45)))
        rx1, ry1 = max(0, px1 - ring_pad), max(0, py1 - ring_pad)
        rx2, ry2 = min(fw, px2 + ring_pad), min(fh, py2 + ring_pad)
        outer_bgr = frame[ry1:ry2, rx1:rx2]
        outer_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        outer_mask[(py1 - ry1) : (py2 - ry1), (px1 - rx1) : (px2 - rx1)] = ~inside
        if np.any(outer_mask):
            inner_mean = bgr_patch[inside].mean(axis=0)
            outer_mean = outer_bgr[outer_mask].mean(axis=0)
            contrast = float(np.linalg.norm(inner_mean - outer_mean))
            if contrast < 16.0:
                return _reject(f"low_contrast({contrast:.1f})", skin_r=skin_ratio)

        # 7. Hand-region exclusion: ONLY reject if blob is the hand itself (large size or skin), NOT a real ball held in hand
        if hand_match is not None:
            side, hand = hand_match
            _, _, hw, hh = hand.bbox
            hand_min_dim = max(20.0, float(min(hw, hh)))
            if eff_radius >= hand_min_dim * 0.78:
                return _reject(f"hand_size_overlap({side})", skin_r=skin_ratio)

        mean_bgr_arr = bgr_patch[inside].mean(axis=0)
        mean_bgr = (int(mean_bgr_arr[0]), int(mean_bgr_arr[1]), int(mean_bgr_arr[2]))
        # Circularity acts as a soft confidence bonus rather than strict rejection
        circ_score = min(1.0, circularity / 0.82)
        texture_score = max(0.0, 1.0 - (edge_density / max(0.05, self.config.max_core_edge_density)) * 0.5)
        conf = min(
            0.99,
            0.28 * circ_score
            + 0.22 * min(1.0, solidity / 0.90)
            + 0.25 * min(1.0, purity / 0.80)
            + 0.15 * min(1.0, mean_s / 170.0)
            + 0.10 * texture_score,
        )
        return (
            BallDetection(
                bbox=(x, y, w, h),
                center=(float(cx), float(cy)),
                radius=float(eff_radius),
                confidence=float(conf),
                color_label=color_name,
                detector_source=source_tag,
                area=area,
                mean_bgr=mean_bgr,
                circularity=circularity,
                solidity=solidity,
            ),
            None,
        )

    def _hough_recover_in_hands(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        hands: Optional[Dict[str, HandDetection]],
        existing: List[BallDetection],
        rejected: List[RejectedCandidate],
    ) -> List[BallDetection]:
        """Recover partially shadowed balls inside hand regions using Hough Circle Transform."""
        if not self.config.enable_hough_recovery or not hands:
            return []
        fh, fw = frame.shape[:2]
        recovered: List[BallDetection] = []
        for _side, hand in hands.items():
            hx, hy, hw, hh = hand.bbox
            pad = 24
            x1, y1 = max(0, hx - pad), max(0, hy - pad)
            x2, y2 = min(fw, hx + hw + pad), min(fh, hy + hh + pad)
            if (x2 - x1) < 30 or (y2 - y1) < 30:
                continue
            roi_gray = cv2.GaussianBlur(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (7, 7), 1.4)
            circles = cv2.HoughCircles(
                roi_gray,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(20, self.config.min_ball_radius_px * 2),
                param1=90,
                param2=26,
                minRadius=self.config.min_ball_radius_px,
                maxRadius=min(self.config.max_ball_radius_px, int(min(hw, hh) * 0.65)),
            )
            if circles is None:
                continue
            for cx_r, cy_r, r_f in circles[0][:3]:
                cx, cy = float(x1 + cx_r), float(y1 + cy_r)
                if any(math.hypot(cx - d.center[0], cy - d.center[1]) < (r_f + d.radius) * 0.85 for d in existing + recovered):
                    continue
                # Do not resurrect regions explicitly rejected as rectangles, logos, or skin
                if any(math.hypot(cx - rej.center[0], cy - rej.center[1]) < max(r_f, rej.radius) for rej in rejected):
                    continue
                cname, ratio = classify_patch_color(frame, (cx, cy), float(r_f), self.color_profiles)
                if cname == "unknown" or ratio < 0.50:
                    continue
                bx1, by1 = max(0, int(cx - r_f)), max(0, int(cy - r_f))
                bx2, by2 = min(fw, int(cx + r_f)), min(fh, int(cy + r_f))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                bgr_p = frame[by1:by2, bx1:bx2]
                hsv_p = hsv[by1:by2, bx1:bx2]
                yy, xx = np.ogrid[by1:by2, bx1:bx2]
                inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_f * r_f)
                in_px = int(np.count_nonzero(inside))
                if in_px == 0:
                    continue
                if float(hsv_p[:, :, 1][inside].mean()) < self.config.min_saturation_mean:
                    continue
                skin_r = float(np.count_nonzero(_compute_skin_mask(bgr_p, hsv_p) & inside)) / float(in_px)
                if skin_r > self.config.max_skin_overlap_ratio:
                    continue
                edge_d, hue_std, purity = _compute_core_texture_and_purity(bgr_p, hsv_p, inside, self.color_profiles.get(cname))
                if edge_d > self.config.max_core_edge_density or purity < self.config.min_core_color_purity or hue_std > 24.0:
                    continue
                recovered.append(
                    BallDetection(
                        bbox=(bx1, by1, bx2 - bx1, by2 - by1),
                        center=(cx, cy),
                        radius=float(r_f),
                        confidence=min(0.92, 0.55 + 0.35 * ratio),
                        color_label=cname,
                        detector_source="hough_recovery",
                        area=math.pi * float(r_f) * float(r_f),
                    )
                )
        return recovered

    def _extract_candidates_from_mask(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        mask: np.ndarray,
        color_name: str,
        source_tag: str,
        hands: Optional[Dict[str, HandDetection]],
        strict_static: bool = False,
    ) -> DetectionResult:
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._kernel_close)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        result = DetectionResult()
        for cnt in contours:
            det, rej = self._validate_candidate(
                frame=frame,
                hsv=hsv,
                cnt=cnt,
                color_name=color_name,
                source_tag=source_tag,
                hands=hands,
                strict_static=strict_static,
            )
            if det is not None:
                result.accepted.append(det)
            elif rej is not None:
                result.rejected.append(rej)
        return result

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
        motion_mask: Optional[np.ndarray] = None,
        strict_static: bool = False,
    ) -> DetectionResult:
        hsv = self._preprocess_hsv(frame)
        all_accepted: List[BallDetection] = []
        all_rejected: List[RejectedCandidate] = []
        for color_name, cr in self.color_profiles.items():
            mask = _build_color_mask(hsv, cr)
            if motion_mask is not None:
                mask = cv2.bitwise_and(mask, motion_mask)
            res = self._extract_candidates_from_mask(
                frame=frame,
                hsv=hsv,
                mask=mask,
                color_name=color_name,
                source_tag=self.name,
                hands=hands,
                strict_static=strict_static,
            )
            all_accepted.extend(res.accepted)
            all_rejected.extend(res.rejected)

        deduped = _deduplicate_detections(all_accepted)
        deduped.extend(self._hough_recover_in_hands(frame, hsv, hands, deduped, all_rejected))
        return DetectionResult(
            accepted=_deduplicate_detections(deduped),
            rejected=all_rejected[:25],
        )


class MotionHSVBallDetector(HSVContourBallDetector):
    """Motion-gated HSV+Contour+Texture detector that suppresses static background clutter."""

    name = "motion_hsv"

    def __init__(
        self,
        config: DetectionConfig,
        color_profiles: Optional[Dict[str, ColorRange]] = None,
    ) -> None:
        super().__init__(config=config, color_profiles=color_profiles)
        self._bg_gray: Optional[np.ndarray] = None
        self._recent_motion_mask: Optional[np.ndarray] = None
        self._dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._frame_idx = 0

    def reset(self) -> None:
        self._bg_gray = None
        self._recent_motion_mask = None
        self._frame_idx = 0

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
        motion_mask: Optional[np.ndarray] = None,
        strict_static: bool = False,
    ) -> DetectionResult:
        self._frame_idx += 1
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)

        if self._bg_gray is None or self._bg_gray.shape != gray.shape:
            self._bg_gray = gray.astype(np.float32)
            self._recent_motion_mask = np.zeros_like(gray, dtype=np.float32)
            return super().detect_with_debug(frame, hands=hands, motion_mask=None, strict_static=True)

        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._bg_gray))
        _, curr_motion = cv2.threshold(diff, self.config.motion_threshold, 255, cv2.THRESH_BINARY)
        curr_motion = cv2.dilate(curr_motion, self._dilation_kernel)

        bg_update_mask = cv2.bitwise_not(curr_motion)
        cv2.accumulateWeighted(gray.astype(np.float32), self._bg_gray, 0.035, mask=bg_update_mask)

        if self._recent_motion_mask is None or self._recent_motion_mask.dtype != np.float32:
            self._recent_motion_mask = (curr_motion > 0).astype(np.float32)
        else:
            self._recent_motion_mask = np.maximum(
                np.clip(self._recent_motion_mask - 0.05, 0.0, 1.0),
                (curr_motion > 0).astype(np.float32),
            )

        if self._frame_idx <= 4:
            return super().detect_with_debug(frame, hands=hands, motion_mask=None, strict_static=True)

        gate_u8 = (self._recent_motion_mask > 0.15).astype(np.uint8) * 255
        if known_centers:
            r_keep = max(28, self.config.max_ball_radius_px)
            for kx, ky in known_centers:
                cv2.circle(gate_u8, (int(round(kx)), int(round(ky))), r_keep, 255, -1)

        # Allow detection inside detected hand zones even if held briefly still
        if hands:
            for hand in hands.values():
                hx, hy, hw, hh = hand.bbox
                cv2.rectangle(gate_u8, (max(0, hx - 12), max(0, hy - 12)), (hx + hw + 12, hy + hh + 12), 255, -1)

        combined_gate = gate_u8 if motion_mask is None else cv2.bitwise_and(gate_u8, motion_mask)
        return super().detect_with_debug(
            frame,
            hands=hands,
            motion_mask=combined_gate,
            strict_static=strict_static,
        )


_YOLO_SESSION_LOCK = threading.Lock()
_YOLO_SESSION_MODELS: Dict[str, Tuple[Any, Any, Dict[int, str], bool]] = {}


def _ultralytics_device(device: str) -> Any:
    if device.startswith("cuda:"):
        try:
            return int(device.split(":", 1)[1])
        except Exception:
            return 0
    if device == "cuda":
        return 0
    if device == "mps":
        return "mps"
    return "cpu"


class YOLOBallDetector(BaseBallDetector):
    """YOLO / ONNX ball detector supporting single-class 'ball' models and explicit COCO baseline auditing."""

    name = "yolo"

    def __init__(
        self,
        config: DetectionConfig,
        device: str = "cpu",
        color_profiles: Optional[Dict[str, ColorRange]] = None,
        allow_coco_audit: bool = False,
        auto_warmup: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.color_profiles = color_profiles or DEFAULT_BALL_COLORS
        self.allow_coco_audit = allow_coco_audit
        self._model = None
        self._onnx_session = None
        self._is_custom_model = False
        self._model_names: Dict[int, str] = {}
        self._warmed_up = False
        self.startup_profile: Dict[str, Any] = {"cache_hit_session": False, "load_ms": 0.0, "warmup_ms": 0.0}
        self._load_model()
        do_warmup = config.warmup_inference if auto_warmup is None else auto_warmup
        if do_warmup and self.is_ready:
            self.warmup()

    @property
    def is_ready(self) -> bool:
        return (self._is_custom_model or self.allow_coco_audit) and (
            self._model is not None or self._onnx_session is not None
        )

    @property
    def is_custom_model(self) -> bool:
        return self._is_custom_model

    def _load_model(self) -> None:
        t0 = time.perf_counter()
        model_path_str = self.config.yolo_model_path
        if not model_path_str:
            return
        path = resolve_resource_path(model_path_str)
        if path is None:
            return
        if not path.exists() and not self.allow_coco_audit:
            return

        cache_key = f"{path.resolve() if path.exists() else model_path_str}|{self.device}|{self.allow_coco_audit}"
        if self.config.enable_model_cache:
            with _YOLO_SESSION_LOCK:
                cached = _YOLO_SESSION_MODELS.get(cache_key)
            if cached is not None:
                self._model, self._onnx_session, self._model_names, self._is_custom_model = cached
                self._warmed_up = True
                self.startup_profile["cache_hit_session"] = True
                self.startup_profile["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return

        if path.suffix.lower() == ".onnx" and path.exists():
            try:
                import onnxruntime as ort  # type: ignore

                providers = (
                    ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
                    if self.device.startswith("cuda")
                    else ["CPUExecutionProvider"]
                )
                self._onnx_session = ort.InferenceSession(str(path), providers=providers)
                self._is_custom_model = True
                if self.config.enable_model_cache:
                    with _YOLO_SESSION_LOCK:
                        _YOLO_SESSION_MODELS[cache_key] = (
                            self._model,
                            self._onnx_session,
                            dict(self._model_names),
                            self._is_custom_model,
                        )
                self.startup_profile["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return
            except Exception:
                self._onnx_session = None

        try:
            from ultralytics import YOLO  # type: ignore

            model = YOLO(str(path) if path.exists() else model_path_str)
            names = {int(k): str(v).lower() for k, v in (model.names or {}).items()}
            self._model_names = names
            lower_vals = set(names.values())
            if lower_vals & {"ball", "juggling_ball", "juggle_ball"}:
                self._model = model
                self._is_custom_model = True
            elif self.allow_coco_audit:
                self._model = model
                self._is_custom_model = False
            if self.config.enable_model_cache and self._model is not None:
                with _YOLO_SESSION_LOCK:
                    _YOLO_SESSION_MODELS[cache_key] = (
                        self._model,
                        self._onnx_session,
                        dict(self._model_names),
                        self._is_custom_model,
                    )
        except Exception:
            self._model = None
        finally:
            self.startup_profile["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    def warmup(self, frame_shape: Tuple[int, int, int] = (720, 1280, 3)) -> float:
        if not self.is_ready or self._model is None or self._warmed_up:
            return 0.0
        t0 = time.perf_counter()
        dummy = np.zeros(frame_shape, dtype=np.uint8)
        try:
            _ = self._model.predict(
                source=dummy,
                conf=0.5,
                iou=self.config.yolo_iou,
                imgsz=self.config.yolo_imgsz,
                device=_ultralytics_device(self.device),
                verbose=False,
            )
        except Exception:
            if self.device != "cpu":
                self.device = "cpu"
                _ = self._model.predict(
                    source=dummy,
                    conf=0.5,
                    iou=self.config.yolo_iou,
                    imgsz=self.config.yolo_imgsz,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise
        self._warmed_up = True
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.startup_profile["warmup_ms"] = round(elapsed, 1)
        return elapsed

    def _post_validate_box(
        self,
        frame: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        conf: float,
        cls_name: str,
        hands: Optional[Dict[str, HandDetection]],
    ) -> Tuple[Optional[BallDetection], Optional[RejectedCandidate]]:
        fh, fw = frame.shape[:2]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
        w = max(1, ix2 - ix1)
        h = max(1, iy2 - iy1)
        cx, cy = ix1 + 0.5 * w, iy1 + 0.5 * h
        radius = 0.25 * (w + h)
        aspect = max(w, h) / max(1.0, float(min(w, h)))

        def _rej(reason: str) -> Tuple[None, RejectedCandidate]:
            return None, RejectedCandidate((ix1, iy1, w, h), (cx, cy), radius, cls_name, reason)

        if radius < self.config.min_ball_radius_px or radius > self.config.max_ball_radius_px:
            return _rej(f"size_out_of_bounds(r={radius:.1f})")
        if aspect > self.config.max_blur_aspect_ratio:
            return _rej(f"aspect({aspect:.2f})")

        patch = frame[iy1:iy2, ix1:ix2]
        color_label, color_ratio = classify_patch_color(frame, (cx, cy), radius, self.color_profiles)

        # Only apply skin heuristic on untrained/low-confidence boxes so blurred/pale balls in hands aren't dropped
        if (not self._is_custom_model) or (conf < 0.32):
            hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            skin_mask = _compute_skin_mask(patch, hsv_patch)
            skin_ratio = float(np.count_nonzero(skin_mask)) / max(1.0, float(patch.shape[0] * patch.shape[1]))
            if skin_ratio > 0.78 and color_ratio < 0.16:
                return _rej(f"skin_only({skin_ratio:.2f})")

        if hands and ((not self._is_custom_model) or (conf < 0.30)):
            for side, hand in hands.items():
                _, _, hw, hh = hand.bbox
                if radius >= min(hw, hh) * 0.90 and color_ratio < 0.20:
                    return _rej(f"whole_hand_overlap({side})")

        mean_bgr_arr = patch.mean(axis=(0, 1)) if patch.size > 0 else np.array([255, 255, 255])
        mean_bgr = (int(mean_bgr_arr[0]), int(mean_bgr_arr[1]), int(mean_bgr_arr[2]))
        final_conf = min(0.99, conf * (0.95 + 0.08 * min(1.0, color_ratio * 2.0)))

        return (
            BallDetection(
                bbox=(ix1, iy1, w, h),
                center=(cx, cy),
                radius=radius,
                confidence=final_conf,
                color_label=color_label if color_label != "unknown" else "ball",
                detector_source="yolo" if self._is_custom_model else "yolo_coco_audit",
                area=float(w * h),
                mean_bgr=mean_bgr,
            ),
            None,
        )

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> DetectionResult:
        if not self.is_ready or self._model is None:
            return DetectionResult()

        conf_thresh = min(self.config.yolo_confidence, self.config.min_candidate_confidence)
        try:
            results = self._model.predict(
                source=frame,
                conf=conf_thresh,
                iou=self.config.yolo_iou,
                imgsz=self.config.yolo_imgsz,
                device=_ultralytics_device(self.device),
                verbose=False,
            )
        except Exception:
            if self.device != "cpu":
                self.device = "cpu"
                results = self._model.predict(
                    source=frame,
                    conf=conf_thresh,
                    iou=self.config.yolo_iou,
                    imgsz=self.config.yolo_imgsz,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise
        accepted: List[BallDetection] = []
        rejected: List[RejectedCandidate] = []
        allowed_classes = {"ball", "juggling_ball", "juggle_ball"}
        if self.allow_coco_audit and not self._is_custom_model:
            allowed_classes = {"sports ball"}

        for res in results:
            if res.boxes is None:
                continue
            names = res.names or {}
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = str(names.get(cls_id, "")).lower()
                if cls_name not in allowed_classes:
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                det, rej = self._post_validate_box(frame, x1, y1, x2, y2, conf, cls_name, hands)
                if det is not None:
                    accepted.append(det)
                elif rej is not None:
                    rejected.append(rej)

        return DetectionResult(accepted=_deduplicate_detections(accepted), rejected=rejected)


class TiledDetectorWrapper(BaseBallDetector):
    """Overlapping 2x2 crop slicing wrapper for small-object detection (Section 7)."""

    def __init__(self, inner: BaseBallDetector, overlap: float = 0.20) -> None:
        self.inner = inner
        self.overlap = max(0.05, min(0.40, overlap))
        self.name = f"{inner.name}_tiled"

    def reset(self) -> None:
        self.inner.reset()

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> DetectionResult:
        # Full frame pass + 2x2 overlapping slices to preserve tiny ball details
        base_res = self.inner.detect_with_debug(frame, hands=hands, known_centers=known_centers)
        fh, fw = frame.shape[:2]
        tile_w = int(round(fw * (0.5 + 0.5 * self.overlap)))
        tile_h = int(round(fh * (0.5 + 0.5 * self.overlap)))
        xs = [0, max(0, fw - tile_w)]
        ys = [0, max(0, fh - tile_h)]

        merged_acc = list(base_res.accepted)
        merged_rej = list(base_res.rejected)

        for tx in xs:
            for ty in ys:
                crop = frame[ty : ty + tile_h, tx : tx + tile_w]
                if crop.size == 0:
                    continue
                sub_res = self.inner.detect_with_debug(crop)
                for det in sub_res.accepted:
                    bx, by, bw, bh = det.bbox
                    merged_acc.append(
                        BallDetection(
                            bbox=(bx + tx, by + ty, bw, bh),
                            center=(det.center[0] + tx, det.center[1] + ty),
                            radius=det.radius,
                            confidence=det.confidence,
                            color_label=det.color_label,
                            detector_source=f"{det.detector_source}+tile",
                            area=det.area,
                            mean_bgr=det.mean_bgr,
                            circularity=det.circularity,
                            solidity=det.solidity,
                        )
                    )

        return DetectionResult(
            accepted=_deduplicate_detections(merged_acc),
            rejected=merged_rej[:25],
        )


class HybridBallDetector(BaseBallDetector):
    """Learned-first detector: prefers custom YOLO or RF-DETR ('ball'), falling back to physical Motion+HSV."""

    name = "hybrid"

    def __init__(
        self,
        config: DetectionConfig,
        device: str = "cpu",
        color_profiles: Optional[Dict[str, ColorRange]] = None,
        auto_warmup: Optional[bool] = None,
    ) -> None:
        t0 = time.perf_counter()
        self.config = config
        self.device = device
        self.hsv_detector = HSVContourBallDetector(config, color_profiles=color_profiles)
        self.motion_detector = MotionHSVBallDetector(config, color_profiles=color_profiles)
        self._color_profiles = color_profiles
        strategy = (config.strategy or "hybrid").lower().strip()
        from detection.rfdetr_detector import RFDETRBallDetector

        self._rfdetr_cls = RFDETRBallDetector
        self.rfdetr_detector = (
            RFDETRBallDetector(config, device=device, color_profiles=color_profiles, auto_warmup=auto_warmup)
            if strategy in ("hybrid", "rfdetr")
            else None
        )
        # Load YOLO eagerly only if strategy=="yolo" or RF-DETR checkpoint wasn't ready
        need_yolo_now = (strategy == "yolo") or (
            strategy == "hybrid" and (self.rfdetr_detector is None or not self.rfdetr_detector.is_ready)
        )
        self.yolo_detector: Optional[YOLOBallDetector] = (
            YOLOBallDetector(config, device=device, color_profiles=color_profiles, auto_warmup=auto_warmup)
            if need_yolo_now
            else None
        )
        self.startup_profile: Dict[str, Any] = {
            "rfdetr": getattr(self.rfdetr_detector, "startup_profile", None),
            "yolo": getattr(self.yolo_detector, "startup_profile", None),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def warmup(self, frame_shape: Tuple[int, int, int] = (720, 1280, 3)) -> float:
        t0 = time.perf_counter()
        if self.rfdetr_detector is not None and self.rfdetr_detector.is_ready:
            self.rfdetr_detector.warmup(frame_shape)
        elif self.yolo_detector is not None and self.yolo_detector.is_ready:
            self.yolo_detector.warmup(frame_shape)
        self.startup_profile["rfdetr"] = getattr(self.rfdetr_detector, "startup_profile", None)
        self.startup_profile["yolo"] = getattr(self.yolo_detector, "startup_profile", None)
        return (time.perf_counter() - t0) * 1000.0

    def reset(self) -> None:
        self.motion_detector.reset()
        if self.yolo_detector is not None:
            self.yolo_detector.reset()
        if self.rfdetr_detector is not None:
            self.rfdetr_detector.reset()

    def calibrate_color_from_point(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        color_name: str,
        sample_radius: int = 12,
    ) -> ColorRange:
        """Sample HSV statistics around a clicked pixel to calibrate a ball color profile."""
        h_img, w_img = frame.shape[:2]
        x1, y1 = max(0, x - sample_radius), max(0, y - sample_radius)
        x2, y2 = min(w_img, x + sample_radius), min(h_img, y + sample_radius)
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_vals = hsv[:, :, 0].flatten()
        s_vals = hsv[:, :, 1].flatten()
        v_vals = hsv[:, :, 2].flatten()

        h_med = int(np.median(h_vals))
        s_low = max(65, int(np.percentile(s_vals, 15)) - 25)
        v_low = max(40, int(np.percentile(v_vals, 15)) - 30)
        mean_bgr = tuple(int(v) for v in patch.mean(axis=(0, 1)))

        if h_med < 12:
            cr = ColorRange(
                name=color_name,
                lower1=(0, s_low, v_low),
                upper1=(min(180, h_med + 12), 255, 255),
                lower2=(max(0, 180 - (12 - h_med)), s_low, v_low),
                upper2=(180, 255, 255),
                bgr_display=(mean_bgr[0], mean_bgr[1], mean_bgr[2]),
            )
        elif h_med > 168:
            cr = ColorRange(
                name=color_name,
                lower1=(0, s_low, v_low),
                upper1=(max(0, (h_med + 12) - 180), 255, 255),
                lower2=(max(0, h_med - 12), s_low, v_low),
                upper2=(180, 255, 255),
                bgr_display=(mean_bgr[0], mean_bgr[1], mean_bgr[2]),
            )
        else:
            cr = ColorRange(
                name=color_name,
                lower1=(max(0, h_med - 15), s_low, v_low),
                upper1=(min(180, h_med + 15), 255, 255),
                bgr_display=(mean_bgr[0], mean_bgr[1], mean_bgr[2]),
            )

        self.hsv_detector.set_color_profile(cr)
        self.motion_detector.set_color_profile(cr)
        return cr

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> DetectionResult:
        strategy = (self.config.strategy or "hybrid").lower().strip()

        def _maybe_tile(det_obj: BaseBallDetector) -> BaseBallDetector:
            if self.config.enable_tiling and isinstance(det_obj, (YOLOBallDetector,)):
                return TiledDetectorWrapper(det_obj, overlap=self.config.tile_overlap)
            if self.config.enable_tiling and det_obj.name == "rfdetr":
                return TiledDetectorWrapper(det_obj, overlap=self.config.tile_overlap)
            return det_obj

        def _ensure_yolo() -> YOLOBallDetector:
            if self.yolo_detector is None:
                self.yolo_detector = YOLOBallDetector(self.config, device=self.device, color_profiles=self._color_profiles)
            return self.yolo_detector

        def _ensure_rfdetr():
            if self.rfdetr_detector is None:
                self.rfdetr_detector = self._rfdetr_cls(self.config, device=self.device, color_profiles=self._color_profiles)
            return self.rfdetr_detector

        if strategy == "hsv_contour":
            return self.hsv_detector.detect_with_debug(frame, hands=hands, known_centers=known_centers)
        if strategy == "motion_hsv":
            return self.motion_detector.detect_with_debug(frame, hands=hands, known_centers=known_centers)
        if strategy == "yolo":
            ydet = _ensure_yolo()
            if ydet.is_ready:
                return _maybe_tile(ydet).detect_with_debug(frame, hands=hands, known_centers=known_centers)
            return DetectionResult()
        if strategy == "rfdetr":
            rdet = _ensure_rfdetr()
            if rdet.is_ready:
                return _maybe_tile(rdet).detect_with_debug(frame, hands=hands, known_centers=known_centers)
            return DetectionResult()

        # Prefer RF-DETR first (won held-out real benchmark: F1=0.9994, FP=0), then custom YOLO, then Motion+HSV
        rdet = _ensure_rfdetr()
        if rdet.is_ready:
            return _maybe_tile(rdet).detect_with_debug(frame, hands=hands, known_centers=known_centers)
        ydet = _ensure_yolo()
        if ydet.is_ready:
            return _maybe_tile(ydet).detect_with_debug(frame, hands=hands, known_centers=known_centers)
        if self.config.motion_gate_enabled:
            return self.motion_detector.detect_with_debug(frame, hands=hands, known_centers=known_centers)
        return self.hsv_detector.detect_with_debug(frame, hands=hands, known_centers=known_centers)


def _deduplicate_detections(detections: List[BallDetection], iou_or_dist_ratio: float = 0.75) -> List[BallDetection]:
    """Suppress overlapping duplicate ball detections across color masks."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[BallDetection] = []
    for cand in ordered:
        duplicate = False
        for existing in kept:
            dist = math.hypot(cand.center[0] - existing.center[0], cand.center[1] - existing.center[1])
            min_sep = max(12.0, (cand.radius + existing.radius) * iou_or_dist_ratio)
            if dist < min_sep:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept
