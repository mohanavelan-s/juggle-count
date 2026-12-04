"""MediaPipe Hands + Pose wrist-backup detector with optical-flow motion coasting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DetectionConfig, MODELS_DIR
from utils.logging import setup_logging


logger = setup_logging("jugglecount.hand_detector")

# Landmark indices for palm stability (wrist + 4 MCP knuckles)
_PALM_LANDMARK_IDS = (0, 5, 9, 13, 17)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class HandDetection:
    """Represents a detected left or right hand and its catch/throw zone."""

    side: str  # "left" | "right"
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    palm_center: Tuple[float, float]
    zone_radius: float
    confidence: float
    landmarks_px: List[Tuple[int, int]] = field(default_factory=list)
    is_coasted: bool = False

    def contains_point(self, point: Tuple[float, float], margin_px: float = 0.0) -> bool:
        dx = point[0] - self.palm_center[0]
        dy = point[1] - self.palm_center[1]
        return math.hypot(dx, dy) <= (self.zone_radius + margin_px)

    def distance_to(self, point: Tuple[float, float]) -> float:
        return math.hypot(point[0] - self.palm_center[0], point[1] - self.palm_center[1])


class HandDetector:
    """Detects left & right hands via MediaPipe HandLandmarker + Pose wrist fallback + LK optical flow."""

    def __init__(
        self,
        config: DetectionConfig,
        model_path: Optional[Path] = None,
        pose_model_path: Optional[Path] = None,
        max_coast_frames: int = 20,
    ) -> None:
        self.config = config
        self.model_path = model_path or (MODELS_DIR / "hand_landmarker.task")
        self.pose_model_path = pose_model_path or (MODELS_DIR / "pose_landmarker_lite.task")
        self.max_coast_frames = max_coast_frames

        self._landmarker = None
        self._pose_landmarker = None
        self._using_video_mode = False
        self._last_timestamp_ms = -1
        self._last_pose_timestamp_ms = -1
        self._backend = "uninitialized"

        self._last_hands: Dict[str, HandDetection] = {}
        self._prev_palm: Dict[str, Tuple[float, float]] = {}
        self._hand_vel: Dict[str, Tuple[float, float]] = {}
        self._missed_counts: Dict[str, int] = {"left": 0, "right": 0}
        self._prev_gray_small: Optional[np.ndarray] = None
        self._home_mid_x: Optional[float] = None
        self._pose_tag_to_side: Dict[str, str] = {}

        self._initialize_mediapipe()

    @property
    def backend_name(self) -> str:
        return self._backend

    def _initialize_mediapipe(self) -> None:
        if not self.model_path.exists():
            logger.warning("MediaPipe hand_landmarker.task not found at %s; using fallback detector.", self.model_path)
            self._backend = "skin_fallback" if self.config.enable_hand_fallback else "none"
            return

        try:
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore

            base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.config.max_num_hands,
                min_hand_detection_confidence=self.config.hand_detection_confidence,
                min_hand_presence_confidence=self.config.hand_detection_confidence,
                min_tracking_confidence=self.config.hand_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp = mp
            self._using_video_mode = True
            self._backend = "mediapipe_tasks_video"

            if self.pose_model_path.exists() and hasattr(vision, "PoseLandmarker"):
                try:
                    pose_opts = vision.PoseLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(self.pose_model_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_poses=1,
                        min_pose_detection_confidence=0.32,
                        min_pose_presence_confidence=0.32,
                        min_tracking_confidence=0.30,
                    )
                    self._pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)
                    self._backend = "mediapipe_hands+pose_video"
                except Exception as pexc:
                    logger.warning("PoseLandmarker backup init failed (%s); continuing with HandLandmarker.", pexc)
                    self._pose_landmarker = None

            logger.info("Initialized MediaPipe %s.", self._backend)
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe HandLandmarker (%s); falling back.", exc)
            self._landmarker = None
            self._pose_landmarker = None
            self._backend = "skin_fallback" if self.config.enable_hand_fallback else "none"

    def reset(self) -> None:
        self._last_hands.clear()
        self._prev_palm.clear()
        self._hand_vel.clear()
        self._prev_gray_small = None
        self._home_mid_x = None
        self._pose_tag_to_side.clear()
        self._missed_counts = {"left": 0, "right": 0}
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if getattr(self, "_pose_landmarker", None) is not None:
            try:
                self._pose_landmarker.close()
            except Exception:
                pass
            self._pose_landmarker = None
        self._last_timestamp_ms = -1
        self._last_pose_timestamp_ms = -1
        if self.model_path.exists():
            self._initialize_mediapipe()

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if getattr(self, "_pose_landmarker", None) is not None:
            try:
                self._pose_landmarker.close()
            except Exception:
                pass
            self._pose_landmarker = None

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> Dict[str, HandDetection]:
        """Detect left and right hands reliably using HandLandmarker, Pose wrist fallback, and optical flow."""
        h, w = frame.shape[:2]
        raw_candidates: List[Tuple[HandDetection, str]] = []

        # Tiny grayscale frame for fast LK flow tracking of blurred coasted hands (~0.2 ms)
        gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, max(1, int(round(192.0 * h / max(1, w))))))

        if self._landmarker is not None:
            # 384px resize speeds up HandLandmarker ~40% while preserving normalized coordinate accuracy.
            if w > 384:
                scale_w = 384
                scale_h = max(1, int(round(h * (384.0 / w))))
                mp_bgr = cv2.resize(frame, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
            else:
                mp_bgr = frame
            rgb = np.ascontiguousarray(cv2.cvtColor(mp_bgr, cv2.COLOR_BGR2RGB))
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

            if self._using_video_mode:
                ts_ms = int(round((timestamp_sec or 0.0) * 1000.0))
                if ts_ms <= self._last_timestamp_ms:
                    ts_ms = self._last_timestamp_ms + 1
                self._last_timestamp_ms = ts_ms
                result = self._landmarker.detect_for_video(mp_image, ts_ms)
            else:
                result = self._landmarker.detect(mp_image)

            if result and result.hand_landmarks:
                for idx, lm_list in enumerate(result.hand_landmarks):
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    x1, y1 = max(0, min(xs) - 14), max(0, min(ys) - 14)
                    x2, y2 = min(w, max(xs) + 14), min(h, max(ys) + 14)
                    bw, bh = max(24, x2 - x1), max(24, y2 - y1)

                    palm_pts = [pts[i] for i in _PALM_LANDMARK_IDS if i < len(pts)]
                    palm_cx = float(sum(p[0] for p in palm_pts) / max(1, len(palm_pts)))
                    palm_cy = float(sum(p[1] for p in palm_pts) / max(1, len(palm_pts)))

                    span = max(bw, bh)
                    zone_r = max(float(self.config.hand_zone_radius_px) * 0.78, 0.60 * span * self.config.hand_zone_scale)

                    anat_label = "unknown"
                    score = 0.85
                    if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                        cat = result.handedness[idx][0]
                        anat_label = (cat.category_name or "unknown").lower()
                        score = float(cat.score or 0.85)

                    det = HandDetection(
                        side="unknown",
                        bbox=(x1, y1, bw, bh),
                        palm_center=(palm_cx, palm_cy),
                        zone_radius=zone_r,
                        confidence=score,
                        landmarks_px=pts,
                        is_coasted=False,
                    )
                    raw_candidates.append((det, anat_label))

            # Fast-motion fallback: if HandLandmarker detected fewer than 2 hands, supplement with Pose wrist anchors!
            if len(raw_candidates) < 2 and self._pose_landmarker is not None:
                pose_hands = self._detect_pose_wrists(frame, timestamp_sec=timestamp_sec)
                for p_det, p_label in pose_hands:
                    # Only add Pose hand if it doesn't duplicate an already-detected HandLandmarker hand
                    is_dup = any(p_det.distance_to(existing.palm_center) < max(65.0, existing.zone_radius * 0.85) for existing, _ in raw_candidates)
                    if not is_dup:
                        raw_candidates.append((p_det, p_label))

        elif self._backend == "skin_fallback":
            raw_candidates = self._detect_skin_fallback(frame)

        assigned = self._assign_consistent_sides(raw_candidates, frame_width=w)
        out = self._apply_occlusion_coasting(assigned, gray_small=gray_small, frame_shape=(w, h))
        self._prev_gray_small = gray_small
        return out

    def _detect_pose_wrists(
        self,
        frame: np.ndarray,
        timestamp_sec: Optional[float] = None,
    ) -> List[Tuple[HandDetection, str]]:
        """Extract left/right hand palm anchors from MediaPipe Pose wrists+fingers when hands blur."""
        if self._pose_landmarker is None:
            return []
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (256, max(1, int(round(256.0 * h / max(1, w))))), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        mp_im = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(round((timestamp_sec or 0.0) * 1000.0))
        if ts_ms <= self._last_pose_timestamp_ms:
            ts_ms = self._last_pose_timestamp_ms + 1
        self._last_pose_timestamp_ms = ts_ms
        res = self._pose_landmarker.detect_for_video(mp_im, ts_ms)
        if not res or not res.pose_landmarks:
            return []

        lms = res.pose_landmarks[0]
        if len(lms) < 21:
            return []

        # Pose indices: (elbow, wrist, pinky, index)
        pairs = ((13, 15, 17, 19, "pose_a"), (14, 16, 18, 20, "pose_b"))
        results: List[Tuple[HandDetection, str]] = []
        default_span = max(72.0, min(140.0, w * 0.085))

        for elb_i, wr_i, pk_i, ix_i, tag in pairs:
            wr = lms[wr_i]
            vis = getattr(wr, "visibility", 1.0)
            if vis is not None and vis < 0.25:
                continue
            if not (-0.05 <= wr.x <= 1.05 and -0.05 <= wr.y <= 1.05):
                continue

            wx, wy = wr.x * w, wr.y * h
            pk, ix = lms[pk_i], lms[ix_i]
            pk_ok = (getattr(pk, "visibility", 1.0) or 1.0) >= 0.20 and (0.0 <= pk.x <= 1.0)
            ix_ok = (getattr(ix, "visibility", 1.0) or 1.0) >= 0.20 and (0.0 <= ix.x <= 1.0)

            pts_px = [(int(round(wx)), int(round(wy)))]
            if pk_ok and ix_ok:
                px_x, px_y = pk.x * w, pk.y * h
                ix_x, ix_y = ix.x * w, ix.y * h
                palm_cx = 0.35 * wx + 0.35 * ix_x + 0.30 * px_x
                palm_cy = 0.35 * wy + 0.35 * ix_y + 0.30 * px_y
                pts_px.extend([(int(round(px_x)), int(round(px_y))), (int(round(ix_x)), int(round(ix_y)))])
            else:
                elb = lms[elb_i]
                ex, ey = elb.x * w, elb.y * h
                # Slight offset past wrist toward hand center
                palm_cx = wx + 0.18 * (wx - ex)
                palm_cy = wy + 0.18 * (wy - ey)

            # Reuse previous span if available for smooth visual sizing
            half = int(round(default_span * 0.55))
            x1 = max(0, int(round(palm_cx - half)))
            y1 = max(0, int(round(palm_cy - half)))
            x2 = min(w, x1 + half * 2)
            y2 = min(h, y1 + half * 2)
            bw, bh = max(28, x2 - x1), max(28, y2 - y1)
            zone_r = max(float(self.config.hand_zone_radius_px) * 0.85, 0.62 * max(bw, bh) * self.config.hand_zone_scale)
            conf = float(max(0.45, min(0.82, vis if vis is not None else 0.68)))

            results.append(
                (
                    HandDetection(
                        side="unknown",
                        bbox=(x1, y1, bw, bh),
                        palm_center=(float(palm_cx), float(palm_cy)),
                        zone_radius=zone_r,
                        confidence=conf,
                        landmarks_px=pts_px,
                        is_coasted=False,
                    ),
                    tag,
                )
            )
        return results

    def _detect_skin_fallback(self, frame: np.ndarray) -> List[Tuple[HandDetection, str]]:
        """Lightweight YCrCb hand-region fallback when MediaPipe model is unavailable."""
        h, w = frame.shape[:2]
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, np.array([40, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
        mask[: int(h * 0.42), :] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[Tuple[HandDetection, str]] = []
        min_area = max(600, int(w * h * 0.0025))
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            zone_r = max(float(self.config.hand_zone_radius_px) * 0.75, 0.6 * max(bw, bh))
            det = HandDetection(
                side="unknown",
                bbox=(x, y, bw, bh),
                palm_center=(cx, cy),
                zone_radius=zone_r,
                confidence=0.58,
                landmarks_px=[],
                is_coasted=False,
            )
            candidates.append((det, "unknown"))
        return candidates[:2]

    def _assign_consistent_sides(
        self,
        candidates: List[Tuple[HandDetection, str]],
        frame_width: int,
    ) -> Dict[str, HandDetection]:
        """Resolve left/right hand identities stably using anatomical tags, home midline, and continuity."""
        if not candidates:
            return {}

        mid_x = self._home_mid_x if self._home_mid_x is not None else (frame_width * 0.5)
        assigned: Dict[str, HandDetection] = {}
        if len(candidates) == 1:
            det, label = candidates[0]
            if label in self._pose_tag_to_side:
                side = self._pose_tag_to_side[label]
            elif "left" in self._last_hands and "right" in self._last_hands:
                d_left = det.distance_to(self._last_hands["left"].palm_center)
                d_right = det.distance_to(self._last_hands["right"].palm_center)
                side = "left" if d_left <= d_right else "right"
            elif "left" in self._last_hands and det.distance_to(self._last_hands["left"].palm_center) < frame_width * 0.25 and det.palm_center[0] <= mid_x + 40.0:
                side = "left"
            elif "right" in self._last_hands and det.distance_to(self._last_hands["right"].palm_center) < frame_width * 0.25 and det.palm_center[0] >= mid_x - 40.0:
                side = "right"
            else:
                side = "left" if det.palm_center[0] < mid_x else "right"
            det.side = side
            assigned[side] = det
            return assigned

        cands = sorted(candidates, key=lambda item: (item[0].confidence, len(item[0].landmarks_px)), reverse=True)[:2]
        d0, lbl0 = cands[0]
        d1, lbl1 = cands[1]

        # Calibrate Pose wrist tags ('pose_a'/'pose_b') and torso midline when hands are well separated
        if abs(d0.palm_center[0] - d1.palm_center[0]) >= 85.0:
            left_cand, left_lbl = (d0, lbl0) if d0.palm_center[0] <= d1.palm_center[0] else (d1, lbl1)
            right_cand, right_lbl = (d1, lbl1) if d0.palm_center[0] <= d1.palm_center[0] else (d0, lbl0)
            left_cand.side, right_cand.side = "left", "right"
            assigned["left"], assigned["right"] = left_cand, right_cand
            new_mid = 0.5 * (left_cand.palm_center[0] + right_cand.palm_center[0])
            self._home_mid_x = new_mid if self._home_mid_x is None else (0.85 * self._home_mid_x + 0.15 * new_mid)
            if left_lbl in ("pose_a", "pose_b") and right_lbl in ("pose_a", "pose_b") and left_lbl != right_lbl:
                self._pose_tag_to_side[left_lbl] = "left"
                self._pose_tag_to_side[right_lbl] = "right"
            return assigned

        # Hands are close near body center: use learned Pose arm tags first, else temporal continuity
        if lbl0 in self._pose_tag_to_side and lbl1 in self._pose_tag_to_side and self._pose_tag_to_side[lbl0] != self._pose_tag_to_side[lbl1]:
            d0.side = self._pose_tag_to_side[lbl0]
            d1.side = self._pose_tag_to_side[lbl1]
            assigned[d0.side] = d0
            assigned[d1.side] = d1
            return assigned

        if "left" in self._last_hands and "right" in self._last_hands:
            prev_l = self._last_hands["left"].palm_center
            prev_r = self._last_hands["right"].palm_center
            cost_direct = d0.distance_to(prev_l) + d1.distance_to(prev_r)
            cost_swap = d0.distance_to(prev_r) + d1.distance_to(prev_l)
            if cost_direct <= cost_swap:
                d0.side, d1.side = "left", "right"
                assigned["left"], assigned["right"] = d0, d1
            else:
                d0.side, d1.side = "right", "left"
                assigned["right"], assigned["left"] = d0, d1
        else:
            if d0.palm_center[0] <= d1.palm_center[0]:
                d0.side, d1.side = "left", "right"
                assigned["left"], assigned["right"] = d0, d1
            else:
                d0.side, d1.side = "right", "left"
                assigned["right"], assigned["left"] = d0, d1

        return assigned

    def _apply_occlusion_coasting(
        self,
        detected: Dict[str, HandDetection],
        gray_small: Optional[np.ndarray] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, HandDetection]:
        output: Dict[str, HandDetection] = {}
        fw, fh = frame_shape if frame_shape is not None else (1280, 720)
        scale_x = fw / float(gray_small.shape[1]) if gray_small is not None else 1.0
        scale_y = fh / float(gray_small.shape[0]) if gray_small is not None else 1.0

        for side in ("left", "right"):
            if side in detected:
                hand = detected[side]
                if side in self._prev_palm:
                    px, py = self._prev_palm[side]
                    self._hand_vel[side] = (hand.palm_center[0] - px, hand.palm_center[1] - py)
                self._prev_palm[side] = hand.palm_center
                self._last_hands[side] = hand
                self._missed_counts[side] = 0
                output[side] = hand
            elif side in self._last_hands and self._missed_counts[side] < self.max_coast_frames:
                self._missed_counts[side] += 1
                prev = self._last_hands[side]
                cx, cy = prev.palm_center

                # Track blurry hand displacement via LK optical flow when both MediaPipe detectors miss
                moved_by_flow = False
                if gray_small is not None and self._prev_gray_small is not None:
                    try:
                        p0 = np.array([[[cx / scale_x, cy / scale_y]]], dtype=np.float32)
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(
                            self._prev_gray_small,
                            gray_small,
                            p0,
                            None,
                            winSize=(21, 21),
                            maxLevel=2,
                        )
                        if st is not None and int(st[0][0]) == 1:
                            nx = float(p1[0][0][0]) * scale_x
                            ny = float(p1[0][0][1]) * scale_y
                            if math.hypot(nx - cx, ny - cy) < 85.0:
                                cx = max(10.0, min(fw - 10.0, nx))
                                cy = max(10.0, min(fh - 10.0, ny))
                                moved_by_flow = True
                    except Exception:
                        moved_by_flow = False

                if not moved_by_flow and side in self._hand_vel:
                    vx, vy = self._hand_vel[side]
                    self._hand_vel[side] = (vx * 0.72, vy * 0.72)
                    cx = max(10.0, min(fw - 10.0, cx + vx * 0.65))
                    cy = max(10.0, min(fh - 10.0, cy + vy * 0.65))

                bx, by, bw, bh = prev.bbox
                nbx = max(0, min(fw - bw, int(round(cx - 0.5 * bw))))
                nby = max(0, min(fh - bh, int(round(cy - 0.5 * bh))))
                decay = max(0.35, 1.0 - (self._missed_counts[side] / (self.max_coast_frames + 3)))
                coasted = HandDetection(
                    side=side,
                    bbox=(nbx, nby, bw, bh),
                    palm_center=(cx, cy),
                    zone_radius=prev.zone_radius,
                    confidence=round(prev.confidence * decay, 3),
                    landmarks_px=[],
                    is_coasted=True,
                )
                self._last_hands[side] = coasted
                self._prev_palm[side] = (cx, cy)
                output[side] = coasted
            else:
                self._last_hands.pop(side, None)
                self._prev_palm.pop(side, None)
                self._hand_vel.pop(side, None)
        return output
