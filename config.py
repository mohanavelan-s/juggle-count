"""Central configuration for JuggleCount AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple


_IS_FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)).resolve()
PROJECT_ROOT = (Path(sys.executable).resolve().parent if _IS_FROZEN else Path(__file__).resolve().parent)


def _resolve_writable_root() -> Path:
    candidates = [PROJECT_ROOT, Path.home() / ".jugglecount-ai"]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return Path.home() / ".jugglecount-ai"


WRITABLE_ROOT = _resolve_writable_root()
MODELS_DIR = (BUNDLE_ROOT / "models") if (BUNDLE_ROOT / "models").exists() else (PROJECT_ROOT / "models")
DATA_DIR = (BUNDLE_ROOT / "data") if (BUNDLE_ROOT / "data").exists() else (PROJECT_ROOT / "data")
EXPORTS_DIR = WRITABLE_ROOT / "exports"
LOGS_DIR = WRITABLE_ROOT / "logs"
CACHE_DIR = WRITABLE_ROOT / "models" / ".cache"


def resolve_resource_path(path_str: Optional[str]) -> Optional[Path]:
    """Resolve model/asset paths cleanly across CWD, source root, and PyInstaller bundles."""
    if not path_str:
        return None
    raw = Path(path_str)
    if raw.is_absolute() or raw.exists():
        return raw
    for root in (PROJECT_ROOT, BUNDLE_ROOT):
        cand = root / raw
        if cand.exists():
            return cand
    return PROJECT_ROOT / raw


def resolve_cache_dir(cache_dir: str) -> Path:
    """Resolve a writable cache directory even when running from a frozen bundle."""
    p = Path(cache_dir)
    if p.is_absolute():
        return p
    if cache_dir == "models/.cache":
        return CACHE_DIR
    return WRITABLE_ROOT / p


@dataclass
class ColorRange:
    """HSV color threshold definition for a ball color profile."""

    name: str
    lower1: Tuple[int, int, int]
    upper1: Tuple[int, int, int]
    lower2: Optional[Tuple[int, int, int]] = None
    upper2: Optional[Tuple[int, int, int]] = None
    bgr_display: Tuple[int, int, int] = (255, 255, 255)


DEFAULT_BALL_COLORS: Dict[str, ColorRange] = {
    "red": ColorRange(
        name="red",
        # Balanced red bounds supporting indoor/outdoor lighting; skin is filtered by YCrCb + redness dominance
        lower1=(0, 88, 50),
        upper1=(9, 255, 255),
        lower2=(168, 88, 50),
        upper2=(180, 255, 255),
        bgr_display=(68, 68, 239),
    ),
    "blue": ColorRange(
        name="blue",
        lower1=(94, 80, 45),
        upper1=(132, 255, 255),
        bgr_display=(246, 130, 59),
    ),
    "green": ColorRange(
        name="green",
        lower1=(36, 75, 45),
        upper1=(88, 255, 255),
        bgr_display=(129, 185, 16),
    ),
    "yellow": ColorRange(
        name="yellow",
        lower1=(20, 95, 75),
        upper1=(36, 255, 255),
        bgr_display=(11, 185, 245),
    ),
    "orange": ColorRange(
        name="orange",
        lower1=(9, 110, 80),
        upper1=(20, 255, 255),
        bgr_display=(22, 115, 249),
    ),
}


@dataclass
class CameraConfig:
    """Webcam and video source settings."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    mirror_frame: bool = True
    reconnect_interval_sec: float = 1.0
    max_read_failures: int = 15
    backend: str = "auto"  # auto | dshow | msmf | any


@dataclass
class DetectionConfig:
    """Ball and hand detection thresholds and strategy configuration."""

    strategy: str = "hybrid"  # yolo | rfdetr | hybrid | motion_hsv | hsv_contour
    active_colors: List[str] = field(default_factory=lambda: ["red", "blue", "green"])
    # Multi-stage confidence thresholds calibrated for fast-motion recall + zero FP
    min_candidate_confidence: float = 0.16
    new_track_confidence: float = 0.30
    recovery_confidence: float = 0.16
    # Size & shape validation bounds (relaxed for close webcam balls & fast motion streaks)
    min_ball_radius_px: int = 7
    max_ball_radius_px: int = 135
    min_ball_area_px: int = 150
    max_ball_area_px: int = 45000
    min_circularity: float = 0.35
    min_solidity: float = 0.60
    min_fill_ratio: float = 0.40
    max_aspect_ratio: float = 2.00
    max_blur_aspect_ratio: float = 4.50
    min_saturation_mean: float = 78.0
    max_skin_overlap_ratio: float = 0.42
    max_core_edge_density: float = 0.105
    min_core_color_purity: float = 0.62
    enable_hough_recovery: bool = True
    motion_gate_enabled: bool = True
    motion_threshold: int = 18
    adaptive_clahe: bool = False
    # Active juggling ROI & stationary scenery suppression
    roi_enabled: bool = True
    roi_mode: str = "adaptive"  # adaptive | manual | off
    roi_norm_box: Tuple[float, float, float, float] = (0.06, 0.0, 0.94, 0.98)
    roi_hand_expand_x: float = 0.24
    roi_top_headroom: float = 0.72
    stationary_bg_suppression: bool = True
    stationary_bg_frames: int = 18
    stationary_bg_motion_thresh: float = 6.5
    # Learned detector settings (RF-DETR & YOLO fine-tuned on real juggling footage)
    yolo_model_path: Optional[str] = "models/juggle_ball_best.pt"
    yolo_confidence: float = 0.16
    yolo_iou: float = 0.45
    yolo_imgsz: int = 960
    rfdetr_model_path: Optional[str] = "models/juggle_ball_rfdetr.pth"
    rfdetr_variant: str = "nano"  # nano | small | base
    rfdetr_confidence: float = 0.16
    enable_model_cache: bool = True
    model_cache_dir: str = "models/.cache"
    warmup_inference: bool = True
    # Small-object detection enhancements
    enable_tiling: bool = False
    tile_overlap: float = 0.20
    enable_motion_roi_crop: bool = False
    # Hand detector settings (MediaPipe HandLandmarker + PoseLandmarker wrist backup)
    hand_detection_confidence: float = 0.28
    hand_tracking_confidence: float = 0.25
    hand_zone_radius_px: int = 92
    hand_zone_scale: float = 1.35
    enable_hand_fallback: bool = False
    max_num_hands: int = 2


@dataclass
class TrackingConfig:
    """ByteTrack-style 5-state ball tracker and trajectory estimation parameters."""

    max_tracks: int = 6
    max_occluded_frames: int = 14
    max_lost_frames: int = 22
    max_missed_frames: int = 16
    min_hits_to_confirm: int = 3
    min_confirm_confidence: float = 0.34
    min_temporal_consistency: float = 0.55
    min_appearance_consistency: float = 0.42
    new_track_confidence: float = 0.34
    recovery_confidence: float = 0.18
    min_iou_stage1: float = 0.08
    max_association_distance_px: float = 260.0
    color_mismatch_penalty: float = 95.0
    velocity_weight: float = 0.65
    history_length: int = 36
    kalman_process_noise: float = 3.2
    kalman_measurement_noise: float = 4.0
    min_throw_speed_px_per_sec: float = 120.0
    min_upward_vy_px_per_sec: float = -65.0
    catch_speed_threshold_px_per_sec: float = 460.0
    dwell_frames_for_catch: int = 1


@dataclass
class CountingConfig:
    """State machine thresholds, temporal validation, and anti-duplicate guards."""

    reference_color_preference: Optional[str] = None
    min_reference_confidence: float = 0.32
    min_event_confidence: float = 0.32
    min_hand_dwell_sec: float = 0.0
    min_flight_duration_sec: float = 0.09
    max_flight_duration_sec: float = 2.6
    min_opposite_dwell_sec: float = 0.0
    min_round_duration_sec: float = 0.30
    round_cooldown_sec: float = 0.15
    max_uncertain_frames: int = 18
    min_arc_rise_px: float = 28.0
    min_hand_separation_px: float = 90.0
    require_opposite_hand_catch: bool = True
    require_upward_arc_or_crossing: bool = True
    hand_proximity_margin_px: float = 26.0


@dataclass
class AppConfig:
    """Top-level application configuration."""

    app_name: str = "JuggleCount AI"
    version: str = "2.0.0"
    device_preference: str = "auto"  # auto | cuda | cpu
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    show_trajectories: bool = True
    show_hand_landmarks: bool = True
    show_hand_zones: bool = True
    show_debug_hud: bool = True
    debug_detection_mode: bool = False
    show_rejected_debug: bool = False  # Optional rejection diagnostics (OFF by default)
