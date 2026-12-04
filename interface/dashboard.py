"""Dark modern PySide6 desktop GUI for JuggleCount AI."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QMouseEvent, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig, EXPORTS_DIR
from counting.round_detector import PipelineOutput, RoundDetectorPipeline
from counting.state_machine import RoundState
from detection.hand_detector import HandDetection, HandDetector
from interface.visualizer import FrameVisualizer
from tests.synthetic import SyntheticCascadeScenario
from utils.camera import AsyncVideoSource, CameraDevice, discover_cameras
from utils.hardware import detect_hardware
from utils.metrics import RoundRecord


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #06090F;
    color: #E5E7EB;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}
QDialog {
    background-color: #0B111D;
    color: #E5E7EB;
}
QFrame#CameraStage {
    background-color: #05070C;
    border: none;
}
QFrame#ControlBar {
    background-color: #0C121E;
    border-top: 1px solid #1E293B;
}
QFrame#CounterOverlay {
    background-color: rgba(10, 15, 25, 215);
    border: 1px solid rgba(148, 163, 184, 55);
    border-radius: 14px;
}
QFrame#CounterOverlay[flash="true"] {
    background-color: rgba(6, 78, 59, 230);
    border: 1px solid #34D399;
}
QFrame#DebugDrawer {
    background-color: #0B111D;
    border-left: 1px solid #1E293B;
}
QFrame#DebugStatBox {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 8px;
}
QPushButton#PrimaryBtn {
    background-color: #10B981;
    color: #052E16;
    border: none;
    border-radius: 7px;
    padding: 6px 14px;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover { background-color: #34D399; }
QPushButton#DangerBtn {
    background-color: #EF4444;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 6px 14px;
    font-weight: 700;
}
QPushButton#DangerBtn:hover { background-color: #F87171; }
QPushButton#SecondaryBtn {
    background-color: #161F30;
    color: #E5E7EB;
    border: 1px solid #283548;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton#SecondaryBtn:hover { background-color: #1F2B40; }
QPushButton#SecondaryBtn:disabled {
    background-color: #0F1623;
    color: #4B5563;
    border-color: #1F2937;
}
QPushButton#ChipBtn {
    background-color: #111827;
    color: #9CA3AF;
    border: 1px solid #243044;
    border-radius: 7px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton#ChipBtn:hover {
    background-color: #1A2438;
    color: #F3F4F6;
}
QPushButton#ChipBtn:checked {
    background-color: #064E3B;
    color: #6EE7B7;
    border-color: #10B981;
}
QPushButton#DebugChipBtn {
    background-color: #111827;
    color: #9CA3AF;
    border: 1px solid #243044;
    border-radius: 7px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton#DebugChipBtn:hover {
    background-color: #1A2438;
    color: #F3F4F6;
}
QPushButton#DebugChipBtn:checked {
    background-color: #78350F;
    color: #FDE68A;
    border-color: #F59E0B;
}
QComboBox {
    background-color: #161F30;
    color: #F3F4F6;
    border: 1px solid #283548;
    border-radius: 7px;
    padding: 5px 10px;
}
QComboBox QAbstractItemView {
    background-color: #111827;
    color: #F3F4F6;
    selection-background-color: #1F2937;
}
QTableWidget {
    background-color: #0F1623;
    border: 1px solid #1F2937;
    border-radius: 8px;
    gridline-color: #1F2937;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #161F30;
    color: #9CA3AF;
    border: none;
    padding: 6px;
    font-weight: 600;
    font-size: 11px;
}
"""


class ClickableVideoLabel(QLabel):
    """QLabel emitting image-normalized click coordinates for color calibration."""

    clicked_at = Signal(float, float)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.pixmap() is not None:
            pw = self.pixmap().width()
            ph = self.pixmap().height()
            if pw > 0 and ph > 0:
                ox = (self.width() - pw) / 2.0
                oy = (self.height() - ph) / 2.0
                nx = (event.position().x() - ox) / pw
                ny = (event.position().y() - oy) / ph
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    self.clicked_at.emit(nx, ny)
        super().mousePressEvent(event)


class _SyntheticHandDetectorProxy(HandDetector):
    """Supplies exact hand coordinates when running the built-in synthetic 3-ball demo stream."""

    def __init__(self, config, scenario: SyntheticCascadeScenario) -> None:
        super().__init__(config)
        self._scenario = scenario

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> Dict[str, HandDetection]:
        return self._scenario.current_hands()


class CameraScanWorker(QThread):
    """Background webcam discovery worker so GUI startup never blocks on DirectShow probing."""

    cameras_ready = Signal(list, float)

    def __init__(self, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend

    def run(self) -> None:
        t0 = time.perf_counter()
        cams = discover_cameras(max_indices=3, backend=self.backend)
        self.cameras_ready.emit(cams, (time.perf_counter() - t0) * 1000.0)


class PipelineWarmupWorker(QThread):
    """Background startup worker initializing GPU, loading cached models, and running warm-up."""

    stage_changed = Signal(int, int, str, str)
    warmup_ready = Signal(object, dict)

    def __init__(self, config: AppConfig, ready_event: threading.Event) -> None:
        super().__init__()
        self.config = config
        self.ready_event = ready_event
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        t_start = time.perf_counter()
        profile: Dict[str, Any] = {}
        try:
            self.stage_changed.emit(1, 6, "Initializing application", "Preparing pipeline modules")
            if self._cancel:
                return

            t_gpu0 = time.perf_counter()
            self.stage_changed.emit(2, 6, "Initializing GPU", f"Probing {self.config.device_preference}")
            hw = detect_hardware(self.config.device_preference)
            profile["cuda_init_ms"] = round((time.perf_counter() - t_gpu0) * 1000.0, 1)
            if self._cancel:
                return

            self.stage_changed.emit(3, 6, "Loading detection model", f"Loading {self.config.detection.strategy} on {hw.device}")
            t_load0 = time.perf_counter()
            pipeline = RoundDetectorPipeline(self.config, hardware=hw, auto_warmup=False)
            profile["model_load_ms"] = round((time.perf_counter() - t_load0) * 1000.0, 1)
            profile["detector_profile"] = getattr(pipeline.ball_detector, "startup_profile", None)
            if self._cancel:
                pipeline.close()
                return

            self.stage_changed.emit(4, 6, "Warming up inference", f"Running {hw.device.upper()} warm-up passes")
            warm_ms = pipeline.warmup((self.config.camera.height, self.config.camera.width, 3))
            profile["warmup_ms"] = round(warm_ms, 1)
            profile["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            pipeline.close()

            self.stage_changed.emit(5, 6, "Initializing camera", "Video sources ready")
            self.stage_changed.emit(6, 6, "Ready", f"{hw.backend_label} ({profile['total_ms']:.0f} ms)")
            self.ready_event.set()
            self.warmup_ready.emit(hw, profile)
        except Exception as exc:
            profile["error"] = str(exc)
            self.ready_event.set()
            self.stage_changed.emit(6, 6, "Ready (Fallback)", str(exc))
            self.warmup_ready.emit(detect_hardware("cpu"), profile)


class ProcessingWorker(QThread):
    """Dedicated worker thread opening video immediately and gating detection on model readiness."""

    frame_ready = Signal(QImage)
    metrics_ready = Signal(dict)
    round_completed = Signal(object)
    status_changed = Signal(str, str)
    stage_changed = Signal(int, int, str, str)

    def __init__(
        self,
        config: AppConfig,
        source_mode: str = "webcam",
        video_path: Optional[str] = None,
        warmup_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.source_mode = source_mode
        self.video_path = video_path
        self._warmup_event = warmup_event
        self._running = False
        self._paused = False
        self._reset_requested = False
        self._calibration_request: Optional[Tuple[float, float, str]] = None
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._scenario: Optional[SyntheticCascadeScenario] = None
        self.pipeline: Optional[RoundDetectorPipeline] = None
        self.video_source: Optional[AsyncVideoSource] = None
        self.visualizer = FrameVisualizer(config)

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if self.pipeline is not None:
            if paused:
                self.pipeline.metrics.pause_session()
            else:
                self.pipeline.metrics.resume_session()

    def request_reset(self) -> None:
        self._reset_requested = True

    def request_color_calibration(self, nx: float, ny: float, color_name: str) -> None:
        self._calibration_request = (nx, ny, color_name)

    def stop_worker(self) -> None:
        self._running = False
        self.wait(2500)

    def _init_pipeline(self) -> RoundDetectorPipeline:
        if self.source_mode == "synthetic" and self._scenario is not None:
            hand_proxy = _SyntheticHandDetectorProxy(self.config.detection, self._scenario)
            pipe = RoundDetectorPipeline(self.config, hand_detector=hand_proxy)
        else:
            pipe = RoundDetectorPipeline(self.config)
        pipe.warmup((self.config.camera.height, self.config.camera.width, 3))
        pipe.metrics.start_session()
        return pipe

    def run(self) -> None:
        self._running = True
        self.status_changed.emit("initializing", "Initializing camera...")
        self.stage_changed.emit(5, 6, "Initializing camera", "Opening video stream")

        if self.source_mode == "synthetic":
            self._scenario = SyntheticCascadeScenario(
                width=self.config.camera.width,
                height=self.config.camera.height,
                fps=self.config.camera.fps,
            )
            self.video_source = AsyncVideoSource(
                self.config.camera,
                source_mode="synthetic",
                synthetic_generator=self._scenario.generate_frame,
            )
        else:
            self.video_source = AsyncVideoSource(
                self.config.camera,
                source_mode=self.source_mode,
                video_path=self.video_path,
            )

        if not self.video_source.start():
            err = self.video_source.last_error or "Unable to open camera or video stream."
            self.status_changed.emit("error", err)
            self._running = False
            return

        # Keep UI camera preview active while waiting cleanly if background model warm-up is still running
        self.status_changed.emit("live", "Camera stream active")
        model_loader_thread: Optional[threading.Thread] = None
        loaded_holder: Dict[str, Any] = {}

        def _prepare_when_warmup_done() -> None:
            if self._warmup_event is not None:
                while self._running and not self._warmup_event.wait(timeout=0.05):
                    continue
            if not self._running:
                return
            self.stage_changed.emit(3, 6, "Loading detection model", "Attaching detector pipeline")
            pipe = self._init_pipeline()
            loaded_holder["pipeline"] = pipe

        model_loader_thread = threading.Thread(target=_prepare_when_warmup_done, daemon=True)
        model_loader_thread.start()

        last_frame_id = -1
        last_status = "live"

        try:
            while self._running:
                if self.pipeline is None and "pipeline" in loaded_holder:
                    self.pipeline = loaded_holder.pop("pipeline")
                    self.stage_changed.emit(6, 6, "Ready", f"Running on {self.pipeline.hardware.backend_label}")
                    self.status_changed.emit("live", f"Running on {self.pipeline.hardware.backend_label}")

                if self._reset_requested and self.pipeline is not None:
                    self._reset_requested = False
                    self.pipeline.reset(keep_metrics_session=False)
                    self.pipeline.metrics.start_session()

                src_status = self.video_source.status
                if src_status != last_status:
                    last_status = src_status
                    self.status_changed.emit(src_status, self.video_source.last_error or src_status)

                packet = self.video_source.read_latest()
                if packet is None or packet.frame_id == last_frame_id:
                    time.sleep(0.004)
                    continue
                last_frame_id = packet.frame_id
                self._latest_raw_frame = packet.frame

                if self._calibration_request is not None and self.pipeline is not None:
                    nx, ny, cname = self._calibration_request
                    self._calibration_request = None
                    fh, fw = packet.frame.shape[:2]
                    self.pipeline.ball_detector.calibrate_color_from_point(
                        packet.frame,
                        int(nx * fw),
                        int(ny * fh),
                        cname,
                    )

                if self.pipeline is None:
                    # Gate detection strictly until model is ready, while showing live camera feed immediately
                    display_frame = packet.frame
                    output = None
                elif self._paused:
                    display_frame = packet.frame.copy()
                    output = None
                    cv2.putText(
                        display_frame,
                        "PAUSED",
                        (24, 54),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.1,
                        (11, 185, 245),
                        3,
                        cv2.LINE_AA,
                    )
                else:
                    output = self.pipeline.process_frame(packet.frame, timestamp=packet.timestamp)
                    display_frame = self.visualizer.render(packet.frame, output, self.pipeline.metrics.current_fps)
                    if output.new_round is not None:
                        self.round_completed.emit(output.new_round)

                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimg)

                if self.pipeline is not None:
                    snap_dict = self.pipeline.metrics.snapshot()
                    snap_dict["ref_ball"] = (
                        f"#{output.state_snapshot.reference_ball_id} ({output.state_snapshot.reference_color})"
                        if (output is not None and not self._paused and output.state_snapshot.reference_ball_id is not None)
                        else "None"
                    )
                    snap_dict["start_hand"] = (
                        output.state_snapshot.starting_hand.capitalize()
                        if (output is not None and not self._paused and output.state_snapshot.starting_hand)
                        else "-"
                    )
                    snap_dict["status_reason"] = (
                        output.state_snapshot.status_reason
                        if (output is not None and not self._paused)
                        else ("Paused by user" if self._paused else "Initializing...")
                    )
                    self.metrics_ready.emit(snap_dict)
        finally:
            if model_loader_thread is not None and model_loader_thread.is_alive():
                model_loader_thread.join(timeout=1.0)
            if self.video_source is not None:
                self.video_source.stop()
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
            elif "pipeline" in loaded_holder:
                loaded_holder["pipeline"].close()
            self.status_changed.emit("stopped", "Session stopped.")


class SettingsDialog(QDialog):
    """Compact modal dialog keeping advanced camera, detector, calibration, and export options out of main view."""

    def __init__(self, parent: "MainWindow") -> None:
        super().__init__(parent)
        self._main = parent
        cfg = parent.config
        self.setWindowTitle("Camera & Pipeline Settings")
        self.setMinimumWidth(460)
        self.setStyleSheet(DARK_STYLESHEET)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        grid = QGridLayout()
        grid.setVerticalSpacing(10)
        grid.setHorizontalSpacing(14)

        grid.addWidget(QLabel("Resolution:"), 0, 0)
        res_combo = QComboBox()
        res_combo.addItems(["640x480", "1280x720", "1920x1080"])
        res_combo.setCurrentText(f"{cfg.camera.width}x{cfg.camera.height}")
        res_combo.currentTextChanged.connect(parent._on_resolution_changed)
        grid.addWidget(res_combo, 0, 1)

        grid.addWidget(QLabel("Target FPS:"), 1, 0)
        fps_combo = QComboBox()
        fps_combo.addItems(["30", "60"])
        fps_combo.setCurrentText(str(cfg.camera.fps))
        fps_combo.currentTextChanged.connect(lambda val: setattr(cfg.camera, "fps", int(val)))
        grid.addWidget(fps_combo, 1, 1)

        grid.addWidget(QLabel("Detection Strategy:"), 2, 0)
        strategy_combo = QComboBox()
        strategy_combo.addItems(["hybrid", "yolo", "rfdetr", "motion_hsv", "hsv_contour"])
        strategy_combo.setCurrentText(cfg.detection.strategy)
        strategy_combo.currentTextChanged.connect(lambda val: setattr(cfg.detection, "strategy", val))
        grid.addWidget(strategy_combo, 2, 1)

        grid.addWidget(QLabel("Compute Device:"), 3, 0)
        device_combo = QComboBox()
        device_combo.addItems(["auto", "cuda", "cpu"])
        device_combo.setCurrentText(cfg.device_preference)
        device_combo.currentTextChanged.connect(parent._on_device_changed)
        grid.addWidget(device_combo, 3, 1)

        grid.addWidget(QLabel("ROI Mode:"), 4, 0)
        roi_combo = QComboBox()
        roi_combo.addItems(["adaptive", "manual", "off"])
        roi_combo.setCurrentText(cfg.detection.roi_mode)
        roi_combo.currentTextChanged.connect(lambda v: setattr(cfg.detection, "roi_mode", v))
        grid.addWidget(roi_combo, 4, 1)

        grid.addWidget(QLabel("Backend:"), 5, 0)
        backend_txt = parent.hardware.backend_label if parent.hardware is not None else "Initializing GPU..."
        self.hw_label = QLabel(backend_txt)
        self.hw_label.setStyleSheet("color: #34D399; font-weight: 600;")
        grid.addWidget(self.hw_label, 5, 1)

        lay.addLayout(grid)

        mirror_chk = QCheckBox("Mirror Webcam Feed (Selfie View)")
        mirror_chk.setChecked(cfg.camera.mirror_frame)
        mirror_chk.toggled.connect(lambda c: setattr(cfg.camera, "mirror_frame", c))
        lay.addWidget(mirror_chk)

        tiling_chk = QCheckBox("Enable 2x2 Tiled Small-Object Slicing (YOLO/RF-DETR)")
        tiling_chk.setChecked(cfg.detection.enable_tiling)
        tiling_chk.toggled.connect(lambda c: setattr(cfg.detection, "enable_tiling", c))
        lay.addWidget(tiling_chk)

        bg_chk = QCheckBox("Suppress Stationary Background False Positives")
        bg_chk.setChecked(cfg.detection.stationary_bg_suppression)
        bg_chk.toggled.connect(lambda c: setattr(cfg.detection, "stationary_bg_suppression", c))
        lay.addWidget(bg_chk)

        cal_row = QHBoxLayout()
        cal_row.addWidget(QLabel("Calibrate Color:"))
        for cname in ("red", "blue", "green"):
            btn = QPushButton(cname.title())
            btn.setObjectName("SecondaryBtn")
            btn.clicked.connect(lambda _c=False, col=cname: self._calibrate_and_close(col))
            cal_row.addWidget(btn)
        lay.addLayout(cal_row)

        exp_row = QHBoxLayout()
        csv_btn = QPushButton("Export CSV")
        csv_btn.setObjectName("SecondaryBtn")
        csv_btn.clicked.connect(lambda: parent._export_session("csv"))
        json_btn = QPushButton("Export JSON")
        json_btn.setObjectName("SecondaryBtn")
        json_btn.clicked.connect(lambda: parent._export_session("json"))
        close_btn = QPushButton("Done")
        close_btn.setObjectName("PrimaryBtn")
        close_btn.clicked.connect(self.accept)
        exp_row.addWidget(csv_btn)
        exp_row.addWidget(json_btn)
        exp_row.addStretch(1)
        exp_row.addWidget(close_btn)
        lay.addLayout(exp_row)

    def _calibrate_and_close(self, color_name: str) -> None:
        self._main._arm_color_calibration(color_name)
        self.accept()


class MainWindow(QMainWindow):
    """Minimal, camera-first sports monitoring window for JuggleCount AI."""

    def __init__(self, config: Optional[AppConfig] = None, start_background_init: bool = True) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.hardware = None
        self.worker: Optional[ProcessingWorker] = None
        self._cam_worker: Optional[CameraScanWorker] = None
        self._warmup_worker: Optional[PipelineWarmupWorker] = None
        self._warmup_event = threading.Event()
        self._startup_profile: Dict[str, Any] = {}
        self.is_paused = False
        self.calibrate_target_color: Optional[str] = None
        self._round_history: List[RoundRecord] = []
        self._cameras: List[CameraDevice] = []
        self._last_pixmap: Optional[QPixmap] = None
        self._last_displayed_rounds: int = 0
        self._counter_text_color: str = "#FFFFFF"
        self._counter_pulsing: bool = False

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setSingleShot(True)
        self._pulse_timer.timeout.connect(self._end_counter_pulse)

        self.setWindowTitle(f"{self.config.app_name} — Live Round Monitor")
        self.resize(1280, 780)
        self.setMinimumSize(860, 540)
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._bind_shortcuts()

        # Populate immediate source options right away; probe cameras & warm up model asynchronously
        self.source_combo.addItem("Webcam 0 (Default)", ("webcam", 0))
        self.source_combo.addItem("Demo: Synthetic 3-Ball Cascade", ("synthetic", 0))
        self.source_combo.addItem("Video File...", ("video", -1))

        if start_background_init:
            self._on_startup_stage(1, 6, "Initializing application", "Window ready")
            QTimer.singleShot(25, self._start_background_startup)
        else:
            self._warmup_event.set()
            self.hardware = detect_hardware(self.config.device_preference)
            self._on_startup_stage(6, 6, "Ready", self.hardware.backend_label)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Middle row: Full-bleed camera stage + optional collapsible Debug Drawer
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        # Camera stage (~88-93% of application area in normal view)
        self.stage_frame = QFrame()
        self.stage_frame.setObjectName("CameraStage")
        stage_grid = QGridLayout(self.stage_frame)
        stage_grid.setContentsMargins(0, 0, 0, 0)
        stage_grid.setSpacing(0)

        self.video_label = ClickableVideoLabel("Press  ▶ Start  to begin live monitoring")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(1, 1)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_label.setStyleSheet("background-color: #05070C; color: #64748B; font-size: 15px;")
        self.video_label.clicked_at.connect(self._on_video_clicked)
        stage_grid.addWidget(self.video_label, 0, 0)

        # Corner HUD overlay container (transparent to layout squeezing, sits cleanly at edges)
        hud_wrap = QWidget()
        hud_wrap.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        hud_wrap.setStyleSheet("background: transparent;")
        hud_grid = QGridLayout(hud_wrap)
        hud_grid.setContentsMargins(16, 14, 16, 14)

        # Top-Left: Compact LIVE / PAUSED pill + real startup stage indicator
        top_left = QVBoxLayout()
        top_left.setSpacing(6)
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.status_pill = QLabel("● STOPPED")
        self.status_pill.setStyleSheet(
            "background-color: rgba(15, 23, 42, 210); color: #94A3B8; "
            "border: 1px solid rgba(148, 163, 184, 50); "
            "padding: 5px 12px; border-radius: 13px; font-weight: 700; font-size: 11px;"
        )
        self.startup_stage_pill = QLabel("Stage 1/6 · Initializing application")
        self.startup_stage_pill.setStyleSheet(
            "background-color: rgba(15, 23, 42, 200); color: #93C5FD; "
            "border: 1px solid rgba(59, 130, 246, 70); "
            "padding: 5px 11px; border-radius: 13px; font-weight: 600; font-size: 11px;"
        )
        status_row.addWidget(self.status_pill)
        status_row.addWidget(self.startup_stage_pill)
        top_left.addLayout(status_row)

        self.calib_hint_pill = QLabel("")
        self.calib_hint_pill.setVisible(False)
        self.calib_hint_pill.setStyleSheet(
            "background-color: rgba(120, 53, 15, 220); color: #FDE68A; "
            "border: 1px solid #F59E0B; padding: 4px 10px; border-radius: 10px; font-size: 11px; font-weight: 600;"
        )
        top_left.addWidget(self.calib_hint_pill, 0, Qt.AlignmentFlag.AlignLeft)
        hud_grid.addLayout(top_left, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        # Top-Right: Prominent Completed-Round Counter badge
        self.counter_card = QFrame()
        self.counter_card.setObjectName("CounterOverlay")
        self.counter_card.setProperty("flash", "false")
        c_lay = QVBoxLayout(self.counter_card)
        c_lay.setContentsMargins(18, 10, 18, 10)
        c_lay.setSpacing(0)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        self.counter_title_label = QLabel("ROUNDS")
        self.counter_title_label.setStyleSheet("background: transparent; color: #94A3B8; font-size: 10px; font-weight: 800; letter-spacing: 1.5px;")
        self.delta_badge = QLabel("+1")
        self.delta_badge.setVisible(False)
        self.delta_badge.setStyleSheet(
            "background-color: #10B981; color: #052E16; border-radius: 7px; "
            "padding: 1px 6px; font-size: 10px; font-weight: 800;"
        )
        hdr_row.addWidget(self.counter_title_label)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.delta_badge)
        c_lay.addLayout(hdr_row)

        self.round_count_label = QLabel("0")
        self.round_count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.round_count_label.setMinimumWidth(86)
        self.round_count_label.setStyleSheet(
            "background: transparent; color: #FFFFFF; font-size: 46px; font-weight: 800; padding: 0px;"
        )
        c_lay.addWidget(self.round_count_label)
        hud_grid.addWidget(self.counter_card, 0, 1, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        hud_grid.setRowStretch(1, 1)
        hud_grid.setColumnStretch(0, 1)
        stage_grid.addWidget(hud_wrap, 0, 0)

        body_row.addWidget(self.stage_frame, 1)

        # Collapsible Debug Drawer (completely hidden in Normal View)
        self.debug_drawer = self._build_debug_drawer()
        self.debug_drawer.setVisible(self.config.debug_detection_mode)
        body_row.addWidget(self.debug_drawer)

        outer.addLayout(body_row, 1)

        # Slim Bottom Control Bar
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("ControlBar")
        ctrl_frame.setFixedHeight(48)
        ctrl = QHBoxLayout(ctrl_frame)
        ctrl.setContentsMargins(12, 6, 12, 6)
        ctrl.setSpacing(8)

        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(185)
        self.source_combo.setMaximumWidth(240)
        ctrl.addWidget(self.source_combo)

        self.refresh_cam_btn = QPushButton("↻")
        self.refresh_cam_btn.setObjectName("SecondaryBtn")
        self.refresh_cam_btn.setFixedWidth(34)
        self.refresh_cam_btn.setToolTip("Scan available cameras")
        self.refresh_cam_btn.clicked.connect(self._refresh_cameras)
        ctrl.addWidget(self.refresh_cam_btn)

        self.start_stop_btn = QPushButton("▶  Start")
        self.start_stop_btn.setObjectName("PrimaryBtn")
        self.start_stop_btn.clicked.connect(self._toggle_start_stop)
        ctrl.addWidget(self.start_stop_btn)

        self.pause_btn = QPushButton("⏸  Pause")
        self.pause_btn.setObjectName("SecondaryBtn")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        ctrl.addWidget(self.pause_btn)

        self.reset_btn = QPushButton("↺  Reset")
        self.reset_btn.setObjectName("SecondaryBtn")
        self.reset_btn.clicked.connect(self._reset_counter)
        ctrl.addWidget(self.reset_btn)

        ctrl.addStretch(1)

        self.trails_btn = QPushButton("Trails")
        self.trails_btn.setObjectName("ChipBtn")
        self.trails_btn.setCheckable(True)
        self.trails_btn.setChecked(self.config.show_trajectories)
        self.trails_btn.setToolTip("Toggle trajectory visualization")
        self.trails_btn.toggled.connect(lambda c: setattr(self.config, "show_trajectories", c))
        ctrl.addWidget(self.trails_btn)

        self.hands_btn = QPushButton("Hands")
        self.hands_btn.setObjectName("ChipBtn")
        self.hands_btn.setCheckable(True)
        self.hands_btn.setChecked(self.config.show_hand_landmarks)
        self.hands_btn.setToolTip("Toggle hand landmark overlay")
        self.hands_btn.toggled.connect(lambda c: setattr(self.config, "show_hand_landmarks", c))
        ctrl.addWidget(self.hands_btn)

        self.debug_btn = QPushButton("Debug")
        self.debug_btn.setObjectName("DebugChipBtn")
        self.debug_btn.setCheckable(True)
        self.debug_btn.setChecked(self.config.debug_detection_mode)
        self.debug_btn.setToolTip("Toggle diagnostic overlays, FPS/latency telemetry & logs (D)")
        self.debug_btn.toggled.connect(self._set_debug_mode)
        ctrl.addWidget(self.debug_btn)

        self.fullscreen_btn = QPushButton("⛶")
        self.fullscreen_btn.setObjectName("ChipBtn")
        self.fullscreen_btn.setCheckable(True)
        self.fullscreen_btn.setFixedWidth(36)
        self.fullscreen_btn.setToolTip("Toggle Fullscreen (F11)")
        self.fullscreen_btn.toggled.connect(self._toggle_fullscreen)
        ctrl.addWidget(self.fullscreen_btn)

        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setObjectName("SecondaryBtn")
        self.settings_btn.setFixedWidth(36)
        self.settings_btn.setToolTip("Camera, Detector & Export Settings")
        self.settings_btn.clicked.connect(self._open_settings)
        ctrl.addWidget(self.settings_btn)

        outer.addWidget(ctrl_frame)

    def _build_debug_drawer(self) -> QFrame:
        drawer = QFrame()
        drawer.setObjectName("DebugDrawer")
        drawer.setFixedWidth(295)
        lay = QVBoxLayout(drawer)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        hdr = QLabel("DEBUG INSPECTOR")
        hdr.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        lay.addWidget(hdr)

        stats_box = QFrame()
        stats_box.setObjectName("DebugStatBox")
        grid = QGridLayout(stats_box)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setVerticalSpacing(5)

        self.stat_labels: Dict[str, QLabel] = {}
        fields = [
            ("fps", "Live FPS"),
            ("latency", "Latency"),
            ("duration", "Duration"),
            ("balls", "Tracked Balls"),
            ("confidence", "Confidence"),
            ("interruptions", "Interruptions"),
            ("state", "State"),
            ("ref_ball", "Ref Ball"),
            ("start_hand", "Start Hand"),
            ("startup", "Startup / Cache"),
        ]
        for row_idx, (key, caption) in enumerate(fields):
            cap_lbl = QLabel(caption)
            cap_lbl.setStyleSheet("background: transparent; color: #9CA3AF; font-size: 11px;")
            val_lbl = QLabel("-")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            val_lbl.setStyleSheet("background: transparent; color: #F3F4F6; font-weight: 700; font-size: 11px;")
            grid.addWidget(cap_lbl, row_idx, 0)
            grid.addWidget(val_lbl, row_idx, 1)
            self.stat_labels[key] = val_lbl
        lay.addWidget(stats_box)

        self.state_reason_label = QLabel("Waiting to start")
        self.state_reason_label.setWordWrap(True)
        self.state_reason_label.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        lay.addWidget(self.state_reason_label)

        self.rej_chk = QCheckBox("Show Rejected Candidates")
        self.rej_chk.setChecked(self.config.show_rejected_debug)
        self.rej_chk.toggled.connect(lambda c: setattr(self.config, "show_rejected_debug", c))
        lay.addWidget(self.rej_chk)

        self.zones_chk = QCheckBox("Show Hand Catch Zones")
        self.zones_chk.setChecked(self.config.show_hand_zones)
        self.zones_chk.toggled.connect(lambda c: setattr(self.config, "show_hand_zones", c))
        lay.addWidget(self.zones_chk)

        log_hdr = QLabel("ROUND HISTORY LOG")
        log_hdr.setStyleSheet("color: #94A3B8; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;")
        lay.addWidget(log_hdr)

        self.rounds_table = QTableWidget(0, 4)
        self.rounds_table.setHorizontalHeaderLabels(["#", "Ball", "Hand", "Dur(s)"])
        self.rounds_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.rounds_table, 1)

        return drawer

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("F11"), self).activated.connect(lambda: self.fullscreen_btn.toggle())
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._exit_fullscreen)
        QShortcut(QKeySequence("D"), self).activated.connect(lambda: self.debug_btn.toggle())
        QShortcut(QKeySequence("Space"), self).activated.connect(self._toggle_pause)

    def _set_debug_mode(self, enabled: bool) -> None:
        self.config.debug_detection_mode = enabled
        self.debug_drawer.setVisible(enabled)
        QTimer.singleShot(0, self._rescale_current_frame)

    def _toggle_fullscreen(self, enabled: bool) -> None:
        if enabled:
            self.showFullScreen()
        else:
            self.showNormal()

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.fullscreen_btn.setChecked(False)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self)
        dlg.exec()

    def _start_background_startup(self) -> None:
        self._refresh_cameras()
        if self._warmup_worker is not None and self._warmup_worker.isRunning():
            return
        self._warmup_worker = PipelineWarmupWorker(self.config, self._warmup_event)
        self._warmup_worker.stage_changed.connect(self._on_startup_stage)
        self._warmup_worker.warmup_ready.connect(self._on_warmup_ready)
        self._warmup_worker.start()

    def _on_startup_stage(self, stage_idx: int, total_stages: int, stage_name: str, detail: str) -> None:
        if stage_idx >= total_stages:
            self.startup_stage_pill.setText(f"● {stage_name}")
            self.startup_stage_pill.setStyleSheet(
                "background-color: rgba(6, 78, 59, 200); color: #6EE7B7; "
                "border: 1px solid rgba(16, 185, 129, 90); "
                "padding: 5px 11px; border-radius: 13px; font-weight: 600; font-size: 11px;"
            )
            # Keep normal live view minimal once actively streaming; retain full info in Debug Drawer & when stopped
            if self.worker is not None and self.worker.isRunning():
                QTimer.singleShot(2500, self._hide_ready_stage_pill_if_live)
        else:
            self.startup_stage_pill.setVisible(True)
            self.startup_stage_pill.setText(f"Stage {stage_idx}/{total_stages} · {stage_name}")
            self.startup_stage_pill.setStyleSheet(
                "background-color: rgba(15, 23, 42, 210); color: #93C5FD; "
                "border: 1px solid rgba(59, 130, 246, 80); "
                "padding: 5px 11px; border-radius: 13px; font-weight: 600; font-size: 11px;"
            )
        if "startup" in self.stat_labels:
            self.stat_labels["startup"].setText(f"{stage_name}: {detail}"[:42])

    def _hide_ready_stage_pill_if_live(self) -> None:
        if self.worker is not None and self.worker.isRunning() and self._warmup_event.is_set():
            self.startup_stage_pill.setVisible(False)

    def _on_warmup_ready(self, hardware, profile: dict) -> None:
        self.hardware = hardware
        self._startup_profile = profile
        det_prof = (profile.get("detector_profile") or {}).get("rfdetr") or {}
        cache_mode = det_prof.get("cache_mode", "ready")
        total_ms = profile.get("total_ms", 0.0)
        if "startup" in self.stat_labels:
            self.stat_labels["startup"].setText(f"{cache_mode} ({total_ms:.0f}ms)")

    def _refresh_cameras(self) -> None:
        if self._cam_worker is not None and self._cam_worker.isRunning():
            return
        self._cam_worker = CameraScanWorker(backend=self.config.camera.backend)
        self._cam_worker.cameras_ready.connect(self._on_cameras_discovered)
        self._cam_worker.start()

    def _on_cameras_discovered(self, cams: list, scan_ms: float) -> None:
        current_data = self.source_combo.currentData()
        self._cameras = cams
        self.source_combo.clear()
        for cam in cams:
            self.source_combo.addItem(f"Webcam: {cam.label}", ("webcam", cam.index))
        if not cams:
            self.source_combo.addItem("Webcam 0 (Default)", ("webcam", 0))
        self.source_combo.addItem("Demo: Synthetic 3-Ball Cascade", ("synthetic", 0))
        self.source_combo.addItem("Video File...", ("video", -1))
        if current_data is not None:
            for i in range(self.source_combo.count()):
                if self.source_combo.itemData(i) == current_data:
                    self.source_combo.setCurrentIndex(i)
                    break

    def _on_resolution_changed(self, text: str) -> None:
        parts = text.split("x")
        if len(parts) == 2:
            self.config.camera.width = int(parts[0])
            self.config.camera.height = int(parts[1])

    def _on_device_changed(self, pref: str) -> None:
        self.config.device_preference = pref
        self.hardware = detect_hardware(pref)

    def _arm_color_calibration(self, color_name: str) -> None:
        self.calibrate_target_color = color_name
        self.calib_hint_pill.setText(f"Click the {color_name.upper()} ball in the video")
        self.calib_hint_pill.setVisible(True)
        self.state_reason_label.setText(f"Click directly on the {color_name.upper()} ball in the video feed")

    def _on_video_clicked(self, nx: float, ny: float) -> None:
        if self.worker is not None and self.calibrate_target_color is not None:
            self.worker.request_color_calibration(nx, ny, self.calibrate_target_color)
            self.calib_hint_pill.setVisible(False)
            self.state_reason_label.setText(f"Calibrated {self.calibrate_target_color} ball HSV profile")
            self.calibrate_target_color = None

    def _toggle_start_stop(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._stop_session()
            return

        data = self.source_combo.currentData() or ("webcam", 0)
        mode, idx = data
        video_path: Optional[str] = None
        if mode == "video":
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Juggling Video File",
                "",
                "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
            )
            if not chosen:
                return
            video_path = chosen
        else:
            self.config.camera.camera_index = int(idx)

        self.is_paused = False
        self.pause_btn.setText("⏸  Pause")
        self.worker = ProcessingWorker(
            self.config,
            source_mode=mode,
            video_path=video_path,
            warmup_event=self._warmup_event,
        )
        self.worker.frame_ready.connect(self._update_video_frame)
        self.worker.metrics_ready.connect(self._update_metrics)
        self.worker.round_completed.connect(self._on_round_completed)
        self.worker.status_changed.connect(self._on_status_changed)
        self.worker.stage_changed.connect(self._on_startup_stage)
        self.worker.start()

        self.start_stop_btn.setText("■  Stop")
        self.start_stop_btn.setObjectName("DangerBtn")
        self.start_stop_btn.style().unpolish(self.start_stop_btn)
        self.start_stop_btn.style().polish(self.start_stop_btn)
        self.pause_btn.setEnabled(True)

    def _stop_session(self) -> None:
        if self.worker is not None:
            self.worker.stop_worker()
            self.worker = None
        self.is_paused = False
        self.start_stop_btn.setText("▶  Start")
        self.start_stop_btn.setObjectName("PrimaryBtn")
        self.start_stop_btn.style().unpolish(self.start_stop_btn)
        self.start_stop_btn.style().polish(self.start_stop_btn)
        self.pause_btn.setText("⏸  Pause")
        self.pause_btn.setEnabled(False)
        self.startup_stage_pill.setVisible(True)

    def _toggle_pause(self) -> None:
        if self.worker is None:
            return
        self.is_paused = not self.is_paused
        self.worker.set_paused(self.is_paused)
        self.pause_btn.setText("▶  Resume" if self.is_paused else "⏸  Pause")
        if self.is_paused:
            self._apply_status_style("#78350F", "#FCD34D", "● PAUSED")
        else:
            self._apply_status_style("#064E3B", "#34D399", "● LIVE")

    def _reset_counter(self) -> None:
        self._round_history.clear()
        self.rounds_table.setRowCount(0)
        self._last_displayed_rounds = 0
        self.round_count_label.setText("0")
        self._end_counter_pulse()
        if self.worker is not None:
            self.worker.request_reset()

    def _rescale_current_frame(self) -> None:
        if self._last_pixmap is None or self.video_label.width() <= 1 or self.video_label.height() <= 1:
            return
        scaled = self._last_pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.video_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale_current_frame()

    def _apply_counter_text_style(self, fg_color: str, caption_color: str) -> None:
        self.round_count_label.setStyleSheet(
            f"background: transparent; color: {fg_color}; font-size: 46px; font-weight: 800; padding: 0px;"
        )
        self.counter_title_label.setStyleSheet(
            f"background: transparent; color: {caption_color}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px;"
        )

    def _update_counter_contrast(self, qimg: QImage) -> None:
        if qimg.isNull() or qimg.width() <= 0 or qimg.height() <= 0:
            return
        rgb_img = qimg if qimg.format() == QImage.Format.Format_RGB888 else qimg.convertToFormat(QImage.Format.Format_RGB888)
        h, w = rgb_img.height(), rgb_img.width()
        ptr = rgb_img.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, rgb_img.bytesPerLine()))[:, : w * 3].reshape((h, w, 3))

        # Map the counter card's region onto the scaled video pixmap (or top-right fallback if outside frame)
        pix = self.video_label.pixmap()
        if pix is not None and pix.width() > 0 and pix.height() > 0:
            ox = (self.video_label.width() - pix.width()) / 2.0
            oy = (self.video_label.height() - pix.height()) / 2.0
            rect = self.counter_card.geometry()
            nx1 = max(0.0, min(1.0, (rect.left() - ox) / pix.width()))
            ny1 = max(0.0, min(1.0, (rect.top() - oy) / pix.height()))
            nx2 = max(0.0, min(1.0, (rect.right() - ox) / pix.width()))
            ny2 = max(0.0, min(1.0, (rect.bottom() - oy) / pix.height()))
            if nx2 > nx1 + 0.01 and ny2 > ny1 + 0.01:
                x1, x2 = int(nx1 * w), min(w, int(nx2 * w))
                y1, y2 = int(ny1 * h), min(h, int(ny2 * h))
                patch = arr[y1:y2, x1:x2]
            else:
                patch = np.zeros((4, 4, 3), dtype=np.uint8)  # dark letterbox area behind card
        else:
            patch = arr[: max(1, h // 5), max(0, int(w * 0.78)) :]

        next_color = choose_contrast_text_color(patch)
        if next_color != self._counter_text_color:
            self._counter_text_color = next_color
            if not self._counter_pulsing:
                cap_col = "#1E293B" if next_color == "#000000" else "#94A3B8"
                self._apply_counter_text_style(next_color, cap_col)

    def _update_video_frame(self, qimg: QImage) -> None:
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._rescale_current_frame()
        self._update_counter_contrast(qimg)

    def _trigger_counter_pulse(self) -> None:
        self._counter_pulsing = True
        self.counter_card.setProperty("flash", "true")
        self.counter_card.style().unpolish(self.counter_card)
        self.counter_card.style().polish(self.counter_card)
        pulse_col = "#065F46" if self._counter_text_color == "#000000" else "#34D399"
        cap_col = "#1E293B" if self._counter_text_color == "#000000" else "#94A3B8"
        self._apply_counter_text_style(pulse_col, cap_col)
        self.delta_badge.setVisible(True)
        self._pulse_timer.start(650)

    def _end_counter_pulse(self) -> None:
        self._counter_pulsing = False
        self.counter_card.setProperty("flash", "false")
        self.counter_card.style().unpolish(self.counter_card)
        self.counter_card.style().polish(self.counter_card)
        cap_col = "#1E293B" if self._counter_text_color == "#000000" else "#94A3B8"
        self._apply_counter_text_style(self._counter_text_color, cap_col)
        self.delta_badge.setVisible(False)

    def _update_metrics(self, snap: dict) -> None:
        rounds = int(snap.get("total_rounds", 0))
        if rounds > self._last_displayed_rounds:
            self._trigger_counter_pulse()
        self._last_displayed_rounds = rounds
        self.round_count_label.setText(str(rounds))

        if not self.config.debug_detection_mode:
            return

        dur = float(snap.get("session_duration_sec", 0.0))
        mins, secs = divmod(int(dur), 60)
        self.stat_labels["duration"].setText(f"{mins:02d}:{secs:02d}")
        self.stat_labels["fps"].setText(f"{snap.get('current_fps', 0.0):.1f}")
        self.stat_labels["latency"].setText(f"{snap.get('avg_latency_ms', 0.0):.1f} ms")
        self.stat_labels["balls"].setText(str(snap.get("tracked_balls", 0)))
        self.stat_labels["confidence"].setText(f"{snap.get('counting_confidence', 0.0) * 100:.0f}%")
        self.stat_labels["interruptions"].setText(str(snap.get("tracking_interruptions", 0)))
        self.stat_labels["state"].setText(str(snap.get("state", "IDLE")))
        self.stat_labels["ref_ball"].setText(str(snap.get("ref_ball", "None")))
        self.stat_labels["start_hand"].setText(str(snap.get("start_hand", "-")))
        if self.calibrate_target_color is None:
            self.state_reason_label.setText(str(snap.get("status_reason", "")))

    def _on_round_completed(self, record: RoundRecord) -> None:
        self._round_history.append(record)
        self._last_displayed_rounds = max(self._last_displayed_rounds, int(record.round_index))
        self.round_count_label.setText(str(self._last_displayed_rounds))
        self._trigger_counter_pulse()

        row = self.rounds_table.rowCount()
        self.rounds_table.insertRow(row)
        vals = [
            str(record.round_index),
            f"#{record.reference_ball_id}",
            record.starting_hand,
            f"{record.duration_sec:.2f}",
        ]
        for col, text in enumerate(vals):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.rounds_table.setItem(row, col, item)
        self.rounds_table.scrollToBottom()

    def _apply_status_style(self, bg_hex: str, fg_hex: str, text: str) -> None:
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"background-color: {bg_hex}; color: {fg_hex}; "
            "border: 1px solid rgba(255, 255, 255, 35); "
            "padding: 5px 12px; border-radius: 13px; font-weight: 700; font-size: 11px;"
        )

    def _on_status_changed(self, status: str, detail: str) -> None:
        colors = {
            "live": ("rgba(6, 78, 59, 220)", "#34D399", "● LIVE"),
            "initializing": ("rgba(30, 58, 138, 220)", "#93C5FD", "● STARTING"),
            "reconnecting": ("rgba(120, 53, 15, 220)", "#FCD34D", "● RECONNECTING"),
            "disconnected": ("rgba(127, 29, 29, 220)", "#FCA5A5", "● DISCONNECTED"),
            "error": ("rgba(127, 29, 29, 220)", "#FCA5A5", "● ERROR"),
            "stopped": ("rgba(15, 23, 42, 210)", "#94A3B8", "● STOPPED"),
        }
        if self.is_paused and status == "live":
            self._apply_status_style("rgba(120, 53, 15, 220)", "#FCD34D", "● PAUSED")
        else:
            bg, fg, text = colors.get(status, ("rgba(15, 23, 42, 210)", "#94A3B8", f"● {status.upper()}"))
            self._apply_status_style(bg, fg, text)
        if status == "error":
            self._stop_session()
            QMessageBox.warning(self, "Video Source Error", detail)

    def _export_session(self, fmt: str) -> None:
        if self.worker is None or self.worker.pipeline is None:
            QMessageBox.information(self, "Export", "Start a session and wait for model readiness before exporting.")
            return
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = EXPORTS_DIR / f"jugglecount_session_{stamp}.{fmt}"
        if fmt == "csv":
            out = self.worker.pipeline.metrics.export_csv(default_path)
        else:
            out = self.worker.pipeline.metrics.export_json(default_path)
        QMessageBox.information(self, "Export Complete", f"Session exported to:\n{out}")

    def closeEvent(self, event) -> None:
        if self._warmup_worker is not None and self._warmup_worker.isRunning():
            self._warmup_worker.cancel()
            self._warmup_worker.wait(1500)
        if self._cam_worker is not None and self._cam_worker.isRunning():
            self._cam_worker.wait(1500)
        self._stop_session()
        super().closeEvent(event)


def choose_contrast_text_color(frame_or_patch: np.ndarray) -> str:
    """Return '#000000' on light backgrounds and '#FFFFFF' on dark backgrounds (BT.709 luminance)."""
    if frame_or_patch.size == 0:
        return "#FFFFFF"
    sample = frame_or_patch[::4, ::4] if frame_or_patch.shape[0] >= 8 and frame_or_patch.shape[1] >= 8 else frame_or_patch
    rgb = sample[:, :, :3].astype(np.float32)
    luminance = float((0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).mean())
    return "#000000" if luminance >= 128.0 else "#FFFFFF"


def launch_dashboard(config: Optional[AppConfig] = None) -> int:
    """Launch the PySide6 desktop application with immediate window display and async background startup."""
    app = QApplication.instance() or QApplication([])
    window = MainWindow(config=config)
    window.show()
    app.processEvents()
    return app.exec()
