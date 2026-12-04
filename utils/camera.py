"""Asynchronous webcam capture, video file, and synthetic stream sources."""

from __future__ import annotations

from dataclasses import dataclass
import platform
import threading
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from config import CameraConfig
from utils.logging import setup_logging


logger = setup_logging("jugglecount.camera")


@dataclass(frozen=True)
class CameraDevice:
    """Represents an available video capture device."""

    index: int
    label: str
    width: int
    height: int


@dataclass
class FramePacket:
    """Thread-safe container for a captured frame and metadata."""

    frame: np.ndarray
    timestamp: float
    frame_id: int
    source_fps: float


def _backend_candidates(backend_name: str) -> List[int]:
    name = (backend_name or "auto").lower().strip()
    if name == "dshow":
        return [cv2.CAP_DSHOW, cv2.CAP_ANY]
    if name == "msmf":
        return [cv2.CAP_MSMF, cv2.CAP_ANY]
    if name == "any":
        return [cv2.CAP_ANY]
    if platform.system() == "Windows":
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def discover_cameras(max_indices: int = 3, backend: str = "auto") -> List[CameraDevice]:
    """Probe available webcam indices quickly across backends without blocking."""
    devices: List[CameraDevice] = []
    candidates = _backend_candidates(backend)
    for idx in range(max_indices):
        opened_cap: Optional[cv2.VideoCapture] = None
        for api in candidates:
            cap = cv2.VideoCapture(idx, api)
            if cap.isOpened():
                opened_cap = cap
                break
            cap.release()
        if opened_cap is None:
            continue
        ok, frame = opened_cap.read()
        if ok and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            devices.append(CameraDevice(index=idx, label=f"Camera {idx} ({w}x{h})", width=w, height=h))
        else:
            w = int(opened_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(opened_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            devices.append(CameraDevice(index=idx, label=f"Camera {idx}", width=w, height=h))
        opened_cap.release()
    return devices


class AsyncVideoSource:
    """Threaded, non-blocking frame source supporting webcam, video file, or generator."""

    def __init__(
        self,
        config: CameraConfig,
        source_mode: str = "webcam",
        video_path: Optional[str] = None,
        synthetic_generator: Optional[Callable[[int, float], np.ndarray]] = None,
    ) -> None:
        self.config = config
        self.source_mode = source_mode  # webcam | video | synthetic
        self.video_path = video_path
        self.synthetic_generator = synthetic_generator

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_packet: Optional[FramePacket] = None
        self._frame_counter = 0
        self._consecutive_failures = 0
        self._status = "stopped"  # stopped | initializing | live | reconnecting | disconnected | error
        self._last_error: Optional[str] = None
        self._actual_resolution: Tuple[int, int] = (config.width, config.height)
        self._actual_fps: float = float(config.fps)

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def actual_resolution(self) -> Tuple[int, int]:
        with self._lock:
            return self._actual_resolution

    def _set_status(self, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            self._status = status
            if error is not None:
                self._last_error = error

    def _open_capture(self) -> bool:
        if self.source_mode == "synthetic":
            self._actual_resolution = (self.config.width, self.config.height)
            self._actual_fps = float(self.config.fps)
            return True

        if self.source_mode == "video":
            if not self.video_path:
                self._set_status("error", "No video file path provided.")
                return False
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                cap.release()
                self._set_status("error", f"Unable to open video file: {self.video_path}")
                return False
            self._cap = cap
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.config.width)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.config.height)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or self.config.fps)
            self._actual_resolution = (w, h)
            self._actual_fps = fps if fps > 1.0 else float(self.config.fps)
            return True

        cap = None
        for api in _backend_candidates(self.config.backend):
            cand_cap = cv2.VideoCapture(self.config.camera_index, api)
            if cand_cap.isOpened():
                cap = cand_cap
                break
            cand_cap.release()

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            self._set_status("disconnected", f"Webcam {self.config.camera_index} could not be opened.")
            return False

        for prop, val in (
            (cv2.CAP_PROP_BUFFERSIZE, 1),
            (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG"))),
            (cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width)),
            (cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height)),
            (cv2.CAP_PROP_FPS, float(self.config.fps)),
        ):
            try:
                cap.set(prop, val)
            except Exception:
                pass

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.config.width)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.config.height)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or self.config.fps)
        self._cap = cap
        self._actual_resolution = (w, h)
        self._actual_fps = fps if fps > 1.0 else float(self.config.fps)
        return True

    def start(self) -> bool:
        """Start background frame acquisition thread."""
        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        self._consecutive_failures = 0
        self._latest_packet = None
        self._set_status("initializing", None)

        if not self._open_capture():
            return False

        self._set_status("live", None)
        self._thread = threading.Thread(target=self._capture_loop, name="AsyncVideoSource", daemon=True)
        self._thread.start()
        logger.info(
            "Started %s source at %dx%d @ %.1f FPS",
            self.source_mode,
            self._actual_resolution[0],
            self._actual_resolution[1],
            self._actual_fps,
        )
        return True

    def stop(self) -> None:
        """Stop capture thread and release resources cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._set_status("stopped")

    def read_latest(self) -> Optional[FramePacket]:
        """Return the most recently captured frame packet without blocking."""
        with self._lock:
            return self._latest_packet

    def _capture_loop(self) -> None:
        target_interval = 1.0 / max(1.0, self._actual_fps)
        start_time = time.perf_counter()

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            if self.source_mode == "synthetic":
                if self.synthetic_generator is None:
                    self._set_status("error", "Synthetic frame generator is not configured.")
                    break
                elapsed = loop_start - start_time
                frame = self.synthetic_generator(self._frame_counter, elapsed)
                self._publish_frame(frame, loop_start)
                sleep_dur = target_interval - (time.perf_counter() - loop_start)
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
                continue

            if self._cap is None or not self._cap.isOpened():
                self._handle_reconnect()
                continue

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                if self.source_mode == "video":
                    # Loop video seamlessly for continuous evaluation.
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                    if ok and frame is not None:
                        self._publish_frame(frame, time.perf_counter())
                        continue
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.config.max_read_failures:
                    self._set_status("reconnecting", "Camera feed interrupted; attempting reconnect...")
                    self._handle_reconnect()
                else:
                    time.sleep(0.01)
                continue

            self._consecutive_failures = 0
            if self.config.mirror_frame and self.source_mode == "webcam":
                frame = cv2.flip(frame, 1)

            self._set_status("live", None)
            self._publish_frame(frame, time.perf_counter())

            if self.source_mode == "video":
                sleep_dur = target_interval - (time.perf_counter() - loop_start)
                if sleep_dur > 0:
                    time.sleep(sleep_dur)

    def _publish_frame(self, frame: np.ndarray, ts: float) -> None:
        self._frame_counter += 1
        packet = FramePacket(
            frame=frame,
            timestamp=ts,
            frame_id=self._frame_counter,
            source_fps=self._actual_fps,
        )
        with self._lock:
            self._latest_packet = packet

    def _handle_reconnect(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        time.sleep(self.config.reconnect_interval_sec)
        if self._stop_event.is_set():
            return

        if self._open_capture():
            self._consecutive_failures = 0
            self._set_status("live", None)
            logger.info("Reconnected video source successfully.")
        else:
            self._set_status("disconnected", f"Camera {self.config.camera_index} disconnected.")
