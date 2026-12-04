"""Session statistics, rolling performance telemetry, and CSV/JSON export."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional


@dataclass
class RoundRecord:
    """Structured record of a single verified completed juggling round."""

    round_index: int
    reference_ball_id: int
    ball_color: str
    starting_hand: str
    duration_sec: float
    confidence: float
    timestamp_sec: float


class SessionMetrics:
    """Maintains live session statistics, latency, FPS, and exportable logs."""

    def __init__(self, device_label: str = "CPU") -> None:
        self.device_label = device_label
        self.reset()

    def reset(self) -> None:
        self._start_time: Optional[float] = None
        self._pause_started: Optional[float] = None
        self._paused_total_sec: float = 0.0
        self._is_paused: bool = False

        self.total_rounds: int = 0
        self.frames_processed: int = 0
        self.tracked_balls: int = 0
        self.tracking_interruptions: int = 0
        self.counting_confidence: float = 0.0
        self.last_state: str = "IDLE"

        self._frame_times: Deque[float] = deque(maxlen=60)
        self._latencies_ms: Deque[float] = deque(maxlen=60)
        self._all_latencies_ms: List[float] = []
        self._round_records: List[RoundRecord] = []

    def start_session(self) -> None:
        now = time.perf_counter()
        if self._start_time is None:
            self._start_time = now
        elif self._is_paused and self._pause_started is not None:
            self._paused_total_sec += now - self._pause_started
            self._pause_started = None
            self._is_paused = False

    def pause_session(self) -> None:
        if not self._is_paused:
            self._pause_started = time.perf_counter()
            self._is_paused = True

    def resume_session(self) -> None:
        if self._is_paused and self._pause_started is not None:
            self._paused_total_sec += time.perf_counter() - self._pause_started
            self._pause_started = None
            self._is_paused = False

    def record_frame(
        self,
        latency_ms: float,
        tracked_balls: int,
        confidence: float,
        state_name: str,
        interruption_delta: int = 0,
    ) -> None:
        now = time.perf_counter()
        if self._start_time is None:
            self._start_time = now
        self.frames_processed += 1
        self._frame_times.append(now)
        self._latencies_ms.append(latency_ms)
        if len(self._all_latencies_ms) < 20000:
            self._all_latencies_ms.append(latency_ms)
        self.tracked_balls = tracked_balls
        self.counting_confidence = confidence
        self.last_state = state_name
        self.tracking_interruptions += interruption_delta

    def record_round(self, record: RoundRecord) -> None:
        self.total_rounds = record.round_index
        self._round_records.append(record)

    @property
    def session_duration_sec(self) -> float:
        if self._start_time is None:
            return 0.0
        now = self._pause_started if (self._is_paused and self._pause_started is not None) else time.perf_counter()
        return max(0.0, now - self._start_time - self._paused_total_sec)

    @property
    def current_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 1e-6:
            return 0.0
        return (len(self._frame_times) - 1) / span

    @property
    def avg_latency_ms(self) -> float:
        if not self._latencies_ms:
            return 0.0
        return sum(self._latencies_ms) / len(self._latencies_ms)

    @property
    def overall_avg_latency_ms(self) -> float:
        if not self._all_latencies_ms:
            return 0.0
        return sum(self._all_latencies_ms) / len(self._all_latencies_ms)

    @property
    def round_records(self) -> List[RoundRecord]:
        return list(self._round_records)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_rounds": self.total_rounds,
            "session_duration_sec": round(self.session_duration_sec, 2),
            "current_fps": round(self.current_fps, 1),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "overall_avg_latency_ms": round(self.overall_avg_latency_ms, 2),
            "tracked_balls": self.tracked_balls,
            "tracking_interruptions": self.tracking_interruptions,
            "counting_confidence": round(self.counting_confidence, 3),
            "frames_processed": self.frames_processed,
            "state": self.last_state,
            "device": self.device_label,
        }

    def export_json(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.snapshot(),
            "rounds": [asdict(r) for r in self._round_records],
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    def export_csv(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "round_index",
            "reference_ball_id",
            "ball_color",
            "starting_hand",
            "duration_sec",
            "confidence",
            "timestamp_sec",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in self._round_records:
                writer.writerow(asdict(r))
        return output_path
