"""Application entry point for JuggleCount AI (GUI and headless CLI modes)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

if getattr(sys, "frozen", False):
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

import cv2

from config import AppConfig
from counting.round_detector import RoundDetectorPipeline
from interface.dashboard import launch_dashboard
from interface.visualizer import FrameVisualizer
from utils.camera import AsyncVideoSource
from utils.hardware import detect_hardware
from utils.logging import setup_logging


logger = setup_logging("jugglecount.app")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JuggleCount AI — Real-Time Juggling Round Counter")
    parser.add_argument("--headless", action="store_true", help="Run without Qt GUI (for CLI / automated benchmarking)")
    parser.add_argument("--source", choices=["webcam", "video", "synthetic"], default="webcam", help="Input source mode")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Path to video file when --source video")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--fps", type=int, default=60, help="Capture FPS")
    parser.add_argument("--strategy", choices=["hybrid", "yolo", "rfdetr", "motion_hsv", "hsv_contour"], default="hybrid")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--yolo-model", type=str, default=None, help="Path to custom YOLO .pt or .onnx model")
    parser.add_argument("--rfdetr-model", type=str, default=None, help="Path to fine-tuned RF-DETR checkpoint")
    parser.add_argument("--tiling", action="store_true", help="Enable 2x2 overlapping grid slicing for tiny balls")
    parser.add_argument("--max-seconds", type=float, default=10.0, help="Max duration in headless mode")
    parser.add_argument("--show-cv-window", action="store_true", help="Show OpenCV debug window in headless mode")
    parser.add_argument("--debug", action="store_true", help="Enable full detection/tracking debug overlays")
    parser.add_argument("--no-debug", action="store_true", help="Start in clean camera-first normal mode (default)")
    parser.add_argument("--show-rejected", action="store_true", help="Show verbose candidate rejection overlays")
    return parser.parse_args(argv)


def run_headless(cfg: AppConfig, args: argparse.Namespace) -> int:
    hw = detect_hardware(cfg.device_preference)
    logger.info("Hardware backend: %s", hw.backend_label)

    if args.source == "synthetic":
        from interface.dashboard import _SyntheticHandDetectorProxy
        from tests.synthetic import SyntheticCascadeScenario

        scenario = SyntheticCascadeScenario(width=cfg.camera.width, height=cfg.camera.height, fps=cfg.camera.fps)
        pipeline = RoundDetectorPipeline(
            cfg,
            hardware=hw,
            hand_detector=_SyntheticHandDetectorProxy(cfg.detection, scenario),
        )
        source = AsyncVideoSource(cfg.camera, source_mode="synthetic", synthetic_generator=scenario.generate_frame)
    else:
        pipeline = RoundDetectorPipeline(cfg, hardware=hw)
        source = AsyncVideoSource(cfg.camera, source_mode=args.source, video_path=args.video)

    visualizer = FrameVisualizer(cfg)
    if not source.start():
        logger.error("Failed to open video source: %s", source.last_error)
        pipeline.close()
        return 1

    pipeline.metrics.start_session()
    start_t = time.perf_counter()
    last_id = -1

    try:
        while (time.perf_counter() - start_t) < args.max_seconds:
            pkt = source.read_latest()
            if pkt is None or pkt.frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = pkt.frame_id
            out = pipeline.process_frame(pkt.frame, timestamp=pkt.timestamp)
            if out.new_round is not None:
                logger.info(
                    "ROUND #%d | Ball #%d (%s) | Start=%s | Dur=%.2fs | Conf=%.2f",
                    out.new_round.round_index,
                    out.new_round.reference_ball_id,
                    out.new_round.ball_color,
                    out.new_round.starting_hand,
                    out.new_round.duration_sec,
                    out.new_round.confidence,
                )
            if args.show_cv_window:
                vis = visualizer.render(pkt.frame, out, pipeline.metrics.current_fps)
                cv2.imshow("JuggleCount AI (Headless Preview)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        source.stop()
        pipeline.close()
        if args.show_cv_window:
            cv2.destroyAllWindows()

    logger.info("Session Summary: %s", pipeline.metrics.snapshot())
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cfg = AppConfig()
    cfg.device_preference = args.device
    cfg.camera.camera_index = args.camera
    cfg.camera.width = args.width
    cfg.camera.height = args.height
    cfg.camera.fps = args.fps
    cfg.detection.strategy = "motion_hsv" if (args.source == "synthetic" and args.strategy == "hybrid") else args.strategy
    if args.yolo_model is not None:
        cfg.detection.yolo_model_path = args.yolo_model
    if args.rfdetr_model is not None:
        cfg.detection.rfdetr_model_path = args.rfdetr_model
    cfg.detection.enable_tiling = args.tiling
    if args.debug and not args.no_debug:
        cfg.debug_detection_mode = True
    elif args.no_debug:
        cfg.debug_detection_mode = False
    cfg.show_rejected_debug = args.show_rejected

    if args.headless:
        return run_headless(cfg, args)
    return launch_dashboard(cfg)


if __name__ == "__main__":
    sys.exit(main())
