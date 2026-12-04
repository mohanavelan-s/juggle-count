"""Fixed 9-condition benchmark comparing Old Heuristic, New ByteTrack+Physical, YOLO, and RF-DETR."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DetectionConfig, TrackingConfig
from detection.ball_detector import (
    BaseBallDetector,
    HSVContourBallDetector,
    MotionHSVBallDetector,
    TiledDetectorWrapper,
    YOLOBallDetector,
)
from detection.rfdetr_detector import RFDETRBallDetector
from tests.synthetic import SyntheticCascadeScenario
from tracking.ball_tracker import BallTracker
from utils.hardware import detect_hardware


def _build_fixed_9_condition_suite(fps: int = 30) -> List[Tuple[str, List[Tuple[np.ndarray, Dict[str, Tuple[float, float]], float]]]]:
    """Create deterministic fixed test clips covering all 9 required scenarios."""
    suite = []

    # 1. Empty background
    frames_empty = []
    for i in range(30):
        frames_empty.append((np.full((560, 800, 3), 34, dtype=np.uint8), {}, i / float(fps)))
    suite.append(("1_empty_background", frames_empty))

    # 2. Shirt logos (moving printed badge + text)
    frames_shirt = []
    for i in range(30):
        t = i / float(fps)
        fr = np.full((560, 800, 3), 38, dtype=np.uint8)
        sx = int(400 + 20 * math.sin(t * 5.0))
        cv2.circle(fr, (sx, 360), 26, (40, 40, 215), -1)
        cv2.putText(fr, "PRO", (sx - 21, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2)
        cv2.line(fr, (sx - 18, 345), (sx + 18, 375), (30, 30, 30), 2)
        frames_shirt.append((fr, {}, t))
    suite.append(("2_shirt_logos", frames_shirt))

    # 3. Outdoor trees (swaying green foliage clusters)
    frames_trees = []
    for i in range(30):
        t = i / float(fps)
        fr = np.full((560, 800, 3), 48, dtype=np.uint8)
        fx = int(180 + 14 * math.cos(t * 4.0))
        for dx, dy in ((-16, -10), (12, -14), (0, 6), (-10, 14), (15, 10)):
            cv2.ellipse(fr, (fx + dx, 180 + dy), (16, 10), 30, 0, 360, (45, 165, 55), -1)
            cv2.line(fr, (fx + dx - 10, 180 + dy), (fx + dx + 10, 180 + dy), (25, 90, 30), 2)
        frames_trees.append((fr, {}, t))
    suite.append(("3_outdoor_trees", frames_trees))

    # 4. Empty hands moving
    frames_hands = []
    for i in range(30):
        t = i / float(fps)
        fr = np.full((560, 800, 3), 32, dtype=np.uint8)
        lx = int(220 + 70 * math.sin(t * 6.0))
        rx = int(580 - 70 * math.sin(t * 6.0))
        for hx in (lx, rx):
            cv2.ellipse(fr, (hx, 390), (34, 42), 0, 0, 360, (92, 122, 178), -1, cv2.LINE_AA)
        frames_hands.append((fr, {}, t))
    suite.append(("4_empty_hands", frames_hands))

    # 5..9: Ball scenarios using deterministic SyntheticCascadeScenario
    ball_configs = [
        ("5_stationary_balls", SyntheticCascadeScenario(fps=fps, stationary_only=True), 35),
        ("6_moving_balls", SyntheticCascadeScenario(fps=fps, num_rounds=2, speed_multiplier=1.2), 50),
        ("7_motion_blur", SyntheticCascadeScenario(fps=fps, num_rounds=2, motion_blur_ksize=9), 50),
        ("8_occlusion", SyntheticCascadeScenario(fps=fps, num_rounds=2, occlusion_window=(0.35, 0.52)), 50),
        ("9_three_ball_cascade", SyntheticCascadeScenario(fps=fps, num_rounds=3), 75),
    ]
    for name, scen, n_frames in ball_configs:
        seq = []
        for i in range(n_frames):
            fr, tr = scen.generate_step(i)
            gt = {c: tr.ball_centers[c] for c, vis in tr.visible_balls.items() if vis}
            seq.append((fr, gt, tr.timestamp))
        suite.append((name, seq))

    return suite


def benchmark_detector_and_tracker(
    label: str,
    detector: BaseBallDetector,
    tracker_cfg: TrackingConfig,
    suite: List[Tuple[str, List[Tuple[np.ndarray, Dict[str, Tuple[float, float]], float]]]],
    fps: float = 30.0,
) -> Dict[str, object]:
    """Run detector + tracker on identical fixed clips and report P, R, F1, FP/min, FN, ID switches, FPS, latency."""
    tp = fp = fn = id_switches = 0
    latencies_ms: List[float] = []
    total_frames = 0
    per_condition: Dict[str, Dict[str, float]] = {}

    for cond_name, frames in suite:
        detector.reset()
        tracker = BallTracker(tracker_cfg)
        c_tp = c_fp = c_fn = c_switches = 0
        last_gt_to_track: Dict[str, int] = {}
        known_centers: List[Tuple[float, float]] = []

        for fr, gt_dict, ts in frames:
            total_frames += 1
            t0 = time.perf_counter()
            dets = detector.detect(fr, known_centers=known_centers)
            tracks = tracker.update(dets, timestamp=ts)
            known_centers = [tr.center for tr in tracks if tr.is_confirmed and not tr.is_predicted]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            gt_items = list(gt_dict.items())
            matched_gt = set()

            # Evaluate actual (non-predicted) detections for P/R/F1
            for d in dets:
                best_k = None
                best_dist = float("inf")
                for c_name, gt_pt in gt_items:
                    if c_name in matched_gt:
                        continue
                    dist = math.hypot(d.center[0] - gt_pt[0], d.center[1] - gt_pt[1])
                    if dist <= 32.0 and dist < best_dist:
                        best_dist = dist
                        best_k = c_name
                if best_k is not None:
                    matched_gt.add(best_k)
                    c_tp += 1
                else:
                    c_fp += 1
            c_fn += len(gt_items) - len(matched_gt)

            # Evaluate confirmed non-predicted track ID switches via 1-to-1 Hungarian matching
            conf_tracks = [tr for tr in tracks if tr.is_confirmed and not tr.is_predicted]
            if gt_items and conf_tracks:
                from scipy.optimize import linear_sum_assignment

                cost_m = np.full((len(gt_items), len(conf_tracks)), 1e6, dtype=np.float64)
                for gi, (_cname, gpt) in enumerate(gt_items):
                    for ti, tr in enumerate(conf_tracks):
                        d_px = math.hypot(tr.center[0] - gpt[0], tr.center[1] - gpt[1])
                        if d_px <= 42.0:
                            cost_m[gi, ti] = d_px
                ri, ci = linear_sum_assignment(cost_m)
                for gi, ti in zip(ri, ci):
                    if cost_m[gi, ti] < 1e5:
                        c_name = gt_items[gi][0]
                        tid = conf_tracks[ti].track_id
                        prev_tid = last_gt_to_track.get(c_name)
                        if prev_tid is not None and prev_tid != tid:
                            c_switches += 1
                        last_gt_to_track[c_name] = tid

        tp += c_tp
        fp += c_fp
        fn += c_fn
        id_switches += c_switches
        per_condition[cond_name] = {"tp": float(c_tp), "fp": float(c_fp), "fn": float(c_fn), "id_switches": float(c_switches)}

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / max(1e-9, precision + recall)) if (precision + recall) > 0 else 0.0
    duration_min = (total_frames / fps) / 60.0
    avg_ms = sum(latencies_ms) / max(1, len(latencies_ms))
    # Skip frame-0 warmup spike for steady-state FPS if >10 frames
    steady_ms = sum(latencies_ms[1:]) / max(1, len(latencies_ms) - 1) if len(latencies_ms) > 10 else avg_ms

    return {
        "model": label,
        "frames": total_frames,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives_per_min": round(fp / max(1e-6, duration_min), 2),
        "missed_detections": fn,
        "id_switches": id_switches,
        "avg_latency_ms": round(steady_ms, 2),
        "fps": round(1000.0 / max(0.05, steady_ms), 1),
        "per_condition": per_condition,
    }


def run_all_benchmarks(
    custom_yolo: Optional[str] = None,
    custom_rfdetr: Optional[str] = None,
) -> List[Dict[str, object]]:
    hw = detect_hardware("auto")
    suite = _build_fixed_9_condition_suite(fps=30)

    # 1. Old baseline heuristic (un-gated HSV, low saturation/circularity, 2-hit confirmation)
    old_det_cfg = DetectionConfig(
        strategy="hsv_contour",
        min_circularity=0.40,
        min_saturation_mean=60.0,
        max_core_edge_density=1.0,
        min_core_color_purity=0.0,
    )
    old_trk_cfg = TrackingConfig(min_hits_to_confirm=2, new_track_confidence=0.25, recovery_confidence=0.25)

    # 2. Upgraded physical + ByteTrack pipeline
    new_det_cfg = DetectionConfig(strategy="motion_hsv")
    new_trk_cfg = TrackingConfig()

    # 3. YOLO (`yolo11n.pt` COCO audit baseline, 960px + 2x2 tiled, or custom model)
    yolo_path = custom_yolo or "yolo11n.pt"
    yolo_cfg = DetectionConfig(yolo_model_path=yolo_path, yolo_imgsz=960, yolo_confidence=0.18)
    yolo_det = YOLOBallDetector(yolo_cfg, device=hw.device, allow_coco_audit=(custom_yolo is None))
    yolo_tiled = TiledDetectorWrapper(yolo_det, overlap=0.20)

    # 4. RF-DETR (`RFDETRNano` COCO audit baseline or custom fine-tuned checkpoint)
    rf_cfg = DetectionConfig(rfdetr_model_path=custom_rfdetr, rfdetr_variant="nano", rfdetr_confidence=0.18)
    rf_det = RFDETRBallDetector(rf_cfg, device=hw.device, allow_coco_audit=(custom_rfdetr is None))

    candidates: List[Tuple[str, BaseBallDetector, TrackingConfig]] = [
        ("1_old_heuristic_baseline", HSVContourBallDetector(old_det_cfg), old_trk_cfg),
        ("2_upgraded_motion_texture_bytetrack", MotionHSVBallDetector(new_det_cfg), new_trk_cfg),
    ]
    if yolo_det.is_ready:
        candidates.append(("3a_yolo11n_960_cuda", yolo_det, new_trk_cfg))
        candidates.append(("3b_yolo11n_tiled_2x2", yolo_tiled, new_trk_cfg))
    if rf_det.is_ready:
        candidates.append(("4_rfdetr_nano_cuda", rf_det, new_trk_cfg))

    results = []
    for label, det, tcfg in candidates:
        res = benchmark_detector_and_tracker(label, det, tcfg, suite)
        results.append(res)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Old Heuristic, Upgraded ByteTrack, YOLO, and RF-DETR")
    parser.add_argument("--yolo-model", default=None)
    parser.add_argument("--rfdetr-model", default=None)
    args = parser.parse_args()

    out = run_all_benchmarks(custom_yolo=args.yolo_model, custom_rfdetr=args.rfdetr_model)
    out_path = Path("exports/model_benchmark_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for row in out:
        print(
            f"{row['model']:36s} | P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
            f"FP/min={row['false_positives_per_min']:6.1f} FN={row['missed_detections']:3d} "
            f"IDsw={row['id_switches']:2d} {row['avg_latency_ms']:6.2f}ms ({row['fps']:5.1f} FPS)"
        )
