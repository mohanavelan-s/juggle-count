"""Quantitative evaluation harness for real YOLO-labelled juggling datasets (indoor/outdoor/negatives)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2

from config import DetectionConfig
from detection.ball_detector import (
    BaseBallDetector,
    HSVContourBallDetector,
    MotionHSVBallDetector,
    YOLOBallDetector,
)
from detection.hand_detector import HandDetector
from utils.hardware import detect_hardware


def _load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> List[Tuple[float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes: List[Tuple[float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = [float(v) for v in parts]
        x1 = (cx - 0.5 * bw) * img_w
        y1 = (cy - 0.5 * bh) * img_h
        x2 = (cx + 0.5 * bw) * img_w
        y2 = (cy + 0.5 * bh) * img_h
        boxes.append((x1, y1, x2, y2))
    return boxes


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def evaluate_on_labelled_dataset(
    detector: BaseBallDetector,
    images_dir: Path,
    labels_dir: Path,
    fps_assumed: float = 30.0,
    iou_threshold: float = 0.35,
    use_hands: bool = True,
) -> Dict[str, object]:
    """Evaluate a detector on real labelled frames and compute P/R/F1, FP/min, FN, and latency."""
    image_paths = sorted(
        list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png"))
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    hand_detector = HandDetector(DetectionConfig()) if use_hands else None
    tp = fp = fn = 0
    latencies_ms: List[float] = []
    by_scene: Dict[str, Dict[str, int]] = {
        "indoor": {"tp": 0, "fp": 0, "fn": 0, "frames": 0},
        "outdoor": {"tp": 0, "fp": 0, "fn": 0, "frames": 0},
    }

    try:
        for idx, img_path in enumerate(image_paths):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            fh, fw = frame.shape[:2]
            gt_boxes = _load_yolo_gt_boxes(labels_dir / f"{img_path.stem}.txt", fw, fh)

            hands = hand_detector.detect(frame, timestamp_sec=idx / fps_assumed) if hand_detector else None
            t0 = time.perf_counter()
            dets = detector.detect(frame, hands=hands)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_boxes = [(float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3])) for d in dets]
            matched_gt = set()
            frame_tp = 0
            frame_fp = 0
            for pb in pred_boxes:
                best_iou = 0.0
                best_idx: Optional[int] = None
                for g_idx, gb in enumerate(gt_boxes):
                    if g_idx in matched_gt:
                        continue
                    iou = _box_iou(pb, gb)
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_idx = g_idx
                if best_idx is not None:
                    matched_gt.add(best_idx)
                    frame_tp += 1
                else:
                    frame_fp += 1
            frame_fn = len(gt_boxes) - len(matched_gt)

            tp += frame_tp
            fp += frame_fp
            fn += frame_fn

            scene = "outdoor" if "outdoor" in img_path.stem.lower() else "indoor"
            by_scene[scene]["tp"] += frame_tp
            by_scene[scene]["fp"] += frame_fp
            by_scene[scene]["fn"] += frame_fn
            by_scene[scene]["frames"] += 1
    finally:
        if hand_detector is not None:
            hand_detector.close()

    total_frames = max(1, len(latencies_ms))
    duration_min = (total_frames / fps_assumed) / 60.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall / max(1e-9, precision + recall)) if (precision + recall) > 0 else 0.0

    scene_metrics: Dict[str, Dict[str, float]] = {}
    for sname, counts in by_scene.items():
        if counts["frames"] == 0:
            continue
        sp = counts["tp"] / max(1, counts["tp"] + counts["fp"])
        sr = counts["tp"] / max(1, counts["tp"] + counts["fn"])
        sf1 = (2 * sp * sr / max(1e-9, sp + sr)) if (sp + sr) > 0 else 0.0
        scene_metrics[sname] = {
            "frames": float(counts["frames"]),
            "precision": round(sp, 4),
            "recall": round(sr, 4),
            "f1": round(sf1, 4),
            "fp": float(counts["fp"]),
            "fn": float(counts["fn"]),
        }

    return {
        "detector": detector.name,
        "frames_evaluated": total_frames,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives_per_min": round(fp / max(1e-6, duration_min), 2),
        "missed_detections": fn,
        "true_positives": tp,
        "false_positives": fp,
        "avg_latency_ms": round(sum(latencies_ms) / total_frames, 3),
        "by_scene": scene_metrics,
    }


if __name__ == "__main__":
    from detection.rfdetr_detector import RFDETRBallDetector
    from detection.ball_detector import TiledDetectorWrapper

    parser = argparse.ArgumentParser(description="Evaluate ball detectors on a YOLO-labelled dataset")
    parser.add_argument("--images", default="data/juggle_dataset/images/test")
    parser.add_argument("--labels", default="data/juggle_dataset/labels/test")
    parser.add_argument("--yolo-model", default=None, help="Path to custom trained ball model")
    parser.add_argument("--rfdetr-model", default=None, help="Path to custom trained RF-DETR model")
    parser.add_argument("--coco-baseline", default=None, help="Optional COCO baseline model (e.g., yolo11n.pt)")
    parser.add_argument("--conf", type=float, default=0.45, help="Decision confidence threshold for learned detectors")
    parser.add_argument("--tiling", action="store_true", help="Also evaluate 2x2 tiled custom YOLO")
    args = parser.parse_args()

    cfg = DetectionConfig()
    hw = detect_hardware("auto")
    detectors: List[Tuple[str, BaseBallDetector]] = [
        ("old_heuristic_hsv", HSVContourBallDetector(cfg)),
        ("upgraded_motion_hsv", MotionHSVBallDetector(cfg)),
    ]
    if args.coco_baseline:
        coco_cfg = DetectionConfig(yolo_model_path=args.coco_baseline, yolo_confidence=args.conf, min_candidate_confidence=args.conf)
        detectors.append(("yolo_coco_audit", YOLOBallDetector(coco_cfg, device=hw.device, allow_coco_audit=True)))
        rf_coco_cfg = DetectionConfig(rfdetr_confidence=args.conf, min_candidate_confidence=args.conf)
        detectors.append(("rfdetr_coco_audit", RFDETRBallDetector(rf_coco_cfg, device=hw.device, allow_coco_audit=True)))
    if args.yolo_model:
        custom_cfg = DetectionConfig(yolo_model_path=args.yolo_model, yolo_confidence=args.conf, min_candidate_confidence=args.conf)
        ydet = YOLOBallDetector(custom_cfg, device=hw.device)
        detectors.append(("custom_yolo_960", ydet))
        if args.tiling:
            detectors.append(("custom_yolo_tiled", TiledDetectorWrapper(ydet, overlap=0.20)))
    if args.rfdetr_model:
        rf_cfg = DetectionConfig(rfdetr_model_path=args.rfdetr_model, rfdetr_confidence=args.conf, min_candidate_confidence=args.conf)
        detectors.append(("custom_rfdetr_nano", RFDETRBallDetector(rf_cfg, device=hw.device)))

    results = []
    for label, det in detectors:
        res = evaluate_on_labelled_dataset(det, Path(args.images), Path(args.labels))
        res["label"] = label
        results.append(res)
        print(json.dumps(res, indent=2))
