"""Unified before/after evaluation benchmark for JuggleCount AI detection & background optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from config import AppConfig
from counting.round_detector import RoundDetectorPipeline
from detection.evaluate_dataset import _box_iou, _load_yolo_gt_boxes
from tests.synthetic import SyntheticCascadeScenario


def evaluate_labelled_split(
    pipe: RoundDetectorPipeline,
    images_dir: Path,
    labels_dir: Path,
    conf_thresh: float = 0.34,
    iou_thresh: float = 0.35,
    fps_assumed: float = 30.0,
) -> Dict[str, object]:
    """Evaluate active ball_detector (with pipeline config) on labelled images."""
    img_paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    tp = fp = fn = 0
    lats_ms: List[float] = []
    by_scene: Dict[str, Dict[str, int]] = {
        "indoor": {"tp": 0, "fp": 0, "fn": 0, "frames": 0},
        "outdoor": {"tp": 0, "fp": 0, "fn": 0, "frames": 0},
    }

    # Warmup once
    if img_paths:
        warm = cv2.imread(str(img_paths[0]))
        if warm is not None:
            pipe.ball_detector.detect_with_debug(warm)

    for idx, p in enumerate(img_paths):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        fh, fw = frame.shape[:2]
        gt = _load_yolo_gt_boxes(labels_dir / f"{p.stem}.txt", fw, fh)

        t0 = time.perf_counter()
        raw_res = pipe.ball_detector.detect_with_debug(frame)
        pipe.bg_suppressor.reset()
        res, _ = pipe.bg_suppressor.filter_detections(frame, raw_res)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = [
            (float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3]))
            for d in res.accepted
            if d.confidence >= conf_thresh
        ]
        matched = set()
        ftp = ffp = 0
        for pb in preds:
            best_i = -1
            best_iou = 0.0
            for gi, gb in enumerate(gt):
                if gi in matched:
                    continue
                iou = _box_iou(pb, gb)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0:
                matched.add(best_i)
                ftp += 1
            else:
                ffp += 1
        ffn = len(gt) - len(matched)
        tp += ftp
        fp += ffp
        fn += ffn

        sc = "outdoor" if "outdoor" in p.stem.lower() else "indoor"
        by_scene[sc]["tp"] += ftp
        by_scene[sc]["fp"] += ffp
        by_scene[sc]["fn"] += ffn
        by_scene[sc]["frames"] += 1

    n = max(1, len(lats_ms))
    dur_min = (n / fps_assumed) / 60.0
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    avg_ms = sum(lats_ms) / n
    return {
        "frames": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fp_per_min": round(fp / max(1e-6, dur_min), 2),
        "avg_det_ms": round(avg_ms, 2),
        "det_fps": round(1000.0 / max(1e-3, avg_ms), 1),
        "by_scene": by_scene,
    }


def evaluate_indoor_hard_negatives(pipe: RoundDetectorPipeline) -> Dict[str, object]:
    """Run full pipeline sequentially over indoor desk/shirt negatives + synthetic logos/foliage."""
    pipe.reset()
    desk_imgs = sorted(Path("data/raw_sessions/indoor_juggle_01/images").glob("*.jpg"))[139:]
    raw_fp = 0
    conf_track_frames = 0
    lats: List[float] = []

    for idx, p in enumerate(desk_imgs):
        fr = cv2.imread(str(p))
        if fr is None:
            continue
        out = pipe.process_frame(fr, timestamp=idx / 30.0)
        lats.append(out.latency_ms)
        raw_fp += sum(1 for d in out.detections if d.confidence >= pipe.config.tracking.new_track_confidence)
        conf_track_frames += sum(1 for t in out.tracks if t.is_confirmed)
    rounds_desk = pipe.state_machine.round_count

    # Synthetic stationary circle/logo clutter (wall clock + shirt graphic circles + foliage)
    pipe.reset()
    rng = np.random.default_rng(42)
    base = np.full((720, 1280, 3), 45, dtype=np.uint8)
    # Draw shirt logo + circular wall clock + green foliage texture
    cv2.circle(base, (1050, 140), 34, (220, 220, 220), -1)  # white clock face
    cv2.circle(base, (1050, 140), 34, (40, 40, 40), 3)
    cv2.circle(base, (640, 430), 22, (20, 120, 240), -1)  # orange shirt logo print
    cv2.putText(base, "CLUB", (600, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    for k in range(25):
        cv2.circle(base, (120 + (k % 5) * 35, 160 + (k // 5) * 30), 16, (30, 130, 40), -1)  # tree foliage blobs

    syn_conf_frames = 0
    syn_raw_fp = 0
    for i in range(60):
        noisy = np.clip(base.astype(np.int16) + rng.integers(-3, 4, size=base.shape), 0, 255).astype(np.uint8)
        out = pipe.process_frame(noisy, timestamp=i / 30.0)
        syn_raw_fp += sum(1 for d in out.detections if d.confidence >= pipe.config.tracking.new_track_confidence)
        syn_conf_frames += sum(1 for t in out.tracks if t.is_confirmed)
    rounds_syn = pipe.state_machine.round_count
    pipe.reset()

    n_total = max(1, len(desk_imgs) + 60)
    return {
        "indoor_desk_frames": len(desk_imgs),
        "indoor_desk_raw_fp": raw_fp,
        "indoor_desk_confirmed_fp_frames": conf_track_frames,
        "indoor_desk_false_rounds": rounds_desk,
        "synthetic_clutter_frames": 60,
        "synthetic_clutter_raw_fp": syn_raw_fp,
        "synthetic_clutter_confirmed_fp_frames": syn_conf_frames,
        "synthetic_clutter_false_rounds": rounds_syn,
        "avg_pipeline_ms": round(sum(lats) / max(1, len(lats)), 2),
        "total_frames": n_total,
    }


def evaluate_video_tracking_and_counting(
    pipe: RoundDetectorPipeline,
    videos_and_expected: List[Tuple[str, int]],
) -> List[Dict[str, object]]:
    """Run full pipeline sequentially across real juggling videos and measure ID switches & round errors."""
    results: List[Dict[str, object]] = []
    for vname, expected_rounds in videos_and_expected:
        pipe.reset()
        cap = cv2.VideoCapture(f"data/real_juggle_videos/{vname}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fidx = 0
        lats: List[float] = []
        unique_confirmed_ids = set()
        miss_l = miss_r = 0
        rounds = []

        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out = pipe.process_frame(fr, timestamp=fidx / fps)
            if fidx > 1:
                lats.append(out.latency_ms)
            for t in out.tracks:
                if t.is_confirmed:
                    unique_confirmed_ids.add(t.track_id)
            if "left" not in out.hands:
                miss_l += 1
            if "right" not in out.hands:
                miss_r += 1
            if out.new_round is not None:
                rounds.append((fidx, out.new_round.round_index, out.new_round.reference_ball_id))
            fidx += 1
        cap.release()

        avg_ms = sum(lats) / max(1, len(lats))
        # For a 3-ball juggle, >3 unique confirmed IDs indicates ID switches / transient FP tracks
        id_switches = max(0, len(unique_confirmed_ids) - 3)
        obs = len(rounds)
        results.append(
            {
                "video": vname,
                "frames": fidx,
                "source_fps": round(fps, 2),
                "unique_confirmed_ids": len(unique_confirmed_ids),
                "id_switches_excess": id_switches,
                "expected_rounds": expected_rounds,
                "observed_rounds": obs,
                "round_error": abs(obs - expected_rounds),
                "miss_left": miss_l,
                "miss_right": miss_r,
                "avg_pipeline_ms": round(avg_ms, 2),
                "pipeline_fps": round(1000.0 / max(1e-3, avg_ms), 1),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs optimized JuggleCount pipeline")
    parser.add_argument("--save", default=None, help="Optional JSON output path")
    parser.add_argument("--strategy", default=None, help="Override strategy (default: AppConfig.detection.strategy)")
    args = parser.parse_args()

    cfg = AppConfig()
    if args.strategy:
        cfg.detection.strategy = args.strategy
    pipe = RoundDetectorPipeline(cfg)

    report = {
        "active_config": {
            "strategy": cfg.detection.strategy,
            "rfdetr_model_path": cfg.detection.rfdetr_model_path,
            "yolo_model_path": cfg.detection.yolo_model_path,
            "min_candidate_confidence": cfg.detection.min_candidate_confidence,
            "new_track_confidence": cfg.tracking.new_track_confidence,
            "recovery_confidence": cfg.tracking.recovery_confidence,
            "min_confirm_confidence": cfg.tracking.min_confirm_confidence,
            "min_hits_to_confirm": cfg.tracking.min_hits_to_confirm,
            "min_event_confidence": cfg.counting.min_event_confidence,
            "roi_enabled": getattr(cfg.detection, "roi_enabled", False),
            "roi_mode": getattr(cfg.detection, "roi_mode", "off"),
            "yolo_imgsz": cfg.detection.yolo_imgsz,
            "camera_res": f"{cfg.camera.width}x{cfg.camera.height}",
            "hardware": pipe.hardware.backend_label,
        },
        "test_split": evaluate_labelled_split(
            pipe,
            Path("data/juggle_dataset/images/test"),
            Path("data/juggle_dataset/labels/test"),
            conf_thresh=cfg.tracking.new_track_confidence,
        ),
        "indoor_and_clutter_negatives": evaluate_indoor_hard_negatives(pipe),
        "videos": evaluate_video_tracking_and_counting(
            pipe,
            [
                ("threeballcascadeandfourfourone.mp4", 5),
                ("threeballcascadeandclawcatches.mp4", 6),
                ("unseen_cascade3.mp4", 2),
            ],
        ),
    }
    pipe.close()

    txt = json.dumps(report, indent=2)
    print(txt)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
