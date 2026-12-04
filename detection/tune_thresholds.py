"""Validation Precision-Recall threshold calibration tool for ByteTrack confidence gates."""

from __future__ import annotations

import json
import math
from typing import Dict, List, Tuple

from config import DetectionConfig
from detection.ball_detector import BaseBallDetector, HSVContourBallDetector
from tests.synthetic import SyntheticCascadeScenario


def compute_pr_curve(
    detector: BaseBallDetector,
    frames_and_gt: List[Tuple[object, List[Tuple[float, float]]]],
    thresholds: List[float] | None = None,
) -> Dict[str, object]:
    """Sweep confidence thresholds and compute Precision, Recall, F1, and recommended thresholds."""
    thresholds = thresholds or [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    raw_per_frame = []
    for frame, gt_pts in frames_and_gt:
        dets = detector.detect(frame)
        raw_per_frame.append((dets, gt_pts))

    curve = []
    best_f1 = -1.0
    best_new_track_thresh = 0.45
    best_recovery_thresh = 0.20

    for thresh in thresholds:
        tp = fp = fn = 0
        for dets, gt_pts in raw_per_frame:
            kept = [d for d in dets if d.confidence >= thresh]
            matched = set()
            for d in kept:
                best_idx = None
                best_dist = float("inf")
                for idx, gt in enumerate(gt_pts):
                    if idx in matched:
                        continue
                    dist = math.hypot(d.center[0] - gt[0], d.center[1] - gt[1])
                    if dist <= 26.0 and dist < best_dist:
                        best_dist = dist
                        best_idx = idx
                if best_idx is not None:
                    matched.add(best_idx)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_pts) - len(matched)

        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / max(1e-9, p + r)) if (p + r) > 0 else 0.0
        curve.append(
            {
                "threshold": thresh,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_new_track_thresh = thresh

    # Select recovery threshold at the lowest point that retains >= 0.80 precision or max recall
    high_rec_points = [pt for pt in curve if pt["precision"] >= 0.85]
    if high_rec_points:
        best_recovery_thresh = min(pt["threshold"] for pt in high_rec_points)

    return {
        "curve": curve,
        "recommended_new_track_confidence": best_new_track_thresh,
        "recommended_recovery_confidence": min(best_new_track_thresh, best_recovery_thresh),
    }


if __name__ == "__main__":
    scen = SyntheticCascadeScenario(fps=30, num_rounds=2, add_background_clutter=True)
    seq = []
    for i in range(60):
        fr, tr = scen.generate_step(i)
        gt = [tr.ball_centers[c] for c, vis in tr.visible_balls.items() if vis]
        seq.append((fr, gt))
    res = compute_pr_curve(HSVContourBallDetector(DetectionConfig()), seq)
    print(json.dumps(res, indent=2))
