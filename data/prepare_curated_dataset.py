"""Curate clean, verified, leakage-free train/val/test YOLO dataset from real videos & webcam sessions."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import List, Tuple

import cv2
import numpy as np


DATASET_ROOT = Path(__file__).resolve().parent / "juggle_dataset"
RAW_DIR = Path(__file__).resolve().parent / "raw_sessions"
VIDEO_DIR = Path(__file__).resolve().parent / "real_juggle_videos"
EXPORTS_DIR = Path(__file__).resolve().parent.parent / "exports"

# Hue targets (OpenCV H in [0..179]; -1 = white/cream) for training-only multi-color ball generalization
RECOLOR_HUES = {
    "red": 2,
    "yellow": 27,
    "green": 58,
    "blue": 108,
    "purple": 142,
    "white": -1,
}


def _apply_directional_motion_blur(
    frame: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    ksize: int,
    angle_deg: float,
    brightness_scale: float = 0.82,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Simulate fast indoor throw motion streak blur + lower brightness on training frames."""
    fh, fw = frame.shape[:2]
    ker = np.zeros((ksize, ksize), dtype=np.float32)
    ker[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2.0, ksize / 2.0), angle_deg, 1.0)
    ker = cv2.warpAffine(ker, M, (ksize, ksize))
    s = float(ker.sum())
    if s > 1e-6:
        ker /= s
    blurred = cv2.filter2D(frame, -1, ker)
    if brightness_scale != 1.0:
        blurred = np.clip(blurred.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)
    rad = np.deg2rad(angle_deg)
    pad_x = int(round(abs(np.cos(rad)) * ksize * 0.35))
    pad_y = int(round(abs(np.sin(rad)) * ksize * 0.35))
    out_boxes: List[Tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        nx1 = max(0, x - pad_x)
        ny1 = max(0, y - pad_y)
        nx2 = min(fw, x + w + pad_x)
        ny2 = min(fh, y + h + pad_y)
        out_boxes.append((nx1, ny1, max(1, nx2 - nx1), max(1, ny2 - ny1)))
    return blurred, out_boxes


def _extract_orange_balls_with_bg(
    frame: np.ndarray,
    med_bg: np.ndarray,
    med_orange: np.ndarray,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """Detect the moving vivid orange juggling balls and reject static reflections."""
    fh, fw = frame.shape[:2]
    diff = np.abs(frame.astype(np.int16) - med_bg.astype(np.int16)).max(axis=2) > 15
    fg = cv2.dilate(diff.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    b = frame[:, :, 0].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    orange = (
        ((hsv[:, :, 0] <= 19) | (hsv[:, :, 0] >= 174))
        & (hsv[:, :, 1] >= 132)
        & (hsv[:, :, 2] >= 95)
        & ((r - b) >= 70)
    ).astype(np.uint8) * 255

    mask = cv2.bitwise_and(orange, fg)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: List[Tuple[int, int, int, int, float]] = []
    ball_mask = np.zeros((fh, fw), dtype=np.uint8)

    for c in contours:
        area = cv2.contourArea(c)
        if area < 90 or area > 5500:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if y < 12 or y + h > fh - 8:
            continue
        if med_orange[y : y + h, x : x + w].mean() > 0.30:
            continue
        raw_boxes.append((x, y, w, h, area))
        cv2.drawContours(ball_mask, [c], -1, 255, -1)

    # Merge nearby split fragments (e.g. a ball occluded across the middle by a finger)
    merged: List[List[float]] = []
    for x, y, w, h, area in sorted(raw_boxes, key=lambda b: b[4], reverse=True):
        cx, cy = x + 0.5 * w, y + 0.5 * h
        placed = False
        for m in merged:
            mx, my, mw, mh, marea = m
            mcx, mcy = mx + 0.5 * mw, my + 0.5 * mh
            if abs(cx - mcx) < max(34.0, 0.55 * (w + mw)) and abs(cy - mcy) < max(34.0, 0.55 * (h + mh)):
                nx1 = min(mx, float(x))
                ny1 = min(my, float(y))
                nx2 = max(mx + mw, float(x + w))
                ny2 = max(my + mh, float(y + h))
                m[0], m[1], m[2], m[3], m[4] = nx1, ny1, nx2 - nx1, ny2 - ny1, marea + area
                placed = True
                break
        if not placed:
            merged.append([float(x), float(y), float(w), float(h), float(area)])

    boxes: List[Tuple[int, int, int, int]] = []
    for mx, my, mw, mh, marea in merged:
        if marea < 320 or mw < 16 or mh < 16:
            continue
        ar = mw / max(1.0, mh)
        if not (0.55 <= ar <= 1.80):
            continue
        boxes.append((int(round(mx)), int(round(my)), int(round(mw)), int(round(mh))))

    return boxes, ball_mask


def _recolor_balls_only(frame: np.ndarray, ball_mask: np.ndarray, target_hue: int) -> np.ndarray:
    """Shift Hue strictly inside ball masks + halo while preserving skin, hands, and background."""
    out = frame.copy()
    dilated = cv2.dilate(ball_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    b = out[:, :, 0].astype(np.int16)
    r = out[:, :, 2].astype(np.int16)
    # Include warm orange blur rim inside dilated mask, avoiding dark black shirt / neutral brick
    region = (dilated > 0) & ((ball_mask > 0) | ((hsv[:, :, 1] >= 75) & ((r - b) >= 28)))
    if target_hue < 0:
        # White/cream ball: low saturation while keeping natural 3D shading highlights
        hsv[:, :, 1][region] = np.clip(hsv[:, :, 1][region].astype(np.int16) * 0.14, 0, 38).astype(np.uint8)
        hsv[:, :, 2][region] = np.clip(hsv[:, :, 2][region].astype(np.int16) + 32, 0, 255).astype(np.uint8)
    else:
        hsv[:, :, 0][region] = np.uint8(target_hue)
        hsv[:, :, 1][region] = np.clip(hsv[:, :, 1][region].astype(np.int16) + 12, 0, 255).astype(np.uint8)
    recolored = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out[region] = recolored[region]
    return out


def _write_yolo_sample(
    img_dir: Path,
    lbl_dir: Path,
    stem: str,
    frame: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
) -> None:
    fh, fw = frame.shape[:2]
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)
    lines = []
    for x, y, w, h in boxes:
        cx = (x + 0.5 * w) / fw
        cy = (y + 0.5 * h) / fh
        bw = w / fw
        bh = h / fh
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _extract_video_frames(video_path: Path) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: List[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        frames.append(f)
    cap.release()
    step = max(1, len(frames) // 50)
    med_bg = np.median(np.stack(frames[::step], axis=0), axis=0).astype(np.uint8)
    hsv_m = cv2.cvtColor(med_bg, cv2.COLOR_BGR2HSV)
    b_m = med_bg[:, :, 0].astype(np.int16)
    r_m = med_bg[:, :, 2].astype(np.int16)
    med_orange = (hsv_m[:, :, 0] <= 22) & (hsv_m[:, :, 1] >= 90) & (hsv_m[:, :, 2] >= 70) & ((r_m - b_m) >= 40)
    return frames, med_bg, med_orange


def curate_dataset(include_recolor_in_val: bool = True) -> None:
    # Clean output dataset directory completely so no contaminated stale files survive
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    for split in ("train", "val", "test"):
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    claw_frames, claw_med, claw_med_orange = _extract_video_frames(VIDEO_DIR / "threeballcascadeandclawcatches.mp4")
    f441_frames, f441_med, f441_med_orange = _extract_video_frames(VIDEO_DIR / "threeballcascadeandfourfourone.mp4")

    stats = {"train_pos": 0, "train_recolor": 0, "train_neg": 0, "val_pos": 0, "val_neg": 0, "test_pos": 0, "test_neg": 0}
    audit_tiles: List[np.ndarray] = []

    # 1. Train positives from threeballcascadeandclawcatches.mp4 frames [0..249] (3-ball verified frames)
    train_pos_indices = []
    for idx in range(0, 250):
        boxes, bmask = _extract_orange_balls_with_bg(claw_frames[idx], claw_med, claw_med_orange)
        if len(boxes) != 3:
            continue
        train_pos_indices.append((idx, boxes, bmask))

    # Keep all verified 3-ball frames in [0..249] for strong training supervision
    for pos_i, (idx, boxes, bmask) in enumerate(train_pos_indices):
        _write_yolo_sample(
            DATASET_ROOT / "images" / "train",
            DATASET_ROOT / "labels" / "train",
            f"claw_train_{idx:04d}",
            claw_frames[idx],
            boxes,
        )
        stats["train_pos"] += 1
        if len(audit_tiles) < 4 and pos_i % max(1, len(train_pos_indices) // 4) == 0:
            vis = claw_frames[idx].copy()
            for x, y, w, h in boxes:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis, f"TRAIN claw #{idx}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            audit_tiles.append(cv2.resize(vis, (426, 240)))

        # Add color diversity on every 2nd verified train frame so model learns all colors equally
        if pos_i % 2 == 0:
            hue_name = list(RECOLOR_HUES.keys())[(pos_i // 2) % len(RECOLOR_HUES)]
            recolored = _recolor_balls_only(claw_frames[idx], bmask, RECOLOR_HUES[hue_name])
            _write_yolo_sample(
                DATASET_ROOT / "images" / "train",
                DATASET_ROOT / "labels" / "train",
                f"claw_train_{idx:04d}_{hue_name}",
                recolored,
                boxes,
            )
            stats["train_recolor"] += 1

        # Add fast-throw directional motion blur + indoor dim brightness copies (train only)
        if pos_i % 4 == 1:
            k = 19 if ((pos_i // 4) % 2 == 0) else 27
            ang = [75.0, 90.0, 108.0, 58.0][(pos_i // 4) % 4]
            bright = 0.78 if ((pos_i // 4) % 2 == 0) else 0.90
            blur_src = _recolor_balls_only(claw_frames[idx], bmask, RECOLOR_HUES[list(RECOLOR_HUES.keys())[pos_i % len(RECOLOR_HUES)]]) if (pos_i % 8 == 1) else claw_frames[idx]
            blurred, b_boxes = _apply_directional_motion_blur(blur_src, boxes, ksize=k, angle_deg=ang, brightness_scale=bright)
            _write_yolo_sample(
                DATASET_ROOT / "images" / "train",
                DATASET_ROOT / "labels" / "train",
                f"claw_train_{idx:04d}_blur{k}",
                blurred,
                b_boxes,
            )
            stats["train_recolor"] += 1

    # Add clean pure-background outdoor frame (median bg + shifts) as hard outdoor negative (foliage/bricks)
    _write_yolo_sample(DATASET_ROOT / "images" / "train", DATASET_ROOT / "labels" / "train", "claw_med_bg_neg", claw_med, [])
    _write_yolo_sample(
        DATASET_ROOT / "images" / "train",
        DATASET_ROOT / "labels" / "train",
        "claw_med_bg_flip_neg",
        cv2.flip(claw_med, 1),
        [],
    )
    stats["train_neg"] += 2

    # Also add clean top-half / foliage crops resized to 1280x720 from frames where all 3 balls are in lower half
    neg_crop_count = 0
    for idx in range(0, 250, 5):
        boxes, _ = _extract_orange_balls_with_bg(claw_frames[idx], claw_med, claw_med_orange)
        if boxes and all(y > 300 for (_, y, _, _) in boxes):
            crop = cv2.resize(claw_frames[idx][:280, :], (1280, 720))
            _write_yolo_sample(DATASET_ROOT / "images" / "train", DATASET_ROOT / "labels" / "train", f"claw_foliage_neg_{idx:04d}", crop, [])
            stats["train_neg"] += 1
            neg_crop_count += 1
            if neg_crop_count >= 12:
                break

    # 2. Val positives from threeballcascadeandclawcatches.mp4 frames [280..368] (30+ frame gap from train)
    for val_i, idx in enumerate(range(280, len(claw_frames))):
        boxes, bmask = _extract_orange_balls_with_bg(claw_frames[idx], claw_med, claw_med_orange)
        if len(boxes) != 3:
            continue
        _write_yolo_sample(
            DATASET_ROOT / "images" / "val",
            DATASET_ROOT / "labels" / "val",
            f"claw_val_{idx:04d}",
            claw_frames[idx],
            boxes,
        )
        stats["val_pos"] += 1
        if include_recolor_in_val and val_i % 3 == 0:
            hue_name = list(RECOLOR_HUES.keys())[(val_i // 3) % len(RECOLOR_HUES)]
            recolored = _recolor_balls_only(claw_frames[idx], bmask, RECOLOR_HUES[hue_name])
            _write_yolo_sample(
                DATASET_ROOT / "images" / "val",
                DATASET_ROOT / "labels" / "val",
                f"claw_val_{idx:04d}_{hue_name}",
                recolored,
                boxes,
            )
            stats["val_pos"] += 1

    # 3. Held-out Test positives EXCLUSIVELY from separate video threeballcascadeandfourfourone.mp4
    test_pos_list = []
    for idx in range(0, len(f441_frames)):
        boxes, _ = _extract_orange_balls_with_bg(f441_frames[idx], f441_med, f441_med_orange)
        if len(boxes) != 3:
            continue
        test_pos_list.append((idx, boxes))

    for t_i, (idx, boxes) in enumerate(test_pos_list):
        _write_yolo_sample(
            DATASET_ROOT / "images" / "test",
            DATASET_ROOT / "labels" / "test",
            f"outdoor441_test_{idx:04d}",
            f441_frames[idx],
            boxes,
        )
        stats["test_pos"] += 1
        if len(audit_tiles) < 8 and t_i % max(1, len(test_pos_list) // 4) == 0:
            vis = f441_frames[idx].copy()
            for x, y, w, h in boxes:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(vis, f"TEST 441 #{idx}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            audit_tiles.append(cv2.resize(vis, (426, 240)))

    # Add held-out outdoor background negative
    _write_yolo_sample(DATASET_ROOT / "images" / "test", DATASET_ROOT / "labels" / "test", "outdoor441_med_bg_neg", f441_med, [])
    stats["test_neg"] += 1

    # 4. Real webcam desk/shirt/lanyard hard negatives from clean frames indoor_juggle_01_[139..261]
    desk_dir = RAW_DIR / "indoor_juggle_01" / "images"
    for idx in range(139, 196, 2):
        p = desk_dir / f"indoor_juggle_01_{idx:05d}.jpg"
        if p.exists():
            im = cv2.imread(str(p))
            _write_yolo_sample(DATASET_ROOT / "images" / "train", DATASET_ROOT / "labels" / "train", f"indoor_desk_{idx:05d}", im, [])
            stats["train_neg"] += 1
    for idx in range(202, 229, 2):
        p = desk_dir / f"indoor_juggle_01_{idx:05d}.jpg"
        if p.exists():
            im = cv2.imread(str(p))
            _write_yolo_sample(DATASET_ROOT / "images" / "val", DATASET_ROOT / "labels" / "val", f"indoor_desk_{idx:05d}", im, [])
            stats["val_neg"] += 1
    for idx in range(235, 262, 2):
        p = desk_dir / f"indoor_juggle_01_{idx:05d}.jpg"
        if p.exists():
            im = cv2.imread(str(p))
            _write_yolo_sample(DATASET_ROOT / "images" / "test", DATASET_ROOT / "labels" / "test", f"indoor_desk_{idx:05d}", im, [])
            stats["test_neg"] += 1

    # Save visual audit grid
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    while len(audit_tiles) < 8:
        audit_tiles.append(np.zeros((240, 426, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(audit_tiles[0:4]), np.hstack(audit_tiles[4:8])])
    cv2.imwrite(str(EXPORTS_DIR / "gt_audit_verified.jpg"), grid)

    print("Curated dataset stats:", stats)
    print(
        "Split totals ->",
        {
            s: len(list((DATASET_ROOT / "images" / s).glob("*.jpg")))
            for s in ("train", "val", "test")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare curated leakage-free dataset from real videos & webcam sessions")
    parser.add_argument("--no-val-recolor", action="store_true")
    args = parser.parse_args()
    curate_dataset(include_recolor_in_val=not args.no_val_recolor)
