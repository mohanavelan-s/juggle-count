"""Session-based dataset collection, interactive annotation, and leakage-free splitting tools."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


DATASET_ROOT = Path(__file__).resolve().parent / "juggle_dataset"
RAW_SESSIONS_DIR = Path(__file__).resolve().parent / "raw_sessions"


@dataclass
class SessionMetadata:
    """Metadata describing a recorded positive or negative collection session."""

    session_id: str
    environment: str  # "indoor" | "outdoor"
    category: str     # "positive_juggling" | "negative_shirt_logos" | "negative_foliage" | "negative_empty_hands" | "negative_mixed"
    split_hint: str   # "auto" | "train" | "val" | "test"
    frame_count: int
    fps: float


def capture_session_from_webcam(
    session_id: str,
    environment: str = "indoor",
    category: str = "positive_juggling",
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    sample_every_n: int = 3,
    max_frames: int = 300,
) -> Path:
    """Record a webcam session into data/raw_sessions/<session_id>/ without mixing splits."""
    out_dir = RAW_SESSIONS_DIR / session_id
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

    saved = 0
    raw_idx = 0
    is_negative = category.startswith("negative")
    print(f"Recording session '{session_id}' ({environment}, {category}). Press 'q' to stop.")

    try:
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            raw_idx += 1
            if raw_idx % max(1, sample_every_n) != 0:
                continue

            fname = f"{session_id}_{saved:05d}.jpg"
            cv2.imwrite(str(images_dir / fname), frame)
            if is_negative:
                # Hard negative frames get an explicit empty YOLO label file
                (labels_dir / f"{session_id}_{saved:05d}.txt").write_text("", encoding="utf-8")
            saved += 1

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Session: {session_id} | Saved: {saved}/{max_frames} | {category} (q=quit)",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 160),
                2,
            )
            cv2.imshow("JuggleCount Dataset Collector", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    meta = SessionMetadata(
        session_id=session_id,
        environment=environment,
        category=category,
        split_hint="auto",
        frame_count=saved,
        fps=30.0,
    )
    (out_dir / "session_meta.json").write_text(json.dumps(meta.__dict__, indent=2), encoding="utf-8")
    return out_dir


def extract_session_from_video(
    video_path: str,
    session_id: str,
    environment: str = "indoor",
    category: str = "positive_juggling",
    sample_every_n: int = 3,
    split_hint: str = "auto",
) -> Path:
    """Extract frames from a real video clip into a session directory."""
    out_dir = RAW_SESSIONS_DIR / session_id
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    saved = 0
    idx = 0
    is_negative = category.startswith("negative")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % max(1, sample_every_n) == 0:
                stem = f"{session_id}_{saved:05d}"
                cv2.imwrite(str(images_dir / f"{stem}.jpg"), frame)
                if is_negative:
                    (labels_dir / f"{stem}.txt").write_text("", encoding="utf-8")
                saved += 1
            idx += 1
    finally:
        cap.release()

    meta = SessionMetadata(
        session_id=session_id,
        environment=environment,
        category=category,
        split_hint=split_hint,
        frame_count=saved,
        fps=fps,
    )
    (out_dir / "session_meta.json").write_text(json.dumps(meta.__dict__, indent=2), encoding="utf-8")
    return out_dir


def annotate_session_interactive(session_dir: Path) -> None:
    """Interactive OpenCV bounding-box annotator for class 0 ('ball').

    Controls:
      - Drag left mouse button to draw a tight box around each physical juggling ball.
      - Press 's' or Space: save boxes (or empty label for negative frame) and move to next frame.
      - Press 'u': undo last box on current frame.
      - Press 'c': clear all boxes on current frame.
      - Press 'q': save and quit.
    """
    images_dir = session_dir / "images"
    labels_dir = session_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))

    for img_path in image_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        boxes: List[Tuple[int, int, int, int]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = [float(v) for v in parts]
                    x1 = int((cx - 0.5 * bw) * w)
                    y1 = int((cy - 0.5 * bh) * h)
                    x2 = int((cx + 0.5 * bw) * w)
                    y2 = int((cy + 0.5 * bh) * h)
                    boxes.append((x1, y1, x2, y2))

        drawing = False
        start_pt = (0, 0)
        curr_pt = (0, 0)

        def _mouse_cb(event, mx, my, _flags, _param) -> None:
            nonlocal drawing, start_pt, curr_pt
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                start_pt = (mx, my)
                curr_pt = (mx, my)
            elif event == cv2.EVENT_MOUSEMOVE and drawing:
                curr_pt = (mx, my)
            elif event == cv2.EVENT_LBUTTONUP and drawing:
                drawing = False
                x1, y1 = min(start_pt[0], mx), min(start_pt[1], my)
                x2, y2 = max(start_pt[0], mx), max(start_pt[1], my)
                if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                    boxes.append((x1, y1, x2, y2))

        win_name = "JuggleCount Annotator (0: ball)"
        cv2.namedWindow(win_name)
        cv2.setMouseCallback(win_name, _mouse_cb)

        quit_now = False
        while True:
            vis = frame.copy()
            for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                cv2.rectangle(vis, (x1, y1), (x2, y2), (16, 185, 129), 2)
                cv2.putText(vis, f"ball #{idx}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 185, 129), 1)
            if drawing:
                cv2.rectangle(vis, start_pt, curr_pt, (59, 130, 246), 1)
            cv2.putText(
                vis,
                f"{img_path.name} | Boxes={len(boxes)} | Space/s=Next u=Undo c=Clear q=Quit",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("s"), ord(" ")):
                break
            if key == ord("u") and boxes:
                boxes.pop()
            if key == ord("c"):
                boxes.clear()
            if key == ord("q"):
                quit_now = True
                break

        lines = []
        for x1, y1, x2, y2 in boxes:
            cx = ((x1 + x2) * 0.5) / w
            cy = ((y1 + y2) * 0.5) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if quit_now:
            break

    cv2.destroyAllWindows()


def build_session_split_dataset(
    raw_dir: Path = RAW_SESSIONS_DIR,
    out_dir: Path = DATASET_ROOT,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, List[str]]:
    """Split raw sessions into train/val/test strictly by recording session (prevents frame leakage)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"No raw sessions found at {raw_dir}")

    sessions = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    if not sessions:
        raise RuntimeError(f"No session directories found inside {raw_dir}")

    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    assignment: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    auto_sessions: List[Path] = []

    for sess in sessions:
        meta_path = sess / "session_meta.json"
        hint = "auto"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            hint = str(meta.get("split_hint", "auto")).lower()
        if hint in ("train", "val", "test"):
            assignment[hint].append(sess.name)
            _copy_session_to_split(sess, out_dir, hint)
        else:
            auto_sessions.append(sess)

    # Deterministic session-level assignment (no adjacent frame leakage across splits)
    n_auto = len(auto_sessions)
    n_test = max(1, int(round(n_auto * test_ratio))) if n_auto >= 3 else 0
    n_val = max(1, int(round(n_auto * val_ratio))) if n_auto >= 2 else 0
    n_train = max(0, n_auto - n_test - n_val)

    for idx, sess in enumerate(auto_sessions):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"
        assignment[split].append(sess.name)
        _copy_session_to_split(sess, out_dir, split)

    (out_dir / "split_manifest.json").write_text(json.dumps(assignment, indent=2), encoding="utf-8")
    return assignment


def _copy_session_to_split(session_dir: Path, out_dir: Path, split: str) -> None:
    images_src = session_dir / "images"
    labels_src = session_dir / "labels"
    for img_path in sorted(images_src.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_path = labels_src / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue  # Skip unannotated frames
        shutil.copy2(img_path, out_dir / "images" / split / img_path.name)
        shutil.copy2(lbl_path, out_dir / "labels" / split / lbl_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JuggleCount AI Dataset Collection & Session-Split Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Record webcam frames into a raw session")
    rec.add_argument("--session", required=True)
    rec.add_argument("--env", choices=["indoor", "outdoor"], default="indoor")
    rec.add_argument(
        "--category",
        choices=[
            "positive_juggling",
            "negative_shirt_logos",
            "negative_foliage",
            "negative_empty_hands",
            "negative_mixed",
        ],
        default="positive_juggling",
    )
    rec.add_argument("--camera", type=int, default=0)
    rec.add_argument("--every", type=int, default=3)
    rec.add_argument("--max-frames", type=int, default=300)

    ext = sub.add_parser("extract", help="Extract frames from an existing video file into a session")
    ext.add_argument("--video", required=True)
    ext.add_argument("--session", required=True)
    ext.add_argument("--env", choices=["indoor", "outdoor"], default="indoor")
    ext.add_argument("--category", default="positive_juggling")
    ext.add_argument("--every", type=int, default=3)
    ext.add_argument("--split-hint", choices=["auto", "train", "val", "test"], default="auto")

    ann = sub.add_parser("annotate", help="Annotate ball boxes in a raw session")
    ann.add_argument("--session", required=True)

    spl = sub.add_parser("split", help="Build train/val/test dataset split strictly by session")
    spl.add_argument("--val-ratio", type=float, default=0.15)
    spl.add_argument("--test-ratio", type=float, default=0.15)

    args = parser.parse_args()
    if args.cmd == "record":
        out = capture_session_from_webcam(
            args.session, args.env, args.category, args.camera, sample_every_n=args.every, max_frames=args.max_frames
        )
        print(f"Recorded session to {out}")
    elif args.cmd == "extract":
        out = extract_session_from_video(
            args.video, args.session, args.env, args.category, args.every, args.split_hint
        )
        print(f"Extracted session to {out}")
    elif args.cmd == "annotate":
        annotate_session_interactive(RAW_SESSIONS_DIR / args.session)
    elif args.cmd == "split":
        manifest = build_session_split_dataset(val_ratio=args.val_ratio, test_ratio=args.test_ratio)
        print("Session split manifest:", json.dumps(manifest, indent=2))
