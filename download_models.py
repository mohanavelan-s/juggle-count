"""Download the optional large RF-DETR checkpoint (>100 MB) from GitHub Releases."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request


DEFAULT_RFDETR_URL = (
    "https://github.com/mohanavelan-s/juggle-count/releases/download/v2.0.0/juggle_ball_rfdetr.pth"
)
TARGET_PATH = Path(__file__).resolve().parent / "models" / "juggle_ball_rfdetr.pth"
MIN_VALID_BYTES = 50 * 1024 * 1024


def download_rfdetr_weights(url: str = DEFAULT_RFDETR_URL, force: bool = False) -> bool:
    """Fetch fine-tuned RF-DETR weights into models/juggle_ball_rfdetr.pth if not present."""
    if not force and TARGET_PATH.exists() and TARGET_PATH.stat().st_size >= MIN_VALID_BYTES:
        print(f"[OK] RF-DETR weights already present: {TARGET_PATH} ({TARGET_PATH.stat().st_size / (1024**2):.1f} MB)")
        return True

    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = TARGET_PATH.with_suffix(".pth.part")
    print(f"Downloading RF-DETR weights from:\n  {url}\nto:\n  {TARGET_PATH}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "JuggleCountAI-Downloader"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -1
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        print(f"  Progress: {pct}% ({downloaded / (1024**2):.1f}/{total / (1024**2):.1f} MB)")
        if tmp_path.stat().st_size < MIN_VALID_BYTES:
            raise RuntimeError("Downloaded file is unexpectedly small.")
        tmp_path.replace(TARGET_PATH)
        print("[OK] Download complete.")
        return True
    except Exception as exc:
        print(f"[WARN] Could not download RF-DETR weights ({exc}).")
        print("       JuggleCount AI will continue using the bundled custom YOLO model (models/juggle_ball_best.pt).")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download large RF-DETR ball detector weights.")
    parser.add_argument("--url", default=DEFAULT_RFDETR_URL, help="Release asset URL")
    parser.add_argument("--force", action="store_true", help="Re-download even if weights already exist")
    args = parser.parse_args()
    ok = download_rfdetr_weights(url=args.url, force=args.force)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
