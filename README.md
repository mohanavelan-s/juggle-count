# JuggleCount AI — Real-Time Juggling Round Detection & Counting

JuggleCount AI is a real-time computer vision desktop application that detects and tracks juggling balls and both hands via webcam, recorded video, or synthetic simulation, and counts **complete juggling rounds** using an explicit 7-state verification state machine.

---

## Key Features

- **Camera-First Live UI (`interface/dashboard.py`)**: Full-screen, aspect-ratio-preserving live feed (~93% viewport coverage) with a high-contrast completed-round counter whose font color automatically adapts between black (`#000000`) and white (`#FFFFFF`) based on the background brightness behind it, plus a live status badge, Pause/Resume (`Space`), Reset, Fullscreen (`F11` / `Esc`), and Debug Mode (`D`).
- **Exclusive Counting-Ball Highlight (`interface/visualizer.py`)**: Highlights only the active counting reference ball with a thick amber/gold outline, bright gold trajectory trail, and `COUNTING BALL` label (switching to `COUNTING BALL (UNCERTAIN)` during brief occlusions without transferring to other balls).
- **Startup Optimization & Safe Caching (`detection/rfdetr_detector.py`, `detection/ball_detector.py`)**:
  - Immediate window display with non-blocking camera discovery (`CameraScanWorker`) and background model warm-up (`PipelineWarmupWorker`) reporting real stage progress (`1/6 Initializing application` → `Ready`).
  - Session-level predictor caching and validated disk TorchScript caching (checked against weight SHA-256/size/mtime, PyTorch/CUDA versions, and GPU compute capability with automatic fallback if invalid).
- **Multi-GPU & Universal Fallback (`utils/hardware.py`, `utils/camera.py`)**:
  - Automatically selects the healthiest NVIDIA CUDA GPU (with kernel execution smoke check), Apple Silicon MPS, or multi-threaded CPU OpenCV execution.
  - Automatically falls back to CPU at runtime if GPU execution/OOM errors occur, and probes Windows DirectShow / Media Foundation / default camera backends cleanly.
- **Diagnostics & Exports**: Debug Mode exposes ROI bounds, tentative/predicted/rejected candidates, confidence scores (`det`/`trk`/`app`), live FPS/latency HUD, startup cache mode, round log, and CSV/JSON exports.

---

## Counting Definition

A round is counted **only** when the reference ball completes its full cycle and returns to the same hand from which its round began:

1. `IDLE` → waiting for a ball held in or launched from a detected hand.
2. `REFERENCE_BALL_IDENTIFIED` → reference ball anchored to its starting hand (`left` or `right`).
3. `FIRST_THROW_DETECTED` → reference ball leaves its starting hand.
4. `OPPOSITE_HAND_CATCH_CONFIRMED` → opposite hand catches the reference ball *(counter does not increment)*.
5. `RETURN_THROW_DETECTED` → reference ball leaves the opposite hand toward the original hand.
6. `ORIGINAL_HAND_CATCH_CONFIRMED` → reference ball returns to its starting hand.
7. `ROUND_COMPLETED` → temporal & anti-duplicate checks pass → counter increments by **+1** cleanly.

---

## Quick Start (Source Checkout — Windows / macOS / Linux)

### Option A: One-Step Windows Launcher

```powershell
git clone https://github.com/mohanavelan-s/juggle-count.git
cd juggle-count
.\run_jugglecount.ps1
```

On first run, `run_jugglecount.ps1` creates `.venv`, installs `requirements.txt`, downloads the optional fine-tuned RF-DETR weights (`juggle_ball_rfdetr.pth`) from GitHub Releases (falling back to the bundled custom YOLO weights if offline), and starts the desktop app. *(Command Prompt users can also double-click or run `run_jugglecount.bat`.)*

### Option B: Manual Virtual Environment Setup

```bash
git clone https://github.com/mohanavelan-s/juggle-count.git
cd juggle-count
python -m venv .venv
```

Activate `.venv`:
- **Windows PowerShell**: `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux**: `source .venv/bin/activate`

Install dependencies and fetch the fine-tuned RF-DETR weights:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_models.py
```

*(Optional NVIDIA GPU CUDA 12.8 PyTorch acceleration on Windows/Linux:)*
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Launch the desktop application:

```bash
python app.py
```

> **Note:** Even without running `download_models.py`, the repository includes custom-trained YOLO ball weights (`models/juggle_ball_best.pt`) and MediaPipe hand/pose models (`models/hand_landmarker.task`, `models/pose_landmarker_lite.task`), so `python app.py` runs out of the box in hybrid fallback mode.

---

## Standalone Windows EXE (No Python Required)

Pre-built Windows executables are published under **[GitHub Releases](https://github.com/mohanavelan-s/juggle-count/releases)**:

1. Download the Windows bundle archive parts from the latest Release (`v2.0.0`) and extract them into the **same folder** (`JuggleCountAI\`).
2. Double-click **`JuggleCountAI.exe`** to launch the desktop monitor directly.
3. Click **`▶ Start`** (or choose **Demo: Synthetic 3-Ball Cascade** / **Video File...** from the source selector at the bottom-left).

To rebuild the EXE locally from source:

```powershell
pip install pyinstaller
python build_release.py all
```

---

## CLI & Headless Modes

- **Desktop GUI (Normal View by default):** `python app.py`
- **Desktop GUI with Debug Overlays:** `python app.py --debug`
- **Synthetic 3-Ball Cascade Demo (no webcam required):**
  ```bash
  python app.py --headless --source synthetic --show-cv-window
  ```
- **Recorded Video File:**
  ```bash
  python app.py --headless --source video --video data/real_juggle_videos/unseen_cascade3.mp4
  ```
- **Force Specific Hardware (`auto` / `cuda` / `mps` / `cpu`):**
  ```bash
  python app.py --device cpu
  ```

---

## Keyboard Shortcuts & Controls

| Key / Control | Action |
| --- | --- |
| `▶ Start` / `■ Stop` | Start or stop the live camera / video / synthetic session |
| `Space` | Pause / Resume detection |
| `↺ Reset` | Reset completed-round counter and state machine |
| `Trails` / `Hands` | Toggle trajectory trails and hand landmark skeleton |
| `D` / `Debug` | Toggle Debug Mode (ROI, tentative/rejected detections, confidences, telemetry drawer, round log) |
| `F11` / `Esc` | Toggle or exit Fullscreen mode |
| `⚙ Settings` | Resolution, target FPS, detector strategy, device, mirror mode, color calibration, CSV/JSON export |

---

## Project Structure

```text
juggle-count/
  app.py                     # CLI & Desktop GUI entry point
  config.py                  # Config, hardware/frozen paths, thresholds
  download_models.py         # Fetches large RF-DETR weights from GitHub Releases
  build_release.py           # Reproducible PyInstaller EXE + ZIP packager
  requirements.txt           # Python dependencies
  run_jugglecount.ps1 / .bat # Windows one-step launchers

  detection/
    ball_detector.py         # Hybrid, YOLO/ONNX, Motion-HSV, HSV + runtime fallback
    rfdetr_detector.py       # RF-DETR wrapper + validated TorchScript & session cache
    hand_detector.py         # MediaPipe HandLandmarker + Pose wrist fallback + coasting
    roi.py                   # Adaptive juggling ROI & stationary clutter suppression

  tracking/
    ball_tracker.py          # 5-state ByteTrack + parabolic Kalman + Hungarian matching
    trajectory.py            # Trajectory kinetics, arc height & throw/catch cues

  counting/
    state_machine.py         # 7-state round detection state machine
    round_detector.py        # Concurrent multi-cue CV pipeline coordinator

  interface/
    visualizer.py            # Reference-ball highlight & debug overlays
    dashboard.py             # PySide6 camera-first GUI, async startup, adaptive counter

  utils/
    camera.py                # Threaded video/webcam capture & cross-backend fallback
    hardware.py              # Verified multi-GPU CUDA / MPS / CPU detection
    metrics.py               # FPS, latency, session summary & CSV/JSON export
    logging.py               # Rotating console & file logger

  models/                    # Custom YOLO (.pt), MediaPipe (.task), YAML & training scripts
  data/real_juggle_videos/   # Sample juggling test clips
  tests/                     # Pytest regression suite & 11-scenario validation harness
```

---

## Testing & Validation

```bash
python -m pytest -v
python -m tests.run_validation
```

Measured validation results across all 11 scenarios (`tests.run_validation`) and unit/regression tests (`pytest -v`):
- **Pytest suite**: 31 passed
- **Validation scenarios**: 11/11 passed (`precision: 1.0`, `recall: 1.0`, `false_positive_rate: 0.0`, `missed_event_rate: 0.0`, `overall_avg_frame_latency_ms: 9.38`)
