# Models Directory — JuggleCount AI

## Included Model Assets

- `hand_landmarker.task` — Official Google MediaPipe Tasks Hand Landmarker (`float16`), preserved strictly for independent left/right hand localization.

## Training Single-Class `ball` Detectors (Custom YOLO vs RF-DETR)

Because untrained COCO weights (`yolo11n.pt`, `rfdetr-nano.pth`) fail on small, fast-moving juggling balls (`R=0.017` and `R=0.000` on our fixed benchmark), fine-tune on real session-split webcam data:

### 1. Collect & Label Real Sessions (No Frame Leakage)

See [data/README.md](../data/README.md) for recording positive juggling clips (`indoor` / `outdoor`) and hard negatives (`shirt_logos`, `foliage`, `empty_hands`, `empty_background`), annotating only physical balls as class `0: ball`, and splitting by recording session:

```powershell
.\.venv\Scripts\python.exe data\dataset_tools.py split --val-ratio 0.15 --test-ratio 0.15
```

### 2. Train Custom YOLO (`imgsz=960` for small balls)

```powershell
.\.venv\Scripts\python.exe models\train_yolo.py --data models\juggle_balls.yaml --model yolo11n.pt --imgsz 960 --epochs 100
```

Produces `models/juggle_ball_best.pt` and `models/juggle_ball_best.onnx`.

### 3. Train Fine-Tuned RF-DETR

```powershell
.\.venv\Scripts\python.exe models\train_rfdetr.py --yolo-dir data\juggle_dataset --variant nano --epochs 50
```

Converts the session-split dataset into Roboflow COCO JSON (`data/juggle_dataset_coco/`) and saves `models/juggle_ball_rfdetr.pth`.

### 4. Benchmark & Tune Confidence Thresholds

```powershell
.\.venv\Scripts\python.exe -m detection.tune_thresholds
.\.venv\Scripts\python.exe -m detection.benchmark_models --yolo-model models\juggle_ball_best.pt --rfdetr-model models\juggle_ball_rfdetr.pth
```
