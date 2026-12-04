# Data Directory — JuggleCount AI

## Dataset Collection & Session-Split Workflow

To prevent data leakage, always organize and split data **by recording session** (never randomly splitting adjacent video frames).

### 1. Record Positive & Hard-Negative Sessions

```powershell
# Positive indoor juggling session
.\.venv\Scripts\python.exe data\dataset_tools.py record --session indoor_juggle_01 --env indoor --category positive_juggling --max-frames 300

# Hard-negative sessions (automatically generates empty .txt labels)
.\.venv\Scripts\python.exe data\dataset_tools.py record --session neg_shirt_logos_01 --env indoor --category negative_shirt_logos --max-frames 150
.\.venv\Scripts\python.exe data\dataset_tools.py record --session neg_foliage_01 --env outdoor --category negative_foliage --max-frames 150
.\.venv\Scripts\python.exe data\dataset_tools.py record --session neg_empty_hands_01 --env indoor --category negative_empty_hands --max-frames 150
```

Or extract frames from existing `.mp4` recordings:

```powershell
.\.venv\Scripts\python.exe data\dataset_tools.py extract --video my_outdoor_juggle.mp4 --session outdoor_juggle_01 --env outdoor --category positive_juggling --every 3
```

### 2. Annotate Positive Physical Juggling Balls (`0: ball`)

```powershell
.\.venv\Scripts\python.exe data\dataset_tools.py annotate --session indoor_juggle_01
```

Only draw tight boxes around actual physical juggling balls (including balls held in hands, motion-blurred, or partially occluded). Never label hands, shirt logos, printed symbols, or leaves as balls.

### 3. Build Leakage-Free Session Split (`train` / `val` / `test`)

```powershell
.\.venv\Scripts\python.exe data\dataset_tools.py split --val-ratio 0.15 --test-ratio 0.15
```
