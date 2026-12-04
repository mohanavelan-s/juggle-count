"""Build script to produce standalone Windows EXE bundle and clean project source ZIP."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional
import zipfile


ROOT = Path(__file__).resolve().parent


def build_pyinstaller_exe() -> Path:
    """Build standalone --onedir executable at dist/JuggleCountAI/JuggleCountAI.exe."""
    pyinstaller_exe = ROOT / ".venv" / "Scripts" / "pyinstaller.exe"
    if not pyinstaller_exe.exists():
        raise FileNotFoundError(f"PyInstaller not found at {pyinstaller_exe}")

    add_data = [
        ("models/juggle_ball_rfdetr.pth", "models"),
        ("models/juggle_ball_best.pt", "models"),
        ("models/hand_landmarker.task", "models"),
        ("models/pose_landmarker_lite.task", "models"),
        ("models/juggle_balls.yaml", "models"),
        ("data/real_juggle_videos", "data/real_juggle_videos"),
    ]

    cmd = [
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "JuggleCountAI",
        "--paths",
        str(ROOT),
    ]

    for src_rel, dst_rel in add_data:
        src = ROOT / src_rel
        if src.exists():
            cmd.extend(["--add-data", f"{src};{dst_rel}"])

    import importlib.metadata
    import importlib.util

    # Include metadata and full package assets for installed ML/CV dependencies
    for pkg in (
        "rfdetr",
        "mediapipe",
        "ultralytics",
        "supervision",
        "timm",
        "kernels",
        "faster_coco_eval",
        "ultrafast_pycocotools",
        "roboflow",
    ):
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-all", pkg])
    for pkg in ("torch", "torchvision", "transformers", "scipy", "cv2", "onnxruntime", "safetensors", "huggingface_hub"):
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-data", pkg])

    skip_meta = {"pip", "pyinstaller", "pyinstaller-hooks-contrib", "pytest", "pluggy", "iniconfig", "tensorboard", "tensorboard-data-server"}
    for dist in importlib.metadata.distributions():
        dist_name = dist.metadata.get("Name")
        if dist_name and dist_name.lower() not in skip_meta:
            cmd.extend(["--copy-metadata", dist_name])

    # Internal project packages and hidden submodules imported dynamically at runtime
    for mod in (
        "config",
        "counting.round_detector",
        "counting.state_machine",
        "detection.ball_detector",
        "detection.hand_detector",
        "detection.rfdetr_detector",
        "detection.roi",
        "interface.dashboard",
        "interface.visualizer",
        "tracking.ball_tracker",
        "tracking.trajectory",
        "utils.camera",
        "utils.hardware",
        "utils.logging",
        "utils.metrics",
        "tests.synthetic",
        "cv2",
        "PIL",
        "PIL.Image",
    ):
        cmd.extend(["--hidden-import", mod])

    # Exclude unrelated IDE/test/webengine bloat
    for excl in (
        "pytest",
        "_pytest",
        "IPython",
        "jupyter",
        "notebook",
        "tkinter",
        "tensorboard",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
    ):
        cmd.extend(["--exclude-module", excl])

    cmd.append(str(ROOT / "app.py"))

    print("Running PyInstaller build...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    exe_path = ROOT / "dist" / "JuggleCountAI" / "JuggleCountAI.exe"
    if not exe_path.exists():
        raise RuntimeError(f"Expected EXE not found at {exe_path}")
    return exe_path


def build_root_launcher_exe() -> Optional[Path]:
    """Compile a tiny native Windows root launcher JuggleCountAI.exe delegating to dist/JuggleCountAI."""
    csc_candidates = [
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
    ]
    csc = next((p for p in csc_candidates if p.exists()), None)
    if csc is None:
        return None

    cs_src = ROOT / "build" / "_launcher.cs"
    cs_src.parent.mkdir(parents=True, exist_ok=True)
    cs_src.write_text(
        r'''
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Launcher {
    [STAThread]
    static int Main(string[] args) {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string distExe = Path.Combine(baseDir, "dist", "JuggleCountAI", "JuggleCountAI.exe");
        string venvPy = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
        string appPy = Path.Combine(baseDir, "app.py");

        string rawArgs = "";
        if (args != null && args.Length > 0) {
            for (int i = 0; i < args.Length; i++) {
                if (i > 0) rawArgs += " ";
                rawArgs += args[i].Contains(" ") ? ("\"" + args[i] + "\"") : args[i];
            }
        }

        ProcessStartInfo psi = null;
        if (File.Exists(distExe)) {
            psi = new ProcessStartInfo(distExe, rawArgs);
            psi.WorkingDirectory = Path.GetDirectoryName(distExe);
        } else if (File.Exists(venvPy) && File.Exists(appPy)) {
            psi = new ProcessStartInfo(venvPy, "\"" + appPy + "\" " + rawArgs);
            psi.WorkingDirectory = baseDir;
        } else {
            MessageBox.Show(
                "Could not locate dist\\JuggleCountAI\\JuggleCountAI.exe or .venv\\Scripts\\pythonw.exe.",
                "JuggleCount AI Launcher",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }
        psi.UseShellExecute = false;
        Process proc = Process.Start(psi);
        if (proc != null && rawArgs.Contains("--headless")) {
            proc.WaitForExit();
            return proc.ExitCode;
        }
        return 0;
    }
}
''',
        encoding="utf-8",
    )
    out_exe = ROOT / "JuggleCountAI.exe"
    subprocess.run(
        [
            str(csc),
            "/nologo",
            "/target:winexe",
            "/reference:System.Windows.Forms.dll",
            f"/out:{out_exe}",
            str(cs_src),
        ],
        check=True,
    )
    return out_exe


def build_project_zip() -> Path:
    """Package a clean runnable project source ZIP (excluding .venv, build artifacts, caches)."""
    zip_path = ROOT / "jugglecount-ai-project.zip"
    if zip_path.exists():
        zip_path.unlink()

    include_roots = [
        "app.py",
        "config.py",
        "build_release.py",
        "requirements.txt",
        "README.md",
        "run_jugglecount.bat",
        "run_jugglecount.ps1",
        "counting",
        "detection",
        "interface",
        "tracking",
        "utils",
        "tests",
        "models/juggle_ball_rfdetr.pth",
        "models/juggle_ball_best.pt",
        "models/hand_landmarker.task",
        "models/pose_landmarker_lite.task",
        "models/juggle_balls.yaml",
        "models/README.md",
        "models/train_rfdetr.py",
        "models/train_yolo.py",
        "data/dataset_tools.py",
        "data/prepare_curated_dataset.py",
        "data/README.md",
        "data/real_juggle_videos",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in include_roots:
            target = ROOT / rel
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=f"jugglecount-ai/{rel}")
                continue
            for p in target.rglob("*"):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                    continue
                rel_p = p.relative_to(ROOT).as_posix()
                zf.write(p, arcname=f"jugglecount-ai/{rel_p}")

    return zip_path


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "exe"):
        exe = build_pyinstaller_exe()
        print("Built standalone EXE:", exe)
        root_exe = build_root_launcher_exe()
        if root_exe is not None:
            print("Built root launcher EXE:", root_exe)
    if mode in ("all", "zip"):
        zp = build_project_zip()
        size_mb = zp.stat().st_size / (1024**2)
        print(f"Built project ZIP: {zp} ({size_mb:.1f} MB)")
