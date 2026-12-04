@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    if not exist "models\juggle_ball_rfdetr.pth" (
        ".venv\Scripts\python.exe" download_models.py
    )
    ".venv\Scripts\python.exe" app.py %*
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_jugglecount.ps1"
)
