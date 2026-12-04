<#
.SYNOPSIS
    Launches JuggleCount AI on Windows PowerShell.
.DESCRIPTION
    Creates/uses the local .venv virtual environment, installs dependencies,
    fetches optional RF-DETR weights from GitHub Releases when missing, and launches JuggleCount AI.
#>
param(
    [switch]$Headless,
    [ValidateSet("webcam", "video", "synthetic")]
    [string]$Source = "webcam",
    [int]$Camera = 0,
    [string]$Video = "",
    [ValidateSet("auto", "cuda", "mps", "cpu")]
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r requirements.txt
}

$RfdetrWeights = Join-Path $ProjectDir "models\juggle_ball_rfdetr.pth"
if (-not (Test-Path $RfdetrWeights)) {
    Write-Host "Fetching fine-tuned RF-DETR weights from GitHub Release (falls back to YOLO if offline)..." -ForegroundColor Cyan
    & $VenvPython download_models.py | Out-Host
}

$ArgsList = @("app.py", "--source", $Source, "--camera", $Camera, "--device", $Device)
if ($Headless) {
    $ArgsList += "--headless"
}
if ($Video -ne "") {
    $ArgsList += @("--video", $Video)
}

Write-Host "Launching JuggleCount AI ($Source mode, device=$Device)..." -ForegroundColor Green
& $VenvPython @ArgsList
