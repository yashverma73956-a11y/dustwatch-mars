$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "DUSTWATCH MARS — local application launch" -ForegroundColor Cyan
python -m pip install -r .\requirements-app.txt
python -m pip install -r .\requirements-research.txt
python .\scripts\export_validation_replay.py
Write-Host "Starting local dashboard at http://127.0.0.1:8000" -ForegroundColor Green
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
