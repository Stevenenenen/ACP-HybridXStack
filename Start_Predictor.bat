@echo off
setlocal
cd /d "%~dp0"
title ACP-HybridXStack - Local predictor
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
if not exist ".venv\Scripts\python.exe" (
  echo Missing Python environment. Run Install.bat first.
  pause
  exit /b 1
)
echo Starting the predictor window. Keep this console open while using it.
".venv\Scripts\python.exe" -B app.py
if errorlevel 1 pause
