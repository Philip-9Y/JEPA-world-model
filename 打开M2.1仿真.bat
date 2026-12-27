@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment not found at .venv\Scripts\python.exe
  pause
  exit /b 1
)
echo Starting the real MuJoCo viewer: M2.1 scripted pick-and-lift, seed 0.
echo A MuJoCo window should appear. Close it or press Ctrl+Q to stop.
echo Keep this terminal open while watching.
".venv\Scripts\python.exe" -m experiments.m2_sim.watch_m2_1 --seed 0 --speed 0.75
if errorlevel 1 pause
