@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment not found at .venv\Scripts\python.exe
  pause
  exit /b 1
)
echo Starting local live preview at http://127.0.0.1:8765/ ...
echo Keep this window open. Press Ctrl+C in this window to stop the preview server.
".venv\Scripts\python.exe" scripts\serve_preview.py --open
if errorlevel 1 pause
