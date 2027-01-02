@echo off
cd /d "%~dp0.."
start "" "%~dp0..\.venv\Scripts\python.exe" -u "%~dp0..\scripts\watch_m2_53_policy.py" --layout E
