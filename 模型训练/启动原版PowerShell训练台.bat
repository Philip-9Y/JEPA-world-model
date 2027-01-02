@echo off
cd /d "%~dp0.."
start "" powershell.exe -NoLogo -NoExit -ExecutionPolicy Bypass -File "%~dp0..\scripts\studio_training_console.ps1" -Task visual
