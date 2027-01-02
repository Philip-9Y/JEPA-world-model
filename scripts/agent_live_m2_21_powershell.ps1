# REAL classic PowerShell console: M2.21 randomized-object world model training.
$ErrorActionPreference='Continue'
try {
  $Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.21 object randomized world model PowerShell'
  $Host.UI.RawUI.BackgroundColor='Black'; $Host.UI.RawUI.ForegroundColor='Gray'
  $Host.UI.RawUI.BufferSize=New-Object System.Management.Automation.Host.Size(100,3000)
  $Host.UI.RawUI.WindowSize=New-Object System.Management.Automation.Host.Size(88,44)
  Add-Type @'
using System;
using System.Runtime.InteropServices;
public class Win32Move {
  [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr hWnd,int X,int Y,int W,int H,bool repaint);
}
'@
  $h=[Win32Move]::GetConsoleWindow(); [void][Win32Move]::MoveWindow($h,0,0,800,980,$true)
} catch {}
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor Cyan
Write-Host '  AGENT LIVE / REAL classic PowerShell / M2.21 random object world model' -ForegroundColor Cyan
Write-Host '  Objects: standard, light/smooth, heavy/rough (seen); unseen slippery, unseen grippy/light.' -ForegroundColor Gray
Write-Host '  Real MuJoCo counterfactual data with randomized mass/friction/color; train object-adapter.' -ForegroundColor Gray
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host ''
Write-Host '>>> COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_21_object_world' -ForegroundColor Green
Write-Host '>>> SOURCE: experiments\m2_sim\train_m2_21_object_world.py' -ForegroundColor Green
Get-Content -LiteralPath (Join-Path $project 'experiments\m2_sim\train_m2_21_object_world.py') -Encoding UTF8 | Select-Object -First 20 | ForEach-Object { Write-Host $_ -ForegroundColor Gray }
Write-Host ''
Write-Host 'Starting real data collection + training in 20 seconds. Live capture: http://127.0.0.1:8766/' -ForegroundColor Yellow
Start-Sleep -Seconds 20
& $py -u -m experiments.m2_sim.train_m2_21_object_world 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.21 training finished; console stays open.' -ForegroundColor Green
Start-Sleep -Seconds 1800
