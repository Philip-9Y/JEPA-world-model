# REAL visible PowerShell training console for M2.20 routed adapter.
$ErrorActionPreference='Continue'
try { $Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.20 routed adapter PowerShell'; $Host.UI.RawUI.BackgroundColor='Black'; $Host.UI.RawUI.ForegroundColor='Gray'; $Host.UI.RawUI.BufferSize=New-Object System.Management.Automation.Host.Size(150,4000); $Host.UI.RawUI.WindowSize=New-Object System.Management.Automation.Host.Size(138,44) } catch {}
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor Cyan
Write-Host '  AGENT LIVE / REAL POWERSHELL TRAINING CONSOLE / M2.20 routed adapter' -ForegroundColor Cyan
Write-Host '  This is a real Windows PowerShell window, not a webpage text reconstruction.' -ForegroundColor Yellow
Write-Host '  Task: first step M2.11 teacher; later steps M2.5 base + residual adapter; train adapter only.' -ForegroundColor Gray
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host ''
Write-Host '>>> ACTUAL COMMAND: ' -NoNewline -ForegroundColor Green
Write-Host ('.\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_20_routed_adapter') -ForegroundColor White
Write-Host '>>> SOURCE FILE: experiments\m2_sim\train_m2_20_routed_adapter.py' -ForegroundColor Green
Write-Host '>>> VISIBLE CODE (first 28 lines of actual training script):' -ForegroundColor Green
Get-Content -LiteralPath (Join-Path $project 'experiments\m2_sim\train_m2_20_routed_adapter.py') -Encoding UTF8 | Select-Object -First 28 | ForEach-Object { Write-Host $_ -ForegroundColor Gray }
Write-Host ''
Write-Host 'Starting real training in 14 seconds. Live stream page: http://127.0.0.1:8766/' -ForegroundColor Yellow
Start-Sleep -Seconds 14
Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '================ REAL TRAINING OUTPUT START ================' -ForegroundColor Cyan
& $py -u -m experiments.m2_sim.train_m2_20_routed_adapter 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host '================ REAL TRAINING OUTPUT END ================' -ForegroundColor Cyan
Write-Host 'M2.20 PowerShell training finished. Console stays open for inspection.' -ForegroundColor Green
Start-Sleep -Seconds 1800
