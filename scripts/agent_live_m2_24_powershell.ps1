$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.24 residual visual JEPA PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.24 RESIDUAL VISUAL JEPA (C1b small step)'
Write-Host 'Predict delta on top of current latent; starts at persistence; longer training; anti-collapse'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_24_residual_visual_jepa --epochs 120'
Write-Host 'Starting in 10 seconds; you can maximize this window from taskbar.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_24_residual_visual_jepa --epochs 120 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.24 training finished.'
Start-Sleep -Seconds 1800
