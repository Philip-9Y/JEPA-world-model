$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.23 multi-object pixel JEPA PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.23 C1 MULTI-OBJECT PIXEL JEPA'
Write-Host 'From real MuJoCo RGB64: CNN encoder + EMA target + action-conditioned predictor + latent MSE'
Write-Host 'Train on 4 seen objects; test seen + 2 unseen object specs; NO object descriptor fed'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_23_pixel_jepa'
Write-Host 'Starting in 10 seconds; you can maximize this window from taskbar.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_23_pixel_jepa --reuse-data 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.23 training finished.'
Start-Sleep -Seconds 1800
