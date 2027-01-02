$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.26 fixed-data action-consequence JEPA PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.26 ACTION-CONSEQUENCE JEPA ON FIXED RGB DATA'
Write-Host 'Only next small step after visual object ID: current latent + action -> next latent; residual, EMA target'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_24_residual_visual_jepa --epochs 120 --out reports\m2_26_residual_visual_jepa_results.json --ckpt-dir experiments\m2_sim\runs\m2_26_residual_visual_jepa'
Write-Host 'Starting in 10 seconds; maximize this PowerShell window from taskbar.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_24_residual_visual_jepa --epochs 120 --out reports\m2_26_residual_visual_jepa_results.json --ckpt-dir experiments\m2_sim\runs\m2_26_residual_visual_jepa 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.26 training finished.'
Start-Sleep -Seconds 1800
