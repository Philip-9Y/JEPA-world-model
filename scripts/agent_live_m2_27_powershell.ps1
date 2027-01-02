$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.27 action-contrastive pixel JEPA PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.27 ACTION-CONTRASTIVE PIXEL JEPA'
Write-Host 'Same state + 4 actions; InfoNCE on 4 next-latents; slower EMA .996; 60 epochs x 3 seeds'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_27_contrastive_pixel_jepa --epochs 60'
Write-Host 'Starting in 10 seconds; maximize this PowerShell window from taskbar.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_27_contrastive_pixel_jepa --epochs 60 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.27 training finished.'
Start-Sleep -Seconds 1800
