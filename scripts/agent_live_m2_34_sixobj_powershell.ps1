$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - SIX objects contrastive pixel JEPA (M2.27 rerun)'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\sixobj_training_live.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - SIX OBJECTS REAL TRAINING: action-contrastive pixel JEPA (M2.27 rerun)'
Write-Host 'Data: fixed RGB64, six objects (4 seen train / 2 unseen test), 4-action InfoNCE + EMA target + residual? direct predictor'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_27_contrastive_pixel_jepa --epochs 60 --out reports\m2_34_sixobj_rerun_results.json --ckpt-dir experiments\m2_sim\runs\m2_34_sixobj_rerun'
Write-Host 'Starting in 10 seconds; this window stays open in taskbar for you.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_27_contrastive_pixel_jepa --epochs 60 --out reports\m2_34_sixobj_rerun_results.json --ckpt-dir experiments\m2_sim\runs\m2_34_sixobj_rerun 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'SIX-OBJECT training finished.'
Start-Sleep -Seconds 1800
