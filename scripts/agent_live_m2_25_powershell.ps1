$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.25b visual object ID object-centric PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.25b C PREREQUISITE: OBJECT-CENTRIC 128x128 VISUAL IDENTIFICATION OF SIX OBJECTS'
Write-Host 'Only perception: 6-way object classification + visible size/color readout. No dynamics, no mass/friction.'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_25_visual_object_id --data experiments\m2_sim\data\m2_25_objectcentric_rgb.npz --out reports\m2_25b_visual_object_id_results.json --tag m2_25b'
Write-Host 'Starting in 10 seconds; maximize from taskbar to watch.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_25_visual_object_id --data experiments\m2_sim\data\m2_25_objectcentric_rgb.npz --out reports\m2_25b_visual_object_id_results.json --tag m2_25b 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.25 training finished.'
Start-Sleep -Seconds 1800
