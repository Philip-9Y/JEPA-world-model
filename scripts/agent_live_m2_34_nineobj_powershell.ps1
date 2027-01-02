$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - NINE objects causal readout + world model (M2.34)'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\nineobj_training_live.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - NINE OBJECTS REAL TRAINING: causal mass/friction readout + conditional state world model'
Write-Host 'Data: 9 same-size same-color boxes, 3 mass x 3 friction, corrected low table/finger friction .05; 36 trajectories x 90 steps.'
Write-Host 'Causal features: state_t + state_0 only (NO future). Then world model: s_t,a_t -> s_{t+1}; compare base / oracle / causal-conditioned.'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_34_causal_world --epochs 30 --seeds 0 1 2'
Write-Host 'Starting in 10 seconds; this window stays open in taskbar for you.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_34_causal_world --epochs 30 --seeds 0 1 2 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'NINE-OBJECT training finished.'
Start-Sleep -Seconds 1800
