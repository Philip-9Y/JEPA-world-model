$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.36 recurrent BC autonomous skill policy (nine objects)'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\m2_36_training_live.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.36 AUTONOMOUS GRASP SKILL POLICY: GRU BC on nine-object trajectories'
Write-Host 'Input: current 23-D state only; GRU hidden memory tracks progress; outputs one of 4 skills; NO explicit time/phase.'
Write-Host 'Evaluates closed-loop MuJoCo on 9 objects x 4 targets (seen7 objects + 2 held-out mass/friction combos), 3 seeds x 60 epochs.'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_36_recurrent_policy --epochs 60 --seeds 0 1 2 --closed-loop --out reports\m2_36_recurrent_policy_rerun_results.json --ckpt-dir experiments\m2_sim\runs\m2_36_recurrent_policy_rerun'
Write-Host 'Starting in 10 seconds; maximize this window from taskbar.'
Start-Sleep -Seconds 10
& $py -u -m experiments.m2_sim.train_m2_36_recurrent_policy --epochs 60 --seeds 0 1 2 --closed-loop --out reports\m2_36_recurrent_policy_rerun_results.json --ckpt-dir experiments\m2_sim\runs\m2_36_recurrent_policy_rerun 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.36 policy training finished.'
Start-Sleep -Seconds 1800
