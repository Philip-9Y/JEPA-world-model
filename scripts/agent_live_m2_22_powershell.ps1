$Host.UI.RawUI.WindowTitle='AGENT_LIVE_TRAIN - M2.22 size-randomized world model PowerShell'
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
$log=Join-Path $project 'logs\live_demo_gentle_train.log'; Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
Clear-Host
Write-Host 'REAL POWERSHELL - M2.22 SIZE+MASS+FRICTION+COLOR OBJECT WORLD MODEL'
Write-Host 'Multi-stage: data random objects -> warm-start M2.21 adapter -> train -> unseen eval'
Write-Host 'COMMAND: .\.venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_22_size_world'
Write-Host 'SOURCE: experiments\m2_sim\train_m2_22_size_world.py'
Get-Content -LiteralPath (Join-Path $project 'experiments\m2_sim\train_m2_22_size_world.py') -Encoding UTF8 | Select-Object -First 16 | ForEach-Object { Write-Host $_ -ForegroundColor Gray }
Write-Host 'Starting in 15 seconds. User can maximize from taskbar.'
Start-Sleep -Seconds 15
& $py -u -m experiments.m2_sim.train_m2_22_size_world 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath $log -Value $s -Encoding UTF8 }
Write-Host 'M2.22 training finished.'
Start-Sleep -Seconds 1800
