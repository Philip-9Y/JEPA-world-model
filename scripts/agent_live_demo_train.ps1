# Real visible training console for live-viewer demonstration. This reruns a
# known M2.14 config into separate demo paths; it does NOT modify official results.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_TRAIN - real JEPA predictor training'; $Host.UI.RawUI.BackgroundColor='Black'; $Host.UI.RawUI.ForegroundColor='Gray'; $Host.UI.RawUI.BufferSize=New-Object System.Management.Automation.Host.Size(130,4000); $Host.UI.RawUI.WindowSize=New-Object System.Management.Automation.Host.Size(102,44) } catch {}
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$py=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $env:PYTHONUTF8='1'
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor Cyan
Write-Host '  LIVE TRAINING (REAL, visible) / JEPA predictor multi-step fine-tune demo' -ForegroundColor Cyan
Write-Host '  This runs the M2.14 gentle config into DEMO-only paths; official results unchanged.' -ForegroundColor Yellow
Write-Host '  Watch real epoch losses on this console. Left = training, right = real MuJoCo replay.' -ForegroundColor Gray
Write-Host '==========================================================================================' -ForegroundColor Cyan
Start-Sleep -Seconds 1
& $py -u -m experiments.m2_sim.train_m2_11_multistep_jepa --epochs 10 --lr 0.00001 --traj-weight 0.15 --anchor-weight 5.0 --ckpt-dir experiments\m2_sim\runs\live_demo_gentle_jepa --out reports\_live_demo_gentle_results.json 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; Add-Content -LiteralPath (Join-Path $project 'logs\live_demo_gentle_train.log') -Value $s -Encoding UTF8 }
Write-Host ''
Write-Host 'LIVE TRAINING DEMO DONE. Official M2.14/M2.12 results untouched. Console stays open for viewing.' -ForegroundColor Green
Start-Sleep -Seconds 1800
