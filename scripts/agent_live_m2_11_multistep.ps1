# M2.11 real project work in visible PowerShell: fine-tune only JEPA predictor
# on multi-step real trajectories, then run JEPA-assisted MuJoCo closed loop.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.11 multistep JEPA predictor training' } catch {}
try { $Host.UI.RawUI.BackgroundColor = 'Black'; $Host.UI.RawUI.ForegroundColor = 'Gray'; $Host.UI.RawUI.BufferSize = New-Object System.Management.Automation.Host.Size(150, 4000); $Host.UI.RawUI.WindowSize = New-Object System.Management.Automation.Host.Size(138, 44) } catch {}
$project = 'D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$python = Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH = $project; $utf8 = New-Object System.Text.UTF8Encoding($false)
function Run-Capture([string]$label, [string[]]$pyargs, [string]$logPath) {
    Write-Host ''; Write-Host ('=== ' + $label + ' ===') -ForegroundColor Cyan; Write-Host ('    > ' + $python + ' ' + ($pyargs -join ' ')) -ForegroundColor DarkGray
    $lines = New-Object System.Collections.Generic.List[string]
    & $python -u @pyargs 2>&1 | ForEach-Object { $s = "$_"; Write-Host $s; $lines.Add($s) }
    [IO.File]::WriteAllLines($logPath, $lines.ToArray(), $utf8)
}
function Show-Code([string]$path, [string]$label, [int]$maxLines = 140) {
    Write-Host ''; Write-Host ('=== ' + $label + ' ===') -ForegroundColor Yellow; $i = 0
    Get-Content -LiteralPath $path -Encoding UTF8 | Select-Object -First $maxLines | ForEach-Object { $i++; Write-Host ('{0,3}  {1}' -f $i, $_) -ForegroundColor Gray; Start-Sleep -Milliseconds 3 }
}
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  AGENT LIVE / M2.11 MULTI-STEP JEPA PREDICTOR FINE-TUNE / REAL MuJoCo CHECK' -ForegroundColor Cyan
Write-Host '  Freeze M2.5 online+target encoders. Fine-tune ONLY predictor.' -ForegroundColor Gray
Write-Host '  Loss = counterfactual one-step replay + 1.0 * open-loop multi-step rollout loss.' -ForegroundColor Gray
Write-Host '  Real M2.2 teacher trajectories: actual 5-d actions, train48/val16 episodes; horizon 2,3,5,8.' -ForegroundColor Gray
Write-Host '  New checkpoints separate: runs/m2_11_multistep_jepa; old M2.5 weights untouched.' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_11_多步JEPA预测器微调方案.md') 'NEW PLAN M2.11 (before execution)' 60
Show-Code (Join-Path $project 'experiments\m2_sim\train_m2_11_multistep_jepa.py') 'NEW CODE: fine-tune only predictor on real multi-step rollouts, encoders frozen' 150
Run-Capture 'STEP 1 REAL PyTorch: fine-tune 3 predictors (30 epochs, lr1e-4) on one-step counterfactual replay + multi-step real trajectory rollout loss' @('-m','experiments.m2_sim.train_m2_11_multistep_jepa') (Join-Path $project 'logs\m2_11_multistep_train.log')
Run-Capture 'STEP 2 REAL MuJoCo from-home HELD-OUT targets 8,9,10,11: M2.10 JEPA/value/SkillGate rule but with fine-tuned multi-step predictor checkpoints' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','8','9','10','11','--lam','1.0','--jepa-dir','experiments\m2_sim\runs\m2_11_multistep_jepa','--out','reports\m2_11_multistep_jepa_heldout_results.json') (Join-Path $project 'logs\m2_11_multistep_jepa_heldout.log')
Run-Capture 'STEP 3 REAL MuJoCo from-home SEEN regression targets 0,1,2 with fine-tuned multi-step predictor' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','0','1','2','--lam','1.0','--jepa-dir','experiments\m2_sim\runs\m2_11_multistep_jepa','--out','reports\m2_11_multistep_jepa_seen_results.json') (Join-Path $project 'logs\m2_11_multistep_jepa_seen.log')
Write-Host ''; Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  M2.11 real predictor fine-tune and JEPA-assisted checks finished. Check logs/JSON.' -ForegroundColor Green
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
