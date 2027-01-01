# M2.9 real project work in a visible Windows PowerShell console: new code
# displayed, teacher-data collection, SkillGateNet training, held-out/seen loops.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.9 learn 4-action skill policy' } catch {}
try {
    $Host.UI.RawUI.BackgroundColor = 'Black'; $Host.UI.RawUI.ForegroundColor = 'Gray'
    $Host.UI.RawUI.BufferSize = New-Object System.Management.Automation.Host.Size(150, 4000)
    $Host.UI.RawUI.WindowSize = New-Object System.Management.Automation.Host.Size(138, 44)
} catch {}
$project = 'D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'
Set-Location $project
$python = Join-Path $project '.venv\Scripts\python.exe'
$env:PYTHONPATH = $project
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Run-Capture([string]$label, [string[]]$pyargs, [string]$logPath) {
    Write-Host ''
    Write-Host ('=== ' + $label + ' ===') -ForegroundColor Cyan
    Write-Host ('    > ' + $python + ' ' + ($pyargs -join ' ')) -ForegroundColor DarkGray
    $lines = New-Object System.Collections.Generic.List[string]
    & $python -u @pyargs 2>&1 | ForEach-Object { $s = "$_"; Write-Host $s; $lines.Add($s) }
    [IO.File]::WriteAllLines($logPath, $lines.ToArray(), $utf8)
}
function Show-Code([string]$path, [string]$label, [int]$maxLines = 130) {
    Write-Host ''
    Write-Host ('=== ' + $label + ' ===') -ForegroundColor Yellow
    $i = 0
    Get-Content -LiteralPath $path -Encoding UTF8 | Select-Object -First $maxLines | ForEach-Object { $i++; Write-Host ('{0,3}  {1}' -f $i, $_) -ForegroundColor Gray; Start-Sleep -Milliseconds 4 }
}
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  AGENT LIVE / M2.9 REAL TRAINING / LEARNED 4-ACTION SKILLGATE MLP' -ForegroundColor Cyan
Write-Host '  Goal: replace hand-written motion phases with a state23 -> hover/descend/close/lift net.' -ForegroundColor Gray
Write-Host '  Source of teaching actions: M2.8 successful teacher. Held-out target positions 8-11.' -ForegroundColor Gray
Write-Host '  This is behavior cloning (not JEPA planning/RL). Real console: http://127.0.0.1:8765/' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_9_学习四动作技能策略方案.md') 'NEW PLAN M2.9 (before execution)' 80
Show-Code (Join-Path $project 'experiments\m2_sim\train_m2_9_skill_policy.py') 'NEW CODE: SkillGateNet 23->64->64->4, CrossEntropyLoss, 5956 params' 130
Run-Capture 'STEP 1 REAL MuJoCo: collect real state23 -> teacher action labels (train targets 0..7 / held-out val targets 8..11)' @('-m','experiments.m2_sim.collect_m2_9_policy_data') (Join-Path $project 'logs\m2_9_policy_collect.log')
Run-Capture 'STEP 2 REAL PyTorch: train 3 SkillGateNet MLPs, 120 epochs each (only successful teacher data)' @('-m','experiments.m2_sim.train_m2_9_skill_policy') (Join-Path $project 'logs\m2_9_policy_train.log')
Run-Capture 'STEP 3 REAL MuJoCo held-out from-home (3 policy seeds x target seeds 8..11) -- net alone picks all 4 actions' @('-m','experiments.m2_sim.plan_m2_9_learned_policy','--target-seeds','8','9','10','11','--out','reports\m2_9_learned_policy_heldout_results.json') (Join-Path $project 'logs\m2_9_policy_heldout.log')
Run-Capture 'STEP 4 REAL MuJoCo seen regression (3 policy seeds x target seeds 0..2)' @('-m','experiments.m2_sim.plan_m2_9_learned_policy','--target-seeds','0','1','2','--out','reports\m2_9_learned_policy_seen_results.json') (Join-Path $project 'logs\m2_9_policy_seen.log')
Write-Host ''
Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  M2.9 real work finished. Result files written. Console stays on final output.' -ForegroundColor Green
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
