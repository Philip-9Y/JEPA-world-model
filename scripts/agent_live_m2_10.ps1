# M2.10 real project work in visible PowerShell: value head on frozen JEPA
# latents, then JEPA-assisted candidate scoring in true MuJoCo from home.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.10 JEPA value-assisted planning' } catch {}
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
function Show-Code([string]$path, [string]$label, [int]$maxLines = 140) {
    Write-Host ''
    Write-Host ('=== ' + $label + ' ===') -ForegroundColor Yellow
    $i = 0
    Get-Content -LiteralPath $path -Encoding UTF8 | Select-Object -First $maxLines | ForEach-Object { $i++; Write-Host ('{0,3}  {1}' -f $i, $_) -ForegroundColor Gray; Start-Sleep -Milliseconds 4 }
}
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  AGENT LIVE / M2.10 REAL TRAINING + REAL MuJoCo / JEPA VALUE-ASSISTED PLANNING' -ForegroundColor Cyan
Write-Host '  Freeze M2.5 state JEPA encoder/predictor. Train JEPA-latent goal value head.' -ForegroundColor Gray
Write-Host '  Then score ALL 4 candidate actions: log SkillGate prior + 1.0 * V(JEPA(predicted next latent)).' -ForegroundColor Gray
Write-Host '  This is single-step JEPA prediction + value, NOT yet multi-step CEM/MPC or RL.' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_10_JEPA辅助候选规划方案.md') 'NEW PLAN M2.10 (before execution)' 90
Show-Code (Join-Path $project 'experiments\m2_sim\train_m2_10_jepa_value.py') 'NEW CODE: JepaGoalValueNet on frozen M2.5 JEPA target latents' 130
Run-Capture 'STEP 1 REAL PyTorch: train 3 goal-value heads on frozen JEPA latents for M2.8 absolute lift-readiness labels' @('-m','experiments.m2_sim.train_m2_10_jepa_value') (Join-Path $project 'logs\m2_10_value_train.log')
Run-Capture 'STEP 2 REAL MuJoCo from-home HELD-OUT targets 8,9,10,11: JEPA predicts next latent for all 4 candidates -> value -> score with SkillGate prior' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','8','9','10','11','--lam','1.0','--out','reports\m2_10_jepa_assisted_heldout_results.json') (Join-Path $project 'logs\m2_10_jepa_assisted_heldout.log')
Run-Capture 'STEP 3 REAL MuJoCo from-home SEEN regression targets 0,1,2 with same JEPA-assisted rule' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','0','1','2','--lam','1.0','--out','reports\m2_10_jepa_assisted_seen_results.json') (Join-Path $project 'logs\m2_10_jepa_assisted_seen.log')
Write-Host ''
Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  M2.10 real work finished. Check JEPA changed decisions & true success in JSON/logs.' -ForegroundColor Green
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
