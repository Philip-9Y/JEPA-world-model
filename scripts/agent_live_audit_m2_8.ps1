# Visible real console: independent read-only audit of saved M2.8 checkpoints,
# train/val split, recomputed validation metrics, and fresh from-home MuJoCo runs.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.8 independent checkpoint/split/closed-loop audit' } catch {}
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
Write-Host '  AGENT LIVE / M2.8 INDEPENDENT VERIFICATION / READ-ONLY + FRESH MuJoCo CLOSED LOOP' -ForegroundColor Cyan
Write-Host '  Check: saved weights & JSON, strict trajectory seed split, train-only normalization,' -ForegroundColor Gray
Write-Host '         recompute validation metrics, then from-home real MuJoCo 3x3 success.' -ForegroundColor Gray
Write-Host '  Also: report exactly where the JEPA world model body is (and is not) attached.' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_8_独立验收方案.md') 'NEW INDEPENDENT VERIFICATION PLAN (before running)' 70
Show-Code (Join-Path $project 'experiments\m2_sim\audit_m2_8_checkpoint_and_split.py') 'AUDIT CODE: checkpoint hashes + recompute val + source-seed isolation + train-only normalization' 140
Run-Capture 'STEP 1 READ-ONLY AUDIT: 3 saved LiftReadinessNet checkpoints vs M2.8 result JSON; 5760 val states recomputed; no training/no weight changes' @('-m','experiments.m2_sim.audit_m2_8_checkpoint_and_split') (Join-Path $project 'logs\m2_8_independent_verification.log')
Run-Capture 'STEP 2 FRESH real MuJoCo from-home closed loop with the SAVED M2.8 weights: 3 model seeds x target 0,1,2' @('-m','experiments.m2_sim.plan_m2_7_learned_readiness','--model-seeds','0','1','2','--target-seeds','0','1','2','--readiness-dir','experiments\m2_sim\runs\m2_8_abs_readiness','--out','reports\m2_8_independent_verification_closed_loop_results.json') (Join-Path $project 'logs\m2_8_independent_verification_closed_loop.log')
Write-Host ''
Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  Verification steps finished. Read reports/m2_8_independent_verification.json + fresh loop JSON.' -ForegroundColor Green
Write-Host '  JEPA world model (M2.5 state JEPA) is NOT loaded by these 9 LiftReadinessNet actions.' -ForegroundColor Yellow
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
