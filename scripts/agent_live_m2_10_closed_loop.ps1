# Re-run only the two M2.10 real MuJoCo loops after fixing SkillGate batch dim.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.10 JEPA value planner FIXED batch dim' } catch {}
try {
    $Host.UI.RawUI.BackgroundColor = 'Black'; $Host.UI.RawUI.ForegroundColor = 'Gray'
    $Host.UI.RawUI.BufferSize = New-Object System.Management.Automation.Host.Size(150, 4000)
    $Host.UI.RawUI.WindowSize = New-Object System.Management.Automation.Host.Size(138, 44)
} catch {}
$project = 'D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$python = Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH = $project; $utf8 = New-Object System.Text.UTF8Encoding($false)
function Run-Capture([string]$label, [string[]]$pyargs, [string]$logPath) {
    Write-Host ''; Write-Host ('=== ' + $label + ' ===') -ForegroundColor Cyan; Write-Host ('    > ' + $python + ' ' + ($pyargs -join ' ')) -ForegroundColor DarkGray
    $lines = New-Object System.Collections.Generic.List[string]
    & $python -u @pyargs 2>&1 | ForEach-Object { $s = "$_"; Write-Host $s; $lines.Add($s) }
    [IO.File]::WriteAllLines($logPath, $lines.ToArray(), $utf8)
}
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  M2.10 JEPA VALUE-ASSISTED PLANNER / FIXING A REAL BUG FROM THE FIRST RUN' -ForegroundColor Cyan
Write-Host '  Value heads already trained OK: mean val acc=98.72%, AUC=0.9992 (logs/m2_10_value_train.log).' -ForegroundColor Gray
Write-Host '  Bug: gate(st) lost batch dim -> log_softmax(dim=1) IndexError. Fix: gate(st.unsqueeze(0)).' -ForegroundColor Yellow
Write-Host '  Failed run produced no results; failure logs retained? They will be replaced by this corrected run log.' -ForegroundColor Gray
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Run-Capture 'STEP 1 FIXED REAL MuJoCo from-home HELD-OUT targets 8,9,10,11: JEPA predicts next latent for all 4 candidates -> value -> score with SkillGate prior' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','8','9','10','11','--lam','1.0','--out','reports\m2_10_jepa_assisted_heldout_results.json') (Join-Path $project 'logs\m2_10_jepa_assisted_heldout.log')
Run-Capture 'STEP 2 FIXED REAL MuJoCo from-home SEEN regression targets 0,1,2 with same JEPA-assisted rule' @('-m','experiments.m2_sim.plan_m2_10_jepa_assisted','--target-seeds','0','1','2','--lam','1.0','--out','reports\m2_10_jepa_assisted_seen_results.json') (Join-Path $project 'logs\m2_10_jepa_assisted_seen.log')
Write-Host ''; Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  Corrected JEPA-assisted real MuJoCo loops finished. Check real success and JEPA changed counts.' -ForegroundColor Green
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
