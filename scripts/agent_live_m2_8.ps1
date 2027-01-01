# Real M2.8 project work shown in a visible Windows PowerShell console.
# Steps: show actual new code, collect absolute-success labels in MuJoCo,
# retrain LiftReadinessNet on the fixed labels, run the real from-home planner.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.8 real project work' } catch {}
try {
    $Host.UI.RawUI.BackgroundColor = 'Black'
    $Host.UI.RawUI.ForegroundColor = 'Gray'
    $Host.UI.RawUI.BufferSize = New-Object System.Management.Automation.Host.Size(150, 3000)
    $Host.UI.RawUI.WindowSize = New-Object System.Management.Automation.Host.Size(138, 42)
} catch {}
$project = 'D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'
Set-Location $project
$python = Join-Path $project '.venv\Scripts\python.exe'
$env:PYTHONPATH = $project
$utf8 = New-Object System.Text.UTF8Encoding($false)
$demoDir = Join-Path $project 'experiments\m2_sim\runs\live_console_demo'
New-Item -ItemType Directory -Path $demoDir -Force | Out-Null
function Run-Capture([string]$label, [string[]]$pyargs, [string]$logPath) {
    Write-Host ''
    Write-Host ('=== ' + $label + ' ===') -ForegroundColor Cyan
    Write-Host ('    > ' + $python + ' ' + ($pyargs -join ' ')) -ForegroundColor DarkGray
    $lines = New-Object System.Collections.Generic.List[string]
    & $python -u @pyargs 2>&1 | ForEach-Object {
        $s = "$_"
        Write-Host $s
        $lines.Add($s)
    }
    [IO.File]::WriteAllLines($logPath, $lines.ToArray(), $utf8)
}
function Show-Code([string]$path, [string]$label) {
    Write-Host ''
    Write-Host ('=== ' + $label + ' ===') -ForegroundColor Yellow
    $i = 0
    Get-Content -LiteralPath $path -Encoding UTF8 | ForEach-Object {
        $i++
        Write-Host ('{0,3}  {1}' -f $i, $_) -ForegroundColor Gray
        Start-Sleep -Milliseconds 5
    }
}
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  AGENT LIVE  /  M2.8 REAL PROJECT WORK  /  ACTUAL WINDOWS POWERSHELL CONSOLE' -ForegroundColor Cyan
Write-Host '  Fix: lift-readiness label = ABSOLUTE task success, not gain from current mid-air state.' -ForegroundColor Gray
Write-Host '  Everything below is executing for real on this machine. Watch: http://127.0.0.1:8765/' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_8_绝对成功就绪价值方案.md') 'NEW PLAN (before running anything)'
Show-Code (Join-Path $project 'experiments\m2_sim\collect_m2_8_readiness.py') 'NEW CODE: collect_m2_8_readiness.py (absolute-success labels)'
Run-Capture 'STEP 1  REAL MuJoCo label collection: 23,040 states, execute lift max 3 decisions, label ABSOLUTE task success' @('-m','experiments.m2_sim.collect_m2_8_readiness') (Join-Path $project 'logs\m2_8_absolute_collect.log')
Write-Host ''
Write-Host '=== STEP 2  REAL PyTorch retrain with fixed labels (same MLP/config as M2.7, separate checkpoints) ===' -ForegroundColor Cyan
Write-Host '    > .venv\Scripts\python.exe -u -m experiments.m2_sim.train_m2_7_readiness --labels experiments\m2_sim\data\m2_8_absolute_readiness_labels.npz --out reports\m2_8_absolute_readiness_results.json --checkpoint-dir experiments\m2_sim\runs\m2_8_abs_readiness --epochs 40 --batch 256 --hidden 64 --seeds 0 1 2' -ForegroundColor DarkGray
Run-Capture 'training LiftReadinessNet on absolute-success labels' @('-m','experiments.m2_sim.train_m2_7_readiness','--labels','experiments\m2_sim\data\m2_8_absolute_readiness_labels.npz','--out','reports\m2_8_absolute_readiness_results.json','--checkpoint-dir','experiments\m2_sim\runs\m2_8_abs_readiness','--epochs','40','--batch','256','--hidden','64','--seeds','0','1','2') (Join-Path $project 'logs\m2_8_absolute_readiness_train.log')
Run-Capture 'STEP 3  REAL MuJoCo from-home closed loop with M2.8 absolute-success checkpoints (no clock/warm-start/BC)' @('-m','experiments.m2_sim.plan_m2_7_learned_readiness','--model-seeds','0','1','2','--target-seeds','0','1','2','--readiness-dir','experiments\m2_sim\runs\m2_8_abs_readiness','--out','reports\m2_8_absolute_readiness_closed_loop_results.json') (Join-Path $project 'logs\m2_8_absolute_readiness_closed_loop.log')
Write-Host ''
Write-Host '==========================================================================================' -ForegroundColor Green
Write-Host '  M2.8 real work steps finished on this visible console. Result files were written.' -ForegroundColor Green
Write-Host '  This screen stays here for inspection; live viewer can remain open on the last frame.' -ForegroundColor Green
Write-Host '==========================================================================================' -ForegroundColor Green
Start-Sleep -Seconds 1800
