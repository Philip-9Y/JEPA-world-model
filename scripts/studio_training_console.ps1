﻿# Original-style visible PowerShell training console for the studio two-board workflow.
# Default: live-follow real training metrics + project latest milestone (watch mode).
# Optional: -Start runs a real train_worker training run first (use carefully: same run dir).
# Run from the training board button:
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\studio_training_console.ps1 -Task visual
param([ValidateSet('visual','world')][string]$Task = 'visual', [switch]$Start, [int]$Epochs = 0)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$taskLabel = if ($Task -eq 'world') { 'world (M2.42 一步世界模型 / 研究预测)' } else { 'visual (M2.25b 六类视觉识别 / 实时MVP)' }
try { $Host.UI.RawUI.WindowTitle = "AGENT_LIVE_TRAIN - studio $taskLabel" } catch {}
$py = Join-Path $root '.venv\Scripts\python.exe'
$runDir = Join-Path $root ("experiments\m2_sim\runs\train_$Task")
$metrics = Join-Path $runDir 'metrics.jsonl'
$logPath = Join-Path $root ("logs\studio_train_$Task`_console.log")
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " JEPA-Grasp 模型训练板块 · 原版 PowerShell 训练台（真实训练监控）" -ForegroundColor Cyan
Write-Host " 任务: $taskLabel"
Write-Host " 训练软件负责真实 PyTorch 训练；本窗口实时跟随真实 metrics / 项目最新进展。"
Write-Host " 仿真窗口: M2.49 九物体 true-JEPA 原生 MuJoCo（训练板块按钮可另开）"
Write-Host "======================================================================" -ForegroundColor Cyan
if ($Start) {
    if ($Epochs -le 0) { $Epochs = if ($Task -eq 'world') { 100 } else { 40 } }
    Write-Host "[real training] $py -u -m experiments.studio.train_worker --task $Task --epochs $Epochs --seed 0" -ForegroundColor Yellow
    & $py -u -m experiments.studio.train_worker --task $Task --epochs $Epochs --seed 0 2>&1 | Tee-Object -FilePath $logPath
    Write-Host "[real training] finished; watching metrics..." -ForegroundColor Green
}
$last = ''
while ($true) {
    $now = Get-Date -Format 'HH:mm:ss'
    $lines = @()
    $lines += "[$now] 模型训练 · $Task · 实时监控（每2秒）"
    if (Test-Path -LiteralPath $metrics) {
        $m = Get-Content -LiteralPath $metrics -Encoding UTF8 -Tail 3 -ErrorAction SilentlyContinue
        $all = Get-Content -LiteralPath $metrics -Encoding UTF8 -ErrorAction SilentlyContinue
        $lines += "  metrics: $($all.Count) epochs | latest:"
        foreach ($ln in $m) { if ($ln.Length -gt 220) { $ln = $ln.Substring(0,220) + '...' }; $lines += "   " + $ln }
    } else { $lines += "  metrics.jsonl 尚未生成：到训练软件选择任务并点【开始真实训练】。" }
    $exec = Join-Path $root '执行日志.md'
    if (Test-Path -LiteralPath $exec) {
        # newest by entry number, NOT the pinned #61 convention at the top of the file
        $latest = Select-String -LiteralPath $exec -Pattern '^## \[20[^\]]+\] #\d+' -Encoding UTF8 |
            Sort-Object { [int]([regex]::Match($_.Line, '#(\d+)').Groups[1].Value) } -Descending |
            Select-Object -First 1
        if ($latest) { $lines += "  项目最新: " + $latest.Line.Substring(0, [Math]::Min(150, $latest.Line.Length)) }
    }
    $lines += "  训练软件: JEPA-Grasp 模型训练软件 | 交互软件: 实时控制页默认 M2.49 九物体真JEPA"
    $text = ($lines -join "`n")
    Clear-Host
    Write-Host $text -ForegroundColor Gray
    Write-Host "`n按 Ctrl+C 关闭此监控窗口（不会停止训练软件）。" -ForegroundColor DarkGray
    Start-Sleep -Seconds 2
}
