# Visible real console session for the local live viewer.
# It writes a demo Python training script line by line to an ignored demo folder,
# runs it with real PyTorch, then runs the real MuJoCo closed-loop command.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - actual terminal operations' } catch {}
try {
    $Host.UI.RawUI.BackgroundColor = 'Black'
    $Host.UI.RawUI.ForegroundColor = 'Gray'
    $bs = New-Object System.Management.Automation.Host.Size(142, 800)
    $ws = New-Object System.Management.Automation.Host.Size(138, 42)
    $Host.UI.RawUI.BufferSize = $bs
    $Host.UI.RawUI.WindowSize = $ws
} catch {}
Set-Location 'D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'
$python = Join-Path $PWD '.venv\Scripts\python.exe'
$env:PYTHONPATH = $PWD.Path
$demoDir = Join-Path $PWD 'experiments\m2_sim\runs\live_console_demo'
New-Item -ItemType Directory -Path $demoDir -Force | Out-Null
$demo = Join-Path $demoDir 'agent_live_demo.py'
$stopFile = Join-Path $PWD 'logs\stop_agent_live.txt'
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }
$utf8 = New-Object System.Text.UTF8Encoding($false)
$codeLines = @'
"""Live-written tiny training demo: LiftReadinessNet, real data, 8 epochs."""
import time
import numpy as np
import torch
import torch.nn as nn
from experiments.m2_sim.train_m2_7_readiness import LiftReadinessNet, binary_metrics
from experiments.m2_sim.reach_baseline import ROOT

def main():
    branch = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False)
    labels = np.load(ROOT / "experiments/m2_sim/data/m2_7_lift_readiness_labels.npz", allow_pickle=False)
    X = branch["next_states"].astype(np.float32)
    y = labels["success"].astype(np.float32)
    tr = labels["is_train"].astype(bool)
    mean = X[tr].mean(0); std = X[tr].std(0).clip(1e-3)
    Xn = (X - mean) / std
    xt = torch.from_numpy(Xn[tr]); yt = torch.from_numpy(y[tr])
    xv = torch.from_numpy(Xn[~tr]); yv = y[~tr]; yv_t = torch.from_numpy(yv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = LiftReadinessNet(23, 64).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossfn = nn.BCEWithLogitsLoss()
    print(f"[agent live demo] device={dev} train={len(xt)} val={len(xv)} params={sum(p.numel() for p in model.parameters())}", flush=True)
    for epoch in range(8):
        model.train(); perm = torch.randperm(len(xt)); losses = []
        for i in range(0, len(xt), 256):
            idx = perm[i:i+256]
            logits = model(xt[idx].to(dev)); loss = lossfn(logits, yt[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl = model(xv.to(dev)).cpu().numpy()
            vl_loss = float(lossfn(torch.from_numpy(vl).to(dev), yv_t.to(dev)).item())
        m = binary_metrics(vl, yv)
        print(f"[agent live demo] epoch {epoch+1:02d}/8 train_loss={np.mean(losses):.4f} val_loss={vl_loss:.4f} val_acc={m['accuracy']*100:.2f}% AUC={m['roc_auc']:.4f} TPR={m['tpr_recall']*100:.2f}%", flush=True)
        time.sleep(0.25)
    print("[agent live demo] finished: this was real PyTorch forward/backward/Adam on real MuJoCo-derived labels.", flush=True)

if __name__ == "__main__":
    main()
'@ -split "`r?`n"

$round = 0
while (-not (Test-Path -LiteralPath $stopFile) -and $round -lt 40) {
    $round += 1
    Clear-Host
    Write-Host '==========================================================================================' -ForegroundColor DarkCyan
    Write-Host '  AGENT_LIVE_DSH  -  MY ACTUAL WINDOWS CONSOLE  -  REAL CODE + REAL COMPUTE' -ForegroundColor Cyan
    Write-Host ("  round {0}   {1}" -f $round, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -ForegroundColor DarkGray
    Write-Host '==========================================================================================' -ForegroundColor DarkCyan
    Write-Host ''
    Write-Host 'STEP 1  WRITING CODE  ->  experiments\m2_sim\runs\live_console_demo\agent_live_demo.py' -ForegroundColor Yellow
    Write-Host '        (each line is really appended to disk now, then executed below)' -ForegroundColor DarkGray
    Write-Host ''
    [IO.File]::WriteAllText($demo, '', $utf8)
    foreach ($line in $codeLines) {
        [IO.File]::AppendAllText($demo, $line + "`n", $utf8)
        Write-Host ("  + " + $line) -ForegroundColor Gray
        Start-Sleep -Milliseconds 22
    }
    Write-Host ''
    Write-Host 'SAVED.  STEP 2  RUNNING REAL PYTORCH TRAINING (stdout streams live below)' -ForegroundColor Yellow
    Write-Host ("        > .venv\Scripts\python.exe -u " + $demo) -ForegroundColor DarkGray
    & $python -u $demo 2>&1 | ForEach-Object { "$_" }
    Write-Host ''
    Write-Host 'STEP 3  RUNNING REAL MuJoCo CLOSED-LOOP SIMULATION (official M2.7 seed2 -> target0)' -ForegroundColor Yellow
    Write-Host '        > .venv\Scripts\python.exe -u -m experiments.m2_sim.plan_m2_7_learned_readiness --model-seeds 2 --target-seeds 0 --out reports\_agent_live_plan.json' -ForegroundColor DarkGray
    & $python -u -m experiments.m2_sim.plan_m2_7_learned_readiness --model-seeds 2 --target-seeds 0 --out reports\_agent_live_plan.json 2>&1 | ForEach-Object { "$_" }
    Write-Host ''
    Write-Host ("[round " + $round + " complete] real code written, real network trained, real MuJoCo executed. Next round starts in 3s...") -ForegroundColor Green
    Write-Host 'LIVE VIEWER: http://127.0.0.1:8765/   stop: tell the agent or create logs\stop_agent_live.txt' -ForegroundColor Cyan
    Start-Sleep -Seconds 3
}
Write-Host ''
Write-Host 'Session stopped (stop file or round limit). The live viewer can stay open and keeps the last frame.' -ForegroundColor Yellow
Start-Sleep -Seconds 600
