# M2.12 visible real work: train latent-action prior, then multi-step beam MPC.
$ErrorActionPreference = 'Continue'
try { $Host.UI.RawUI.WindowTitle = 'AGENT_LIVE_DSH - M2.12 multi-step JEPA beam MPC'; $Host.UI.RawUI.BackgroundColor='Black'; $Host.UI.RawUI.ForegroundColor='Gray'; $Host.UI.RawUI.BufferSize=New-Object System.Management.Automation.Host.Size(150,4000); $Host.UI.RawUI.WindowSize=New-Object System.Management.Automation.Host.Size(138,44) } catch {}
$project='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'; Set-Location $project
$python=Join-Path $project '.venv\Scripts\python.exe'; $env:PYTHONPATH=$project; $utf8=New-Object System.Text.UTF8Encoding($false)
function Run-Capture([string]$label,[string[]]$pyargs,[string]$logPath){ Write-Host ''; Write-Host ('=== '+$label+' ===') -ForegroundColor Cyan; Write-Host ('    > '+$python+' '+($pyargs -join ' ')) -ForegroundColor DarkGray; $lines=New-Object System.Collections.Generic.List[string]; & $python -u @pyargs 2>&1 | ForEach-Object { $s="$_"; Write-Host $s; $lines.Add($s) }; [IO.File]::WriteAllLines($logPath,$lines.ToArray(),$utf8) }
function Show-Code([string]$path,[string]$label,[int]$max=70){ Write-Host ''; Write-Host ('=== '+$label+' ===') -ForegroundColor Yellow; $i=0; Get-Content -LiteralPath $path -Encoding UTF8 | Select-Object -First $max | ForEach-Object { $i++; Write-Host ('{0,3}  {1}' -f $i,$_) -ForegroundColor Gray; Start-Sleep -Milliseconds 2 } }
Clear-Host
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Write-Host '  AGENT LIVE / M2.12 MULTI-STEP JEPA LATENT BEAM MPC + LATENT ACTION PRIOR TRAIN' -ForegroundColor Cyan
Write-Host '  M2.11 multi-step predictor + M2.10 value + new latent action prior (16->64->64->4)' -ForegroundColor Gray
Write-Host '  First action prior = SkillGate(real state); future prior = LatentPrior(pred latent);' -ForegroundColor Gray
Write-Host '  Beam H=3, B=8, score = sum prior logp + 1.0*sum V; execute first action, reobserve, replan.' -ForegroundColor Gray
Write-Host '  Real MuJoCo does not use predicted latent as success; only for choosing actions.' -ForegroundColor Cyan
Write-Host '==========================================================================================' -ForegroundColor DarkCyan
Start-Sleep -Seconds 2
Show-Code (Join-Path $project 'reports\M2_12_多步束搜索潜空间MPC方案.md') 'M2.12 PREWRITTEN PROTOCOL' 45
Show-Code (Join-Path $project 'experiments\m2_sim\train_m2_12_latent_action.py') 'NEW LatentActionPriorNet TRAINING CODE' 80
Run-Capture 'STEP 1 REAL PyTorch: train JEPA-latent action prior 3 seeds (M2.9 train653/val335) on frozen JEPA target latents' @('-m','experiments.m2_sim.train_m2_12_latent_action') (Join-Path $project 'logs\m2_12_latent_action_train.log')
Run-Capture 'STEP 2 REAL MuJoCo: multi-step beam MPC HELD-OUT targets 8,9,10,11 (H3 B8 lamV1.0, M2.11 predictor)' @('-m','experiments.m2_sim.plan_m2_12_beam_mpc','--target-seeds','8','9','10','11','--horizon','3','--beam','8','--lam-v','1.0','--out','reports\m2_12_beam_mpc_heldout_results.json') (Join-Path $project 'logs\m2_12_beam_mpc_heldout.log')
Run-Capture 'STEP 3 REAL MuJoCo: multi-step beam MPC SEEN targets 0,1,2 (same fixed rule)' @('-m','experiments.m2_sim.plan_m2_12_beam_mpc','--target-seeds','0','1','2','--horizon','3','--beam','8','--lam-v','1.0','--out','reports\m2_12_beam_mpc_seen_results.json') (Join-Path $project 'logs\m2_12_beam_mpc_seen.log')
Write-Host ''; Write-Host 'M2.12 real work finished. Check real success/steps and whether multi-step beam helps or hurts.' -ForegroundColor Green
Start-Sleep -Seconds 1800
