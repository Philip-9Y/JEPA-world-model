# M2.11 报告：多步rollout微调state JEPA predictor——多步误差大降，但一步分支泛化超退化门槛；JEPA辅助真闭环仍21/21、已见少走6步

**日期：** 2027-01-01
**方案：** [M2_11_多步JEPA预测器微调方案.md](M2_11_多步JEPA预测器微调方案.md)（**数据来源在开跑前按实际文件修正：见下**）
**训练结果：** [m2_11_multistep_results.json](m2_11_multistep_results.json)
**闭环 held-out：** [m2_11_multistep_jepa_heldout_results.json](m2_11_multistep_jepa_heldout_results.json)
**闭环 seen：** [m2_11_multistep_jepa_seen_results.json](m2_11_multistep_jepa_seen_results.json)
**日志：** `logs/m2_11_multistep_train.log`、`logs/m2_11_multistep_jepa_heldout.log`、`logs/m2_11_multistep_jepa_seen.log`
**代码：** `train_m2_11_multistep_jepa.py`、`plan_m2_10_jepa_assisted.py`（新增`--jepa-dir`）、`test_m2_11_multistep_jepa.py`

## 0. 先纠正方案里一处数据来源（开跑前发现）

预写方案写的是“用M2.9 dataset连续分段老师轨迹动作”。实查 `m2_9_policy_bc_dataset.npz` 的 `actions` 是**动作类别整数0..3**，不是实际5维舵机位置，不能喂给M2.5 ActionStatePredictor。正式训练改用 **M2.2真实示范轨迹 `m2_2_trajectories.npz` 的实际5维动作**：64条episode、每条91状态/90动作，按原seeds train48/val16隔离，训练时只使用train48、验证只看val16；不用val调权重。其余架构/目标/门槛（仅微调predictor、encoder/target冻结、30epoch、lr1e-4、λ_traj1.0）未改。计划文档与报告都保留这个修正说明；原M2.5/M2.10结果不受影响。

## 1. 训练做了什么

- 从M2.5三个seed checkpoint复制；**冻结 online encoder 与 EMA target encoder**，只微调 `ActionStatePredictor`（latent16+action5→hidden128→16→L2单位球）；参数 **4,880**（predictor only；encoder/target不训练）。新目录 `experiments/m2_sim/runs/m2_11_multistep_jepa/m2_5_counterfactual_state_jepa_seed{0,1,2}.pt`（本地ignored，**不覆盖M2.5旧权重**）。
- 损失两部分：①原23,040反事实一步数据train17,280重放 `normalized_mse(predictor(encoder(s),a), target(next))`；②真实M2.2a轨迹多步开环rollout：从在线z_t开始用实际动作序列连续调用predictor，最多8步，每步与target encoder的真实未来状态潜比较（teacher-forced actions，student-forced latent），horizons 2/3/5/8。总loss=one-step +1.0×多步平均loss。
- Adam lr1e-4、wd1e-4、batch128、30epochs×3seeds；只微调predictor，总训练墙钟 **420.0s**（3个seed约115/116/125s；CPU/GPU混合实际device见日志，使用GPU）。
- 训练日志每seed one_step_nmse从epoch1降到epoch30（如seed0 .?→.00865），多步rollout loss降到.00909/.00854/.01280（按normalized_mse求和尺度；完整历史JSON）。

## 2. 验证：多步rollout大幅变好，但一步反事实分支退化超预写门槛

**A. 真实M2.2a验证episode16条上的开环多步latent rollout normalized_mse（越低越好；同一验证起点/真实动作，原M2.5 vs 微调M2.11）：**

| seed | 模型 | h1 | h2 | h3 | h5 | h8 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | M2.5原 | .11499 | .18017 | .25302 | .29641 | .39504 |
| 0 | **M2.11新** | **.00803** | **.01150** | **.01474** | **.02165** | **.03027** |
| 1 | M2.5原 | .18517 | .18172 | .25634 | .36828 | .44960 |
| 1 | **M2.11新** | **.00981** | **.01009** | **.01160** | **.01374** | **.01580** |
| 2 | M2.5原 | .21509 | .33778 | .41412 | .54072 | .60100 |
| 2 | **M2.11新** | **.01494** | **.01770** | **.02298** | **.03609** | **.05899** |

- **3/3 seed、h2/3/5/8全部比原M2.5低很多**（h2约10–19倍、h8约9–13倍降幅）；h1在这批真实教师轨迹上也大幅降低。原因：原M2.5只训一步、不是为自回归多步优化；M2.11直接在真实轨迹上学会多步自洽。**预写`all_horizons_gt1_improved_all_seeds=True`。**
- **B. 一步反事实branch验证（M2.5原分布val5,760）却退化：** 原M2.5 raw action MSE .000307/.000367/.000367均值.000347（官方口径）；M2.11新 rawMSE≈ .001214/.001139/.001248（JSON `normalized_mse×16`尺度 .019427/.018217/.019975），是原来的约 **3.95×/3.10×/3.40×**，超过预写“≤1.5×退化”门槛。**`one_step_not_degraded_gt_1p5x_all_seeds=False`，所以这次微调不能被宣布为无条件通过。** 虽然新模型rawMSE仍比persistence .0855小很多（`all_one_step_better_than_persistence=True`；注意JSON的`persistence_nmse`是online-current对照，不是官方target persistence，官方值以M2.5结果JSON为准）。
- **大白话解释：** 多步微调让模型在“老师真实会走的轨迹”上脑内连续演很多步更准；但对分布外的任意候选动作的一步后果预测变粗了（专门化了）。这是一个明确的多步精度 vs 一步反事实泛化 trade-off；不能只报rollout变好就隐瞒一步退化。不同数据分布/尺度不可混报，报告都列。

## 3. 换成M2.11多步微调predictor后，真MuJoCo闭环怎样

规划器沿用M2.10：每步 SkillGate logπ +1.0×JepaGoalValue(新predictor对四候选动作预测的下一潜)；价值头仍是冻结target潜空间上训练的M2.10；无手写阶段/时钟/暖启动。只换JEPA目录`experiments/m2_sim/runs/m2_11_multistep_jepa`。

| 对照组 | 结果 |
|---|---|
| M2.9基线（无JEPA） | held-out 12/12 mean26.75决策/6.218cm，总321；seen9/9 mean27.111/6.290，总244 |
| M2.10（原M2.5 predictor+价值辅助） | held-out12/12 mean26.333/6.337cm，总316，JEPA改1/316；seen9/9 mean25.889/6.296，总233，改2/233；总549 |
| **M2.11（多步微调predictor）** | held-out12/12 mean26.333/6.337cm，总316，JEPA改1/316（与M2.10相同）；**seen9/9 mean25.222/6.142cm，总227，改3/227**；**总543** |

- 真实MuJoCo held-out目标8–11×3=**12/12**；seen0–2×3=**9/9**；合计21/21，无失败。
- JEPA改判：held-out仍1/316（seed0/t8第22步hover→lift）；seen现在3/227：seed0/t2第17步hover→lift（新），seed1/t1第22步hover→lift，seed2/t2第17步hover→lift；均仍成功。对比M2.10，new fine-tuned predictor多改变1个seen决策（p0/t2），把该局从M2.10的33步→27步，少6；所以M2.10总549→M2.11总543（再少6/1.1%），相比M2.9原始565→543少22步（约3.9%）。
- **结论：** 微调后的多步predictor在当前JEPA辅助控制器里保持21/21成功，并在已见位置再多省6步；但成功率仍100%上限，不能证明更能抓；JEPA仍只是每步候选评分辅助，SkillGate先验主导，**没有真正多步CEM/MPC**。多步精度的提升已在验证集证明，但不是闭环比纯JEPA0/9更好或通用规划成功的证据；一步反事实分支还退化。需要权衡，不吹。

## 4. 本轮判定/限制/下一步

- **成果：** 首次训练了多步rollout目标下的state-JEPA predictor；多个horizon误差显著降低（3×horm类全赢原模型），且没有破坏当前JEPA辅助闭环成功，已见步数进一步小降。检查点新目录不覆盖旧；验证脚本/结果完整保存。
- **未通过项：** 预写的一步反事实泛化门槛1.5×未过（约3–4×退化）；没有多步CEM/MPC真正规划，闭环仍单步价值+SkillGate先验；21次简化状态小样本、无扰动/新物体/RGB/真机。下一步应做多步预测+价值/不确定性的真正CEM或MPC规划，并对一步/多步数据混合权重、LoRA/正则/更多混合动作轨迹做权衡。
- **实时：** 尝试M2.11真实PowerShell控制台+8765实时；控制台/查看器后来被其他应用覆盖/最小化，抓到的一张画面是别的窗口已删除，未把错误画面当证据；数值成绩全由日志/JSON/测试支撑。脚本`scripts/agent_live_m2_11_multistep.ps1`可供重现。模型仍不是最终通用世界模型。
