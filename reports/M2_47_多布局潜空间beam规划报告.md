# M2.47 报告：多布局九物体真JEPA潜空间beam规划——106/108成功、所有成功轨迹比BC更少步；但成功率仍略低于BC
**日期：** 2027-01-02
**代码：** `train_m2_47_latent_prior_value.py`、`train_m2_47_readiness_value.py`、`plan_m2_47_latent_beam.py`
**结果：** [beam 106/108](m2_47_latent_beam_results.json)、[prior/value](m2_47_latent_prior_value_results.json)、[readiness](m2_47_readiness_value_results.json)、[BC对照控制 top1](m2_47_top1_control.json)
**依赖世界模型：** M2.46 `m2_46_counterfactual_jepa_multistep_seed{0,1,2}.pt`（online encoder + predictor，latent32；M2.46报告见同目录）

## 1. 做了什么
- **M2.47a**：在冻结的 M2.46 target latent 上训练两个小头（A/B/C训练，D未见）：
  - **latent action prior**：32→64→64→4；D零样本技能准确率 **.967**、macro recall .960；
  - **progress value**：latent32+goal xy→目标cube高度进度；D MSE .0039/.0045/.0062（均值基线 .2102）、corr .995/.996/.992；
  - **readiness value**（最终规划用）：latent32+goal xy→“现在真实执行lift能不能成功”（label来自M2.46真实lift分支：绝对抬高≥5cm且xy≤5cm）；D 零样本 **acc 1.0、AUC 1.0**（D正例率 .343）。
- **M2.47b**：在M2.46 multistep predictor上做**潜空间beam规划**：
  - H=3、beam=8；每一步对4技能展开，M2.46 predictor预测下一latent，readiness value打分；
  - **首步先验= M2.41 BC策略（真实state，GRU隐状态逐步传递）**；后续动作先验= M2.47 latent prior；
  - 选最优序列的首个动作，在真实MuJoCo执行25步→重观测→重规划；最多90决策；
  - train A/B/C；零样本测 A/B/C/D；每seed匹配同seed M2.46/M2.41/M2.47权重；GPU；无CEM、无RL、无手写阶段门控（低层IK/夹爪执行器仍手写）。

## 2. 结果：首个多物体/多布局真JEPA潜空间beam闭环
| seed | A | B | C | D(未见) | 总 |
|---:|---:|---:|---:|---:|---:|
| 0 | 9/9 | 9/9 | 8/9 | 9/9 | 35/36 |
| 1 | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 |
| 2 | 9/9 | 9/9 | 9/9 | 9/9 | 36/36 |
| **合计** | **27/27** | **27/27** | **26/27** | **26/27** | **106/108 (98.1%)** |

- D 未见布局零样本 **26/27**；整体 **106/108**。
- 成功时 gain 与BC相同（80.5–91.3mm，8接触）；**但更少步**：
  - BC M2.41：108/108，总步数 **6855**，均值 **63.47**（54–74）；
  - M2.47b：106/108，总步数 **6316**，均值 **58.48**（把两次90步失败也算进去）；只算成功106条均值 **57.89**（47–65）；
  - 逐目标配对（仅106条成功）：**106/106条与BC步数不同且都更少**；平均少 **5.67步**，范围少2–14步；45/106条少≥5步。
- 两次失败：
  - seed0 C target0：seq=82×approach、0 descend、6 close、2 lift，跑满90步；xy误差46.1mm、无接触——**卡在approach**；
  - seed1 D target2：0 approach、0 descend、39 close、51 lift，无接触——**没靠近就close/lift**；
  - 都是90步到期失败；说明世界模型规划仍可能走错分支/卡住。
- **对照M2.41 BC**：BC成功率更高（108/108 vs106/108），但M2.47在成功样本上全部更省步；所以本轮结论是“**真JEPA规划首次能闭环、更快，但稳定性略逊于BC**”，不能说超过BC。

## 3. 重要排查：一个BC隐状态bug及作废结果
- 第一次跑M2.47b时用 **无记忆BC**（每步 `bc(inp)`不传GRU hidden）做首步先验，连“bc-topk=1只跟BC首候”都0/9——明显不对。
- 发现M2.41 BC是**带GRU历史隐状态**的（`logits,hidden=bc(inp,hidden)`）；修复为每个目标维护并逐步传递 `bc_hidden`。修复后：
  - `bc-topk=1`对照：seed0 A **9/9**、D **9/9**（18/18），恢复BC；证明harness正确。
  - 修复前所有M2.47b规划扫描（progress/readiness/top2等）**全部作废**，不作为结果；保留的 `m2_47_top1_control.json` 是修复后的对照。
  - 最终正式结果用修复后的 `bc-topk=4`（全动作候选）+ readiness value，上述106/108。

## 4. 边界（不要吹）
- 不是纯JEPA：依赖 **M2.41 BC首步先验** + M2.47 latent prior + readiness value；只有低层IK/夹爪执行器手写；不是CEM、不是RL、不是像素/六类/篮子/真机。
- 只验证同一批9个同尺寸同色物体的4个布局；goal xy给定；D只是布局留出，不是新物体/新颜色/新尺寸。
- 规划延迟未逐决策落盘：108局（含模型加载）总墙钟95.4s；不能据此说实时；下一步要为UI记录 per-decision plan_ms/显存。
- 正式最佳仍是 **M2.12：21/21、486步**（固定单方块）；**M2.41 BC：108/108**仍是当前最佳九物体策略；M2.47b是**首个多物体/多布局真JEPA潜空间beam规划闭环（106/108，更省步）**，但成功率还差2局。
- 本轮未开窗口、未自动弹窗。

## 5. 下一步
1. 失败修复：加BC fallback/不确定性（当预测价值差距小或连续卡住时退回BC首步）；针对2个失败种子做DAgger/硬负例；目标先做到≥108/108。
2. 记录每决策规划耗时/显存/候选轨迹，用于实时界面（M2.47b目前没落盘plan_ms）。
3. 扩到六类随机/视觉/篮子前，先把“同一场景九物体”的规划稳定性与真实延迟做扎实；不把M2.47b说成完整自主。
