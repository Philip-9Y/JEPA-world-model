# M2.10 报告：在冻结的JEPA潜向量上训练价值头，并让JEPA真实参与候选动作评分（21/21成功，改判3步都省步数）

**日期：** 2027-01-01
**预写方案：** [M2_10_JEPA辅助候选规划方案.md](M2_10_JEPA辅助候选规划方案.md)
**价值头结果：** [m2_10_value_results.json](m2_10_value_results.json)
**held-out 新位置闭环：** [m2_10_jepa_assisted_heldout_results.json](m2_10_jepa_assisted_heldout_results.json)
**已见位置回归：** [m2_10_jepa_assisted_seen_results.json](m2_10_jepa_assisted_seen_results.json)
**真实控制台画面：** [训练中](m2_10_agent_live_progress.jpg)、[JEPA辅助最终闭环](m2_10_agent_live_closed_loop.jpg)
**代码：** `train_m2_10_jepa_value.py`、`plan_m2_10_jepa_assisted.py`、`test_m2_10_jepa_assisted.py`
**日志：** `logs/m2_10_value_train.log`、`logs/m2_10_jepa_assisted_heldout.log`、`logs/m2_10_jepa_assisted_seen.log`

## 1. 目标：真正把预言家JEPA接回候选评分

M2.8/M2.9成功路径都没用JEPA：M2.8是学习lift就绪p+手写门控；M2.9是模仿老师四动作BC。本轮坚持**冻结**已训练的M2.5 state JEPA（online encoder、EMA target、动作条件predictor权重都不改），新训练一个JEPA潜空间目标价值头；然后在真MuJoCo从home时，让M2.5动作条件predictor对**每个真实候选动作**预测下一潜向量，价值头给“下一步lift-ready概率”，再与M2.9 SkillGate策略先验合成评分选动作。

## 2. 新训练：JepaGoalValueNet（只训练价值头，JEPA冻结）

- 输入：M2.5 `target_encoder` 对真实state23给出的**16维单位球target潜向量**；标签：同一状态的M2.8整局绝对成功lift就绪标签（真MuJoCo执行lift≤3决策；train17,280/val5,760；正例7611/2155）。
- 网络：`16→64→SiLU→64→SiLU→1`；**5,313参数**（16×64+64+64×64+64+64+1）；BCEWithLogitsLoss；Adam1e-3/wd1e-4；batch256、80epochs、3seeds与JEPA seed0/1/2配对。训练37.5s（CUDA），only value head; target encoder no grad/frozen。
- checkpoint：本地ignored `experiments/m2_sim/runs/m2_10_jepa_value_seed{0,1,2}.pt`；结果JSON含3×80epoch history与JEPA checkpoint sha256。

| JEPA/value seed | val accuracy | ROC-AUC | 正类TPR | 负类TNR |
|---:|---:|---:|---:|---:|
| 0 | 99.39% | .9994 | 98.89% | 99.69% |
| 1 | 97.40% | .9988 | 99.35% | 96.23% |
| 2 | 99.36% | .9995 | 99.58% | 99.22% |
| 均值 | **98.72%** | **.99924** | 99.27% | 98.38% |

- Balanced acc均值98.83%；JSON中保留每seed完整混淆矩阵、precision、F1、history。说明**16维JEPA潜向量保留了足够的“lift就绪价值”信息**，小价值头能学得不错；这不是世界模型新训练，也不证明会长期规划。
- 这一步与M2.8从原23维状态训练的LiftReadinessNet是**不同输入**：这个是读JEPA的16维target潜向量；不能把两者分数直接等同为一个模型。

## 3. JEPA辅助规划规则（预写λ=1.0）

每一步对四个真实候选动作 a∈{hover,descend,close,lift}：

1. `gate_logits, gate_logp = SkillGateNet(state23)`：基础策略先验四动作log概率
2. `z = online_encoder(state23_norm)`：当前在线潜向量
3. 对每个候选真实舵机动作5，标准化后用JEPA `predictor(z, action_a)` 预测下一步潜向量 `ẑ'_a`（16维）
4. 新价值头 `V_a = sigmoid(JepaGoalValueNet(ẑ'_a))`：预测做了该动作后、下一步状态是否lift-ready
5. `score_a = gate_logp_a + 1.0 * V_a`，argmax选a
6. 真MuJoCo执行25步→读真实新state→重复，成功即停/最多90。

没有手写运动阶段规则、无时钟、无暖启动、无M2.4/M2.8老师动作输出；但基础先验 SkillGateNet是M2.9行为克隆，**不是纯JEPA规划**。JEPA真实被调用于给每个候选动作的下一潜向量打分；是单步前瞻+价值，不是多步rollout/CEM/MPC/RL。

## 4. 真实MuJoCo从home结果

### 正式held-out目标8/9/10/11 × 3配对seed=12
| 策略/JEPA/value seed | target8 | target9 | target10 | target11 |
|---:|---|---|---|---|
| 0 | 成功24步，JEPA改判1次 | 24/0 | 30/0 | 30/0 |
| 1 | 24/0 | 23/0 | 23/0 | 30/0 |
| 2 | 24/0 | 24/0 | 30/0 | 30/0 |

- **12/12成功**；平均决策 **26.333**（M2.9基线26.75；总决策321→316，少5）；平均最终真实抬高 **6.337cm**（基线6.218）；全部8接触。
- JEPA+价值改变基础策略argmax：**1/316次决策(0.32%)**。唯一改判：seed0/target8第22决策，SkillGate原想`hover`，对四候选的JEPA V≈[hover0.000,descend0.000,close1.000,lift1.000]；合成score把动作改为`lift`。该局最终成功24步（M2.9基线29步），**改判省了5步且仍成功**。
- 12次共316个决策，总墙钟1.34s（含每步4候选JEPA前向与价值头；GPU）。

### 已见目标0/1/2 ×3=9
- **9/9成功**；平均决策25.889（基线27.111；总244→233，少11）；平均最终抬高6.296cm（基线6.290）；全部8接触；墙钟1.05s。
- JEPA改判 **2/233次决策(0.86%)**：seed1/target1第22步 hover→lift（基线29→辅助24步）；seed2/target2第17步 hover→lift（33→27步）；都仍成功。

### 合计
- 21 runs全部成功（held-out12/12 + seen9/9，与M2.9基线同为21/21；成功率上限已100%，不能提升成功率，评价改善看步数/增益）。
- 总决策数 M2.9基线 **565** → M2.10辅助 **549**，少16次决策，约**少2.83%**；JEPA在总549次决策中改变了3次（均从hover改lift），每次节约5–6步，全部成功。其余546次策略先验胜出。
- 结论：JEPA不是只当旁白，它确实算出了每步四候选的预测潜向量与V值，并在3步真实改变动作且没破坏成功；但**绝大多数决策仍由SkillGate行为克隆先验决定**，所以只能说“小样本里JEPA辅助有轻微加速效果”，不能说JEPA独立规划解决，更不是通用/真机。

## 5. 失败/调试记录（如实）

- 价值头训练成功；第一次JEPA辅助规划在保存结果前崩了：`gate((st-mean)/std)` 传入单条1D，SkillGateNet输出[4]，`log_softmax(dim=1)`报`IndexError: Dimension out of range`。修复：加batch维 `.unsqueeze(0)`。旧错误日志已被修正后的正常日志覆盖，但执行日志保留经过。修复后真实held-out/seen全跑完，未改规则/λ/挑选seed。
- 模型/方法边界：这是**单步JEPA预测 + 新训练价值头 + 行为克隆策略先验**的组合，不是M2.5纯JEPA0/9修复成多步CEM；没有长期return/RL/多步rollout。21次小样本同一简化场景/一个方块/四个固定技能；无RGB/真机/M3/M4/新物体扰动泛化。
- SkillGateNet是老师M2.8行为克隆（老师32/36只成功轨迹）；JEPA价值头只用M2.8标签train种子；不能把分类器/策略成功称世界模型自主规划。当前JEPA这次有真正参与每步评分且影响3步，这是相对M2.8/M2.9“JEPA未接进闭环”的实质进展，但仍是辅助角色。

## 6. 文件/实时

- 代码：`experiments/m2_sim/train_m2_10_jepa_value.py`、`plan_m2_10_jepa_assisted.py`、`test_m2_10_jepa_assisted.py`。权重`experiments/m2_sim/runs/m2_10_jepa_value_seed*.pt`本地ignored，不覆盖JEPA原权重；M2.8/M2.9原结果不变。
- 真实控制台：`scripts/agent_live_m2_10.ps1`展示方案/价值头源码→真训练3×80epoch→真MuJoCo；修复后`scripts/agent_live_m2_10_closed_loop.ps1`重跑闭环。真实画面`reports/m2_10_agent_live_progress.jpg`（训练中）、`m2_10_agent_live_closed_loop.jpg`（最终闭环）。本机 http://127.0.0.1:8765/ 实时查看器在运行至人工停止/外部最小化，文档不假设永久在线。
