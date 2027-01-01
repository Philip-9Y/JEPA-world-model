# M2.10 方案：在冻结的状态JEPA潜空间训练目标价值头，并让JEPA预测真正参与候选动作评分

**先写后跑，2027-01-01。** 截至M2.9：M2.8 LiftReadinessNet 9/9、M2.9 SkillGateNet heldout位置12/12都是非JEPA控制；M2.5状态JEPA已训练好预测器但未参与当前成功闭环。本轮要把它真正接入候选评分，先训练一个新价值头，以诚实验证“JEPA辅助是否改变/保持决策成功”，不预设一定提升（M2.9基线已12/12，上限是保持12/12）。

## A. 冻结JEPA的价值头训练（新模型）

- 复用已训练M2.5 `runs/m2_5_counterfactual_state_jepa_seed{0,1,2}.pt` 的 `target_encoder`（EMA、stop-grad）表示：输入23真实状态→16维单位球潜向量；**本次不更新encoder/predictor权重**。
- 数据：M2.8的23,040个状态与`success`绝对成功就绪标签（train17,280/val5,760，继承源episode分割）。目标：从当前潜状态预测“从该状态开始lift≤3决策内能否整局绝对成功”的同一标签（M2.8正例train7,611/val2,155）。
- 新 `JepaGoalValueNet`：输入16维潜向量→Linear64→SiLU→Linear64→SiLU→Linear1 logit；BCEWithLogitsLoss；**参数量 16*64+64+64*64+64+64+1 = 5,313**；Adam1e-3/wd1e-4、batch256、80epochs、3seeds（与JEPA seed0/1/2配对）；只训练这个轻量价值头，checkpoint本地ignored `runs/m2_10_jepa_value_seed{0,1,2}.pt`；结果`reports/m2_10_value_results.json`；日志`logs/m2_10_value_train.log`。
- 验证：val5760的accuracy/AUC/F1/混淆；与从原状态训练的LiftReadinessNet指标分开报告，证明的是“JEPA潜向量上能学目标价值”，不是新世界模型。

## B. JEPA辅助候选评分从home真MuJoCo闭环（预写）

- 基础策略使用M2.9 `SkillGateNet` seed s（先验：给四动作log概率`logπ_base(a|s)`）；JEPA使用同seed M2.5 online encoder+Predictor预测每个候选动作的下一潜向量，再用同seed新训练的JepaGoalValueNet给预测的下一潜打`V(a)=P(lift-ready from predicted next latent)`分。
- 融合：`score(a)=logπ_base(a|s) + λ·V(pred_z(a))`；λ预写 **1.0**；argmax score选动作。每25物理步真实state→上述预测/评分→真MuJoCo执行→重读→成功即停，最多90决策。无时钟/无暖启动/无手写阶段门控/无M2.8规则；JEPA/V对**每个候选动作**真产生分数，并记录是否改变base argmax。
- 正式验证：3个配对seed × held-out目标8–11 = **12次**，与M2.9 heldout同位置；已有M2.9基线12/12（独立结果不覆盖）。再跑已见0–2×3=9作为次要。输出`reports/m2_10_jepa_assisted_heldout_results.json`、`...seen_results.json`、日志。指标：成功率、与M2.9基线差异、JEPA改变argmax的决策数/占比、逐步候选V分数。
- **验收/解释：** 首要诚实：若成功率保持12/12且JEPA确有改变动作或候选分数记录，说明辅助接口已真接入不拖后腿；若降成功率/大量改错，也如实报告并分析。若0次改变，只能说评分在线但未影响决策，不能宣称JEPA提升。绝不能把M2.8/M2.9成绩算成JEPA，也不能把价值分类器说成完整RL/长期规划；仍是JEPA单步预测+价值、没有多步CEM/MPC。
