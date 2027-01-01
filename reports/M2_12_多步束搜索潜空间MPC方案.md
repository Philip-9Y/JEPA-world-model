# M2.12 方案：训练JEPA潜空间动作先验 + 用M2.11多步predictor做beam-search滚动MPC（预写）

**先写后跑，2027-01-01。** M2.11多步predictor已验证：真实轨迹开环多步误差大降，但一步反事实泛化退化；JEPA辅助单步价值闭环仍21/21、seen再少6步。M2.10/M2.11仍只是“每步重算四候选、看一步V”，没有把未来多步序列真正展开。本轮做**短视野beam search / receding-horizon MPC**，不再只一步前瞻。

## A. 新训练：JEPA潜空间动作先验 `LatentActionPriorNet`（M2.12a）

- 目的：在展开预测未来潜状态时，需要有“动作先验”给分支打分；SkillGateNet只吃真实23维state，不能直接吃预测潜向量；因此训练一个小先验网络**只读冻结JEPA target潜向量16维→四动作logits**，用于在beam中评估未来动作。
- 数据：M2.9成功老师轨迹`m2_9_policy_bc_dataset.npz`：train targets0–7共653、val8–11共335；输入M2.5/M2.11**同一冻结target_encoder**给出的16维target潜向量（不更新encoder/target）；标签该老师四动作类别；沿用原train/val划分，不泄漏。
- 模型 `LatentActionPriorNet`：16→64→SiLU→64→SiLU→4；参数量计算16*64+64+64*64+64+64*4+4=**5,508**；CrossEntropyLoss；Adam1e-3/wd1e-4；batch64；120epochs×3seeds（与M2.5/M2.9 seed配对）；仅训练此小先验，不更新JEPA。新checkpoint`runs/m2_12_latent_action_seed{0,1,2}.pt`（本地ignored），结果`reports/m2_12_latent_action_results.json`，日志`logs/m2_12_latent_action_train.log`。
- 验证：val acc / macro recall / confusion；与M2.9基于23维的SkillGate 83.78% val acc并列报告；不要求超过它（这是给潜空间rollout用的先验，不是替代SkillGate）。
- 预写验收：仅要求训练完成、验证macro recall≥70%且不崩（若<70%则如实说先验太弱，beam结果受限于它）。不改验证门槛。

## B. 多步beam MPC（M2.12b，预写）

- 用冻结M2.11多步微调predictor（`--jepa-dir runs/m2_11_multistep_jepa`）展开真正的多步候选；每步四动作；深度 `H=3`（3个25物理步动作前瞻，约0.15s仿真）、beam宽度 `B=8`；动作先验：第一步用 **SkillGate真实state的log概率**（锚定当前策略），后续预测步用 `LatentActionPriorNet(logp(a|predicted latent z))`；价值用M2.10新价值头 `V(z_t)`；得分：
  `score(sequence) = logp_first(a1|real state) + Σ_{i=2..H} logp_latent(ai|z_{i-1}) + 1.0 × Σ_{t=1..H} V(z_t)`（γ=1，λ_v=1.0预写；所有z为predictor展开的潜向量，不使用真实未来状态）。
- beam按上述累计分剪枝，保留B；最终取最高分序列首动作；真MuJoCo执行25步→真实重读→重新beam规划；最多90决策；无手写运动阶段/无时钟/无暖启动。**这是true multi-step open-loop latent search + receding-horizon execution**，不是CEM（离散枚举/beam），不是RL，也不声称纯JEPA无先验。
- 正式验证：held-out目标8–11×3配对seed=**12次**；已见0–2×3=**9次**；结果`reports/m2_12_beam_mpc_heldout_results.json`、`...seen_results.json`，日志。记录：成功率、决策数、最终抬高、每步展开的候选序列数/选中序列动作串/首动作/best score/耗时；与M2.10/M2.11 one-step JEPA辅助及M2.9 SkillGate基线对照（held-out M2.9 12/12 mean26.75；M2.11 12/12 mean26.333；seen M2.9 9/9 mean27.111；M2.11 9/9 mean25.222）。
- **验收/诚实：** 不预设一定提升。若成功率保持21/21且决策数≤M2.11基线（heldout总316/seen总227），可称“多步搜索保持成功且少走步”；若降成功率/步数变差，如实报告这是多步beam的负结果并分析先验/价值/预测误差。不能拿M2.11多步误差下降当beam成功；不能称JEPA独立自主规划/通用/真机/CEM/RL。仍21次小样本状态、单方块、固定四技能。
- 附加诊断：记录深度H=3下每步最佳序列的预测V/累计分，与最终执行后的真实推进比较；用于判断值函数是否过早高估lift-ready。
