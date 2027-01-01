# M2.11 实验方案：多步rollout微调 state JEPA predictor（冻结encoder/target），再检验JEPA辅助闭环

**先写后跑，2027-01-01。** M2.10首次把M2.5的**一步**动作条件潜预测 + 新价值头接进当前闭环：21/21成功，JEPA改变3/549决策都更省步。但它每步只预测一个25步动作后的下一潜；没有真正多步预测训练/规划。本轮要训练：让同一个动作条件predictor在连续动作下能保持潜向量预测，不自回归马上飘。

**开跑前修正记录：** 原计划写“用M2.9 BC数据集连续分段轨迹”。实查`m2_9_policy_bc_dataset.npz`的`actions`是0..3类别id，没有实际5维舵机目标，不能喂predictor；因此正式训练改用**M2.2真实示范轨迹**`m2_2_trajectories.npz`的`obs(64,91,23)`与`actions(64,90,5)`真实5维动作，train48/val16 episode seeds严格隔离。其余模型冻结/损失/超参/验收门槛未改。

## 数据与训练（M2.11a，新模型权重）

- 冻结M2.5 seed0/1/2的`online encoder`与`target encoder`；复制其predictor为新checkpoint的初始化，只微调predictor权重。状态/动作normalization、latent16/hidden128同原。
- 轨迹数据：M2.9已采真实老师成功轨迹 `m2_9_policy_bc_dataset.npz`，用teacher_seed/target_seed连续分段为episodes；按原target位置划分：train targets0–7（成功老师轨迹653状态），val targets8–11（335状态）。每个起点t、horizon h∈{2,3,5,8}（受episode剩余长度限制），沿真实老师动作序列连续调用predictor：z0=online_encoder(s_t)，z_{j+1}=predictor(z_j, action_{t+j})，比较最终z_h与target_encoder(s_{t+h})的normalized latent MSE；并加中间每步损失（同一 rollout的预测 vs target encoder实际未来状态）以稳定多步。
- 同时保留一步反事实训练重放：从M2.5 `m2_5_counterfactual_transitions.npz` train17,280状态取 `z=online_encoder(s)` + action5 → 预测target_encoder(next)的一步loss，防止只适应老师轨迹而忘掉反事实动作。损失 = one-step branch loss + λ_traj × 多步rollout平均loss；λ_traj=1.0预写。
- 3seeds同原M2.5配对；Adam lr=1e-4（微调用小lr）、weight_decay1e-4；**30 epochs**；每epoch先做一步branch batches，再做所有轨迹多步windows batch（全部windows batch128）；outputs `runs/m2_11_multistep_jepa/m2_5_counterfactual_state_jepa_seed{0,1,2}.pt`（新目录，不覆盖旧），save同key格式+source_seed/step info；结果`reports/m2_11_multistep_results.json`；日志`logs/m2_11_multistep_train.log`。
- 验证指标：
  1. held-out反事实5,760一步action NMSE，对比原M2.5、persistence/ignore（不能明显退步；预写验收：mean action NMSE≤原.000347×1.5 或至少仍优于persistence/ignore；如实报告）。
  2. held-out成功轨迹val targets8–11上的open-loop多步rollout normalized latent MSE for horizons1/2/3/5/8，比较**原M2.5 predictor**（zero-step初始化）vs**微调后predictor**，同起点、同actions、同target；报告均值/各seed/有效窗口数。**验收：k=2/3/5/8中多数horizon误差比原 predictor低，且k=1不能明显退化；若没做到如实报负结果。**

## 闭环检验（M2.11b，预写）

- 使用微调后的predictor目录（encoder/target与M2.5相同冻结）与M2.10已经训练的`JepaGoalValueNet`（基于同一目标空间）；规划规则与M2.10完全相同：每25物理步 SkillGate先验logπ +1.0×V(predictor(z_online,四候选动作)) → argmax→真MuJoCo执行→重读；无时钟/无暖启动/无手写阶段。
- 正式检验：held-out目标8–11×3seed=12次；已见0–2×3=9次；结果 `reports/m2_11_multistep_jepa_heldout_results.json`、`...seen_results.json`；日志；与M2.10一步baseline（12/12总决策316、JEPA改1；9/9总决策233、JEPA改2）对照。记录成功率、总决策、JEPA改判次数（改判不保证是改进）。
- **边界：** 这是多步**预测器训练**的检验，不是已实现CEM/MPC长期规划器；闭环仍单步价值+SkillGate先验。若规划未改善，只报告多步预测是否改善；不能拿12/12/9/9自动说JEPA自主规划。仍状态/一个方块/小样本/无真机/像素。
