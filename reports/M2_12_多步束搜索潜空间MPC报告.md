# M2.12 报告：潜空间动作先验 + M2.11多步predictor做beam-search滚动MPC——21/21成功，held-out总步数311、seen大幅降到175步

**日期：** 2027-01-01
**方案：** [M2_12_多步束搜索潜空间MPC方案.md](M2_12_多步束搜索潜空间MPC方案.md)
**先验训练JSON：** [m2_12_latent_action_results.json](m2_12_latent_action_results.json)
**beam MPC held-out：** [m2_12_beam_mpc_heldout_results.json](m2_12_beam_mpc_heldout_results.json)
**beam MPC seen：** [m2_12_beam_mpc_seen_results.json](m2_12_beam_mpc_seen_results.json)
**日志：** `logs/m2_12_latent_action_train.log`、`logs/m2_12_beam_mpc_heldout.log`、`logs/m2_12_beam_mpc_seen.log`
**代码：** `train_m2_12_latent_action.py`、`plan_m2_12_beam_mpc.py`、`test_m2_12_beam_mpc.py`；真实控制台脚本`scripts/agent_live_m2_12_beam_mpc.ps1`
**目录指南：** 新增根目录 [目录指南.md](../目录指南.md)，实时更新当前里程碑/文件位置。

## 1. 训练：JEPA潜向量动作先验（M2.12a，新小模型）

- 目的：M2.10/M2.11的一步规划在预测未来潜状态时，缺少“未来动作先验”；SkillGateNet只读真实23维state，不能直接读预测潜向量。本轮新训练 `LatentActionPriorNet` 16→64→SiLU→64→SiLU→4，**5,508参数**，只读冻结JEPA `target_encoder`潜向量，预测M2.9老师四动作（供beam future分支打分），不替代真实state的SkillGate。
- 数据：M2.9成功老师轨迹 train targets0–7=653 / val8–11=335；标签四动作类别；input target latent16；CrossEntropy；Adam1e-3/wd1e-4,batch64,120epochs×3seed（与M2.5/M2.9 seed配对）；JEPA encoder/target全冻结；总墙钟7.88s。新checkpoint本地ignored`runs/m2_12_latent_action_seed{0,1,2}.pt`，不覆盖旧权重。
- 验证：val acc seed0/1/2=78.51%/82.99%/82.39%，均值**81.29%**；macro recall=78.71%/83.05%/83.68%，均值**81.81%**；四类召回明细JSON；≥70%预写验收通过。注意：这是**潜向量动作先验**，指标不能替代SkillGate(23维)83.78%，不是策略总体或世界模型成功。

## 2. 真正的多步beam搜索/滚动MPC（M2.12b）

规则（预写H=3、B=8、λv=1.0）：
- 当前真实state→SkillGate给出第一步四动作log概率（真实state先验）；JEPA online encoder→当前潜z。
- Beam展开未来 **H=3** 个离散动作（每个动作真实执行25物理步，预测约0.15s未来），动作条件用 **M2.11多步微调predictor**；以后动作先验由`LatentActionPriorNet(预测latent)`打分；价值头是M2.10 `JepaGoalValueNet`给每个展开潜向量的V。
- 累计得分 `score=第一步SkillGate logp + Σ后续LatentPrior logp +1.0×Σ_{t=1..3} V(z_t)`；按分保留top8 beam。取最优序列首动作；真MuJoCo执行25步→**真实state重读→重新规划beam**；最多90决策，无手写阶段/时钟/暖启动。
- 这是**真多步潜空间beam search + receding-horizon MPC**，首步锚定SkillGate先验、未来用潜动作先验、价值头辅助；不是CEM、不是RL、不是“纯JEPA无先验”。实际执行仅真MuJoCo，预测V只用于选动作不当成功。

## 3. 真MuJoCo结果（21/21，总步数大幅降低）

| 方案 | held-out目标8–11×3 | seen目标0–2×3 | 总步数 |
|---|---|---|---:|
| M2.9 SkillGate BC（无JEPA） | 12/12 mean26.75，321 | 9/9 mean27.111，244 | 565 |
| M2.10 一步JEPA辅助 | 12/12 mean26.333，316；改1/316 | 9/9 mean25.889，233；改2/233 | 549 |
| M2.11 多步微调predictor一步辅助 | 12/12 mean26.333，316；改1/316 | 9/9 mean25.222，227；改3/227 | 543 |
| **M2.12 beam MPC H3 B8** | **12/12 mean25.917，311；相对SkillGate改4/311** | **9/9 mean19.444，175；改11/175** | **486** |

- **合计21/21成功**；全部真实8对接触；held-out最终平均抬高6.326cm（M2.11 6.337），seen5.552cm（M2.11 6.142），都≥5cm，成功率保持100%（上限）。
- 总决策 **486**：比M2.11 543少 **57步（约10.5%）**；比M2.9 565少 **79步（约14.0%）**；相对M2.10 549少63（11.5%）。
- held-out每局：seed0 t8 24/t9 19/t10 30/t11 30；seed1 24/23/23/30；seed2 24/24/30/30。seen每局：seed0 13/18/18；seed1 15/24/27；seed2 15/18/27（对比M2.11 seen:21/29/27/21/24/33/21/24/27，最多省13步）。
- 多步搜索相对当前SkillGate首步改判：held-out **4/311(1.29%)**，seen **11/175(6.29%)**；共改15/486(3.09%)；均成功。说明多步预测+价值实际在较多步改变当前动作并显著加快已见场景；不是只满足于一步V改3步。
- 展开量：总25272个动作节点（每决策 H3: 若分支不满B为4+16+32=52；较短局更少；总耗时 heldout3.34s、seen1.92s，含真实MuJoCo+每步52前向）。每步平均约? 见JSON逐trace（每个trace有best_sequence/best_terminal_v/best_score/choice）；可为规划时延分析。
- 为什么seen提升大？多步搜索通过看未来三步，把后续可能的lift/descend提前选择（如初始几步少hover、多descend/close/lift），减少teacher动作等待；最终gain仍达标但更接近阈值（seen5.552cm比6.142低），这是更快但余量较小的权衡，不能只看步数忽略最终高度余量。heldout步数只小幅改善6/321（1.9%），不能说过拟合或普遍大幅提升；21小样本。

## 4. 诚实边界与判定

- **本次正结果：** 真正多步open-loop latent search + 真MuJoCo receding-horizon执行已实现并成功21/21；总步数486，较M2.11少57、较M2.9少79；JEPA/价值/潜先验实际改变15个首动作且全成功。M2.11多步误差进步这次终于用于真实多步决策（不像之前仅一步）。
- **不能吹：** 不是CEM（离散beam枚举）、不是长期RL/return、不是无先验纯JEPA（首步SkillGate、未来latent prior），还是简化状态/一个方块/四固定技能/21次小样本；无RGB/多物体/扰动/真机。成功率不是“提高到100%”，基线已是21/21；提升主要是步数（更快），seen最终抬高余量更小；heldout改善小。价值头来自M2.8标签/M2.10训练、潜动作先验来自M2.9老师；世界模型仍受这些监督影响。M2.11一步反事实泛化退化问题未解决（本轮不是重训predictor）。
- 实时：可见PowerShellM2.12控制台启动（PID记录在`logs/agent_live_console.pid`），本机8765查看器本次启动返回404（旧任务/端口问题），未以任何错误画面当证据；数值/逐decision trace/日志/JSON完整，后续恢复查看器。

## 5. 下一步

- 把H/B/λv与先验依赖做消融（仅SkillGate、仅JEPA多步、无潜先验、H1/2/3/5），并扩更多未见目标/扰动；针对seen增益大/heldout小检查是否场景偏差。
- 继续修正M2.11一步泛化退化（混合loss/更多动作轨迹）；用多步预测做CEM/连续动作候选；多场景RGB/真机仍未开始。打包/一键脚本按用户要求继续待模型阶段确认。
