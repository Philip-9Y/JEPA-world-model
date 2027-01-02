# M2.46 报告：多布局九物体真 JEPA（反事实4动作分支）——未见布局D一步动作NMSE比persistence低约6–11倍；H=8微调后多步也赢persistence
**日期：** 2027-01-02
**代码：** `collect_m2_46_multilayout_counterfactual.py`、`train_m2_46_counterfactual_jepa.py`
**数据：** `m2_46_multilayout_counterfactual.npz`（12960条真实MuJoCo反事实转移；ignored）
**结果：** [m2_46_counterfactual_jepa_results.json](m2_46_counterfactual_jepa_results.json)、[数据集摘要](m2_46_multilayout_counterfactual_dataset.json)

## 1. 为什么补反事实分支（M2.45 pilot的教训）
- 只拿 `m2_41_multilayout_teacher.npz` 的教师单动作轨迹训 JEPA（M2.45 pilot，5ep smoke，不作正式成绩）：D 一步 action NMSE `.00722` vs persistence `.00072`，**动作预测还不如状态不变**——教师相邻状态太像、每个状态只出现一个动作，学不到动作差异。
- 因此新增 M2.46：在A/B/C教师状态上，每个状态真实执行4个候选技能（approach/descend/close/lift）各25步，采真实下一状态；D只用于测试。共 **12,960** 条：训练A/B/C **9,720**、未见D **3,240**；每动作训练2,430条均衡；teacher action占25%。
- 这是真 JEPA 五件套（multi-layout九物体版本）：online state encoder 127→256→**latent32** L2归一化；EMA target encoder momentum .996；动作条件 predictor（latent32+action5→256→32）；`normalized_mse(pred, target_next) + 0.1*variance_regularizer`；3 seeds×100 epoch；再只微调predictor 30 epoch做H=8多步；encoder/target冻结。
- 输入127维=9 cube+arm的qpos+qvel；输出动作5维控制目标；训练A/B/C，测试D完全未见摆法；**不是像素、不是规划、不是策略、不是真机**。

## 2. 一步测试：D分支上动作条件明显有效
| seed | 动作NMSE | persistence NMSE | 动作打乱 NMSE | 有效秩(32维) |
|---:|---:|---:|---:|---:|
| 0 | **.00212** | .01700 | .01932 | 18.0 |
| 1 | **.00180** | .01870 | .02059 | 19.2 |
| 2 | **.00278** | .01711 | .01954 | 20.2 |

- D 上 **action NMSE 约为 persistence 的 1/6–1/10、动作打乱后的 1/7–1/11** → predictor确实用了动作，不是忽略动作，也不是只背训练布局。
- 有效秩18–20/32，没有明显潜空间坍缩。
- **边界**：只看教师单一路径（D的teacher-action子集）时，action `.00135/.00116/.00198` vs persistence `.00114/.00115/.00119`，**并不比persistence好**——教师轨迹相邻状态太像，persistence基线很硬。M2.46的“动作条件有效”是在**4动作反事实分支**上测的；不能拿教师单路径来夸大。

## 3. H=8多步微调：D教师序列上h2–h8都赢persistence
| seed | h1 action / persist | h2 | h4 | h8 |
|---:|---|---|---|---|
| 0 | .00135 / .00206 | .00200 / .00343 | .00310 / .00590 | **.00492 / .01028** |
| 1 | .00108 / .00194 | .00162 / .00335 | .00250 / .00585 | **.00401 / .01015** |
| 2 | .00185 / .00174 | .00297 / .00323 | .00453 / .00577 | **.00696 / .01010** |

- 微调前（只用一步训练的predictor）h8 `.0153–.0184`，**比persistence `.0101–.0103`差**；微调后h8降到 `.0040–.0070`，h2–h8全部好于persistence；seed2的h1 `.00185`略差于`.00174`。
- 微调后一步分支略退化：action `.00262/.00215/.00307`（微调前 `.00212/.00180/.00278`）；保存了 `onestep` 和 `multistep` 两套checkpoint，可按任务选用。
- 检查点：`runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_onestep_seed{0,1,2}.pt`、`..._multistep_seed{0,1,2}.pt`。
- 这不是规划/闭环结果：尚未用M2.46做beam值函数/动作先验/策略，下一步可以试；M2.12仍是唯一JEPA闭环（21/21、486步）；M2.41 BC仍是当前最佳九物体学习策略（9/9）；M2.43/44 世界模型规划仍失败。

## 4. 对比M2.42与结论
- M2.42：普通监督MLP（state127+action5→Δstate127）；D一步状态归一MSE .0327–.0332 vs persistence .0994；严格说不是JEPA（没有online/EMA/target/潜空间）。
- M2.46：真JEPA（online+EMA+动作条件predictor+latent loss+H=8多步）在 **多布局九物体** 上成立；D一步潜空间NMSE .0018–.0028（persistence .017–.019；动作打乱 .019–.021）；多步H8 .0040–.0070。
- 结论：**多物体/多布局的JEPA表示与动作条件预测现在有了；但“用它规划并真实闭环成功”还没做，不能把M2.46当闭环成绩。**

## 5. 下一步
1. M2.47：用M2.46 latent predictor + 目标条件价值/BC先验，在A/B/C训、D零样本做beam/滚动时域规划；先和M2.41 BC 9/9对比；
2. 如果不能规划，先用M2.46做“预测展示/短horizon重排/不确定性过滤”，不要硬说接通；
3. 未来才扩到像素/六类/篮子；真机仍需schema/相机/安全。
