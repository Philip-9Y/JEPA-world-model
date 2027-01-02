# M2.39 报告：连续控制补救——goal-skip从0/9到2/9，DAgger只1/9；连续5维控制仍不稳，M2.37技能策略仍最佳
**日期：** 2027-01-02
**目标：** 修复M2.38连续5维控制首帧q1/q2偏差、0/9闭环。
**代码：** `train_m2_39_goal_skip_policy.py`、`train_m2_39_dagger.py`
**结果：** [goal-skip seed0](m2_39_goal_skip_seed0.json)、[DAgger seed0](m2_39_dagger_results.json)

## 1. 尝试A：goal direct skip（目标embedding直接线性出动作）+ GRU修正
- M2.38网络只能靠GRU把goal one-hot变成q1/q2，首帧误差大；M2.39加 `goal_head: goal one-hot→5D action` 直接skip，GRU只学phase修正；仍是学出来的，不手写IK。
- 300ep seed0：离线MSE .0308（raw .000816），真实同场景九目标闭环 **2/9**（target1 63.7mm、target2 85.5mm），其余7个卡住。比M2.38 0/9好，但远远不够。
- 结论：goal skip部分缓解首帧映射，但连续5维的控制细节/phase仍学不稳。

## 2. 尝试B：DAgger（seed0，2轮）
- 用当前goal-skip连续策略自己跑同场景9目标，访问到的状态由**M2.37强技能策略**（状态反馈专家，3seed9/9）给技能标签，再转换成手写执行器动作；把on-policy visited states与原9条示教聚合，重训300ep/轮；共2轮。
- 结果：round0闭环 **1/9**（target2 87.0mm）；round1 **1/9**（target2 81.3mm，target0 gain2.3mm没成）。比goal-skip seed0的2/9还差；MSE升到.066/.087。
- 说明这版DAgger标签/数据没有帮连续策略恢复；可能专家skill policy的隐藏状态与连续策略访问状态错位、或手写动作标签状态分布冲突。不能宣称连续控制修好了。

## 3. 目前结论
- **M2.37的“状态127+goal→4技能”GRU策略仍是当前最佳学习策略**：3seed同场景闭环均9/9；低层IK/close/技能执行器手写、goal给定。
- M2.38连续5维：3seed 0/9；M2.39 goal-skip seed0 2/9；DAgger seed0 1/9——**连续端到端控制在当前9条示教+小样本下未成立**。
- M2.12仍是正式最佳状态JEPA+beam闭环（21/21,486步）。
- 未自动弹窗；本轮后台训练，无新仿真窗口。

## 4. 下一步（不再硬堆连续回归）
1. 暂保留M2.37技能策略为控制主干；先做**目标选择自主化/新摆放泛化**（价值更直接），或
2. 给连续策略**更多/更稳的训练数据**（示教加扰动、DAgger标签改为按时间对齐教师动作、或加大网络/分阶段课程）；如果仍不行，不把连续端到端当短期目标。
3. 仍不吹完整自主/真机/视觉终局。
