# M2.26 报告：修复数据后动作后果JEPA——25ep直接预测6/7seed胜persistence，但不稳；加长/残差失败

**日期：** 2027-01-02
**方案：** [M2_26_修复数据后动作后果JEPA方案.md](M2_26_修复数据后动作后果JEPA方案.md)
**结果：** [m2_26_direct_pixel_jepa_results.json](m2_26_direct_pixel_jepa_results.json)、[seeds3-6](m2_26_direct_pixel_jepa_results_seeds3_6.json)、[120ep直接](m2_26b_direct_long_results.json)、[120ep残差](m2_26_residual_visual_jepa_results.json)
**代码：** `train_m2_23_pixel_jepa.py`（直接预测）/`train_m2_24_residual_visual_jepa.py`（残差）在修复后RGB64数据上重跑；新权重`runs/m2_26*`（ignored）。

## 先修正了什么
M2.25b发现旧RGB数据渲染bug（Renderer未close导致spec1-5全黑）；修复并重渲染后，本报告所有训练使用**正常图像**（unique图185/185/185/186/62/61）。M2.23/24原负结果作废。

## 验收：预写“3seed、seen和unseen都action<persistence”
- **残差视觉JEPA 120ep×3seed：0/3 seed过**（seen输：.02643/.02618、.05311/.04889、.03910/.03909；unseen也输/平）。
- **直接像素JEPA 25ep×3seed：2/3 seed过**（seed0、2胜；seed1输），预写门槛未过。
- **补跑到seed3-6（探索性，不改原门槛）：4/4都胜**；合并7seed：**6/7 seed在seen与unseen都胜persistence**（唯一失败seed1：seen .06379/.06180，unseen .06052/.05924）。
- **直接像素JEPA 120ep×3seed：2/3 seed过**（seed0、2胜；seed1仍输 .09076/.08768）；加长后整体NMSE更大（EMA target漂移），没解决不稳定。

| 设定 | 通过seed（seen且unseen都胜） | 结论 |
|---|---|---|
| 残差 120ep | 0/3 | 无稳定优势 |
| 直接 25ep | **2/3（补seed3–6全胜→6/7）** | 弱正信号，动作信息可用但不稳 |
| 直接 120ep | 2/3（seed1仍输） | 加长不稳，EMA漂移 |

- 预写 `all_seeds_action_beats_persistence_seen/unseen` 在直接25ep为 **False/False**；扩展7seed 6/7属事后探索，不改预写结论。
- 大白话：修掉数据bug后，像素模型**终于不再塌缩**；直接预测在多数seed上“猜下一步”比“保持当前”略好约1–4%，说明动作信息有一点被用上；但仍有seed完全学不到，优势很小，残差写法无用。**不能叫“动作后果世界模型已学会”**，更不能接闭环/说不同场景泛化。

## 下一步（继续小步）
1. 动作条件不稳：改动作对比/差分损失（同状态不同动作，预测差要与真实差对齐）、冻结/慢更新target避免漂移、加数据/降低一步预测难度；先做到seed稳定全过。
2. 再走**动作-观测历史推质量/摩擦**：需时序数据，非单帧。
3. 尺寸连续读数/新物体泛化/闭环仍未做；M2.12仍正式最佳486；M2.21固定7cm多属性一步仍有效。
4. 不碰大目标（直立/六轴/真机）；不拿这次弱正信号夸大。
