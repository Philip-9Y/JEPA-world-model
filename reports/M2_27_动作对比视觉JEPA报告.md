# M2.27 报告：动作对比让动作“可区分”了（选择准确率0.38–0.59 vs 瞎猜0.25），但绝对预测误差仍不稳——预写门槛未过

**日期：** 2027-01-02
**方案：** [M2_27_动作对比视觉JEPA方案.md](M2_27_动作对比视觉JEPA方案.md)
**结果：** [3seed](m2_27_contrastive_pixel_jepa_results.json)、[补seed3-6](m2_27_contrastive_pixel_jepa_results_seeds3_6.json)
**代码：** `train_m2_27_contrastive_pixel_jepa.py`；权重`runs/m2_27_contrastive_pixel_jepa_seed*.pt`（ignored）；真实classic PowerShell M2.27窗口完成运行。

## 做了什么
- 修复后RGB64数据，按“同一当前图+4个候选动作”分组：有效832组（train474/val_seen240/val_unseen118；丢弃少量同图合并或不足4动作的组）。
- 模型：直接视觉JEPA（CNN→16维；动作条件predictor）；损失=normalized_mse(pred,target_next)+**0.5×动作InfoNCE**（pred对应action的next应比其它3个next更近；scale10）+0.05方差+0.01协方差；EMA target放慢到**.996**；batch32组；60epoch×3seed；3seed训练墙钟18.2s；补seed3–6墙钟28.3s。仍4个seen物体训练、2个unseen物体只评估；不喂物体标签/属性。

## 结果
**预写门槛（3seed、seen+unseen都 action NMSE < persistence）：未过（only 1/3）。**

| seed | seen action/persist NMSE | seen 动作选择准确率 | unseen action/persist NMSE | unseen 动作选择准确率 |
|---:|---|---:|---|---:|
| 0 | **.03473/.04779** | .46 | **.03530/.04923** | .47 |
| 1 | .03929/.03571 | .50 | .03925/.03613 | .48 |
| 2 | .03497/.03156 | .51 | .03595/.03177 | .50 |

- 3seed：只有seed0在MSE上同时赢seen/unseen；但**动作选择准确率（4个动作中选对真实下一步）全部约0.46–0.51，远高于瞎猜0.25**。
- 补跑seed3–6：MSE上seed3/5赢、seed4/6输（合并7seed→3/7）；**动作选择准确率7/7均>0.25，范围0.38–0.59**（seed3 .59/.55，seed4 .38/.38，seed5 .47/.44，seed6 .56/.55）。
- 结论：**动作对比损失确实让潜向量“分得清不同动作的后果”**（选择准确率全高于随机，包括unseen物体）；**但绝对误差还没压过persistence**，4/7seed的MSE仍更差。说明模型学到了动作方向的区分信息，但预测的“幅度/标定”还不够准——不能叫“动作后果世界模型已学会”。预写门槛严格未过，事后补seed不改门槛。
- 仍非闭环/非隐藏质量摩擦/非新物体泛化；M2.12仍486最佳；M2.21固定7cm多属性一步仍有效。

## 下一步（小步）
1. **修标定/绝对误差**：动作选择已高于随机，但MSE不稳；试解耦“方向/幅度”（如cosine+尺度校准、标准化target、同时优化persistence残差方向），或直接使用动作对比选择+后续价值/规划评估——先把动作条件表示用起来，同时把绝对误差调稳。
2. 做**动作-观测历史→质量/摩擦**：下一步小步，需序列数据/历史编码器。
3. 仍不接闭环/不吹完整C；尺寸/新物体泛化未做。
