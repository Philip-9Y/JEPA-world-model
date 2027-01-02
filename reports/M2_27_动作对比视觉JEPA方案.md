# M2.27 方案：动作对比/差分视觉JEPA——小步稳动作条件（预写）

**2027-01-02。** M2.26修复数据后直接像素JEPA 25ep 6/7seed胜persistence，但优势小且加长/单seed不稳；残差0/3。M2.27不改数据，只做小步损失/目标修改，专门让动作信息更稳地进入预测：

- **数据**：修复后的M2.23 RGB64（train2048/val_seen1024/val_unseen512）；按“同一当前图像+4个候选动作”分组（每组4条真实转移；同状态4动作）。仍是4个seen物体训练、2个unseen物体只评估；不喂物体标签/属性给世界模型（只用视觉+动作）。
- **模型**：同直接像素JEPA（VisualCNNER→16维、VisualActionPredictor），EMA target，`normalized_mse(pred,target_next)` + **动作对比 InfoNCE**（pred_i与4个tgt_j余弦矩阵；正确动作标签0..3；温度尺度10）+ 0.05方差/0.01协方差正则（防塌缩）。EMA decay从.99放慢到**.996**。batch=32组(128转移)、Adam lr8e-4、60epoch×3seed。
- **预写验收**：每个seed在seen和unseen上 `action NMSE < persistence NMSE`（比M2.26 25ep更稳），同时报告动作检索准确率（选对的下一步）与逐物体指标；若仍不稳/不过，如实报，并继续考虑加数据/改目标。不接闭环/不称完整C世界模型；不预测质量/摩擦。真实classic PowerShell窗口呈现，窗口最小化用户自理。
