# M2.23 方案：C1 多物体像素 JEPA 第一版（预写）

**2027-01-02。** 按用户选定C路线，停止人工物体描述符与质量/摩擦/尺寸随机化补丁，开始从**真实MuJoCo RGB画面**学习动作条件潜空间世界模型。本步只验证最核心的一点：像素编码器+动作条件predictor+EMA target+潜空间损失，是否比“什么动作都不考虑/状态不变”的笨基线更会预测下一步潜状态；同时留出两个未见物体测试。

- 数据：M2.22六物体（不同尺寸/颜色/质量/摩擦）真实MuJoCo转移子集；从`data/m2_22_size_variants.npz`取每未见/已见物体的状态-动作-next_state，使用真实相机渲染64×64 RGB（当前图、下一图）。训练：4个seen物体，每物体128状态×4动作=2048转移；测试：seen物体每128状态×4 + unseen两个物体各64状态×4。训练/测试按源episode split与物体（unseen不训练）双隔离；不人工喂尺寸/质量/摩擦/颜色/物体id。
- 模型：`VisualCNNER` 3×64×64→Conv16→Conv32→Conv32→FC128→latent16（L2归一化，mean-pool 8×8）；EMA target encoder（copy、stop-grad、每batch .99/.01）；`VisualActionPredictor`: latent16+action5→64→64→16→L2；loss=`normalized_mse(pred, target(next_img))`+0.05×variance_regularizer(online z)。Adam lr1e-3/wd1e-4, batch64, 3seeds, 25epochs（可加长）；新权重`runs/m2_23_pixel_jepa_seed*.pt`（ignored），结果`reports/m2_23_pixel_jepa_results.json`，日志`logs/live_demo_gentle_train.log`。
- 评估：在**seen四物体**与**unseen两物体**的测试转移上报告 `action NMSE` vs `persistence NMSE`（target encoder current image vs next image）以及逐物体；如果 action 不能赢 persistence，就如实报“像素JEPA仍未学会动作条件预测”，不能称C已实现。若有用，再做动作条件消融/EMA消融与下一步闭环；仍不把一步预测说成抓取成功。
- 用户要求：真实PowerShell窗口训练，窗口最小化由用户处理；助手不自动移动/恢复。训练可以加长，不再每步问意见。
