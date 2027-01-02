# M2.26 方案：在修复后的RGB数据上重跑动作后果表示（预写）

**2027-01-02。** M2.25b发现M2.23/24 RGB数据因Renderer未close导致spec1-5黑图，旧负结果作废。修复后重渲染64×64数据：train2048（4个seen物体，各128状态×4动作）、val_seen1024、val_unseen512；图像均正常。M2.26只做下一小步：**动作后果表示**——复用M2.24残差视觉JEPA设置（`normalize(z+delta_net(z,a))`，初始=persistence；VICReg-lite；120epoch×3seed）在**修复数据**上重跑。不预测质量/摩擦、不接闭环、不称完整世界模型。

预写验收：每个seed在seen和unseen上 `action NMSE < persistence NMSE`；若过，才算“修复数据后初步学会动作条件潜预测”，再进历史隐变量/闭环；若仍不过，如实报并查表征。新权重`runs/m2_26_residual_visual_jepa_seed*.pt`、结果`reports/m2_26_residual_visual_jepa_results.json`；不覆盖旧M2.24作废产物。真实classic PowerShell窗口呈现，窗口最小化用户自理。
