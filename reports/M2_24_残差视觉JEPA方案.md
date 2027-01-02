# M2.24 方案：C1b 残差视觉JEPA小步（预写）

**2027-01-02。** M2.23像素JEPA失败：动作预测输给persistence、unseen表征塌缩。M2.24不一步到位，先做一个小改动：predictor不直接猜下一潜向量，而是预测**当前潜向量上的变化量**（`normalize(z + delta_net(z,a))`，最后一层零初始化→初始等价persistence）；加VICReg-lite（0.08方差+0.02协方差）、更长训练（120 epochs×3seed），沿用M2.23缓存的多物体RGB64数据（train4 seen物体2048转移，val seen1024/unseen512），不喂人工描述符/标签。

预写验收：每个seed在seen与unseen上 `action NMSE < persistence NMSE`；若仍不赢，则不能叫“学会动作条件预测”，说明不是训练时长问题，需要改架构/数据/任务。仍非闭环、非完整C世界模型；M2.12仍正式最佳486。
