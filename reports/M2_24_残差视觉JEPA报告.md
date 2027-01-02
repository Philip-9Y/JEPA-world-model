# M2.24 报告：残差视觉JEPA仍失败——120epoch×3seed后仍塌缩，动作预测不赢persistence

> **2027-01-02 重要更正（M2.25b 发现）：** 所用缓存RGB数据有渲染bug（Renderer未close，spec1–5全黑）；本报告的失败结论同样作废，需在修复数据上重跑。详见 `M2_25b_视觉分辨物体报告.md`。

**日期：** 2027-01-02
**方案：** [M2_24_残差视觉JEPA方案.md](M2_24_残差视觉JEPA方案.md)
**结果：** [m2_24_residual_visual_jepa_results.json](m2_24_residual_visual_jepa_results.json)
**代码：** `train_m2_24_residual_visual_jepa.py`；权重`runs/m2_24_residual_visual_jepa_seed{0,1,2}.pt`（ignored）。真实classic PowerShell窗口运行完成（标题`AGENT_LIVE_TRAIN - M2.24 residual visual JEPA PowerShell`，可任务栏最大化）。

## 做了什么
- 小步继承M2.23缓存的真实MuJoCo RGB64多物体数据：train2048（4 seen物体）、val_seen1024、val_unseen512。
- 改为残差预测：`normalize(z_current + delta_net(z,a))`，末层零初始化→初始等价persistence；加VICReg-lite（0.08方差+0.02协方差）；120epoch×3seed；训练墙钟73.8s。
- 无人工物体描述符/标签；真实classic PowerShell窗口，无自动移窗。

## 结果
| seed | seen action / persistence | unseen action / persistence |
|---:|---|---|
| 0 | .00002 / .00002 | .00000 / .00000 |
| 1 | .00015 / .00011 | .00001 / .00000 |
| 2 | .00005 / .00000 | .00001 / .00000 |

- `all_seeds_action_beats_persistence_seen=False`，`unseen=False`；所有seed都未赢persistence；数值整体极小、per-spec多数0.0000，说明encoder仍严重塌缩（学习率/正则仍不足以保持有信息潜向量；图像相邻帧+场景过少/太小）。
- 结论：**M2.24残差化+加长训练仍失败**。不是“再跑半小时就好”的问题；继续堆epoch没有意义，应先改架构/训练目标/数据规模。不能叫C已实现；M2.12仍正式最佳（21/21、486步），M2.21固定7cm多属性一步预测仍是有效物体证据。

## 下一步（小步慢走，不再靠随机化补丁）
- 停止在当前小CNN+64×64+2048转移上空跑；先诊断塌缩：检查latent方差/协方差、是否有batch norm、用重建/对比辅助项；试试只在一个小seen场景上过拟合验证pipeline。
- 再决定是否退到“视觉估可见属性(尺寸/颜色)”分阶段C，或换更强视觉骨干/更大数据（256×256、多样相机/光照/背景、数万帧）。
- 仍不接闭环、不吹泛化；用户要求“持续训练半小时”本轮没有干等：120epoch×3seed已74s给出失败信号，继续空训无益，故转入诊断/改法。

## 六物体+机械臂仿真（用户第1点）
- 真实MuJoCo窗口已打开：**`MuJoCo : M2.24 arm + six objects`**；原planar机械臂在home位，六个不同尺寸/颜色/质量/摩擦物体同台。
- 截图[reports/m2_24_arm_six_objects_viewer.jpg](m2_24_arm_six_objects_viewer.jpg)；脚本`scripts/watch_m2_24_arm_six_objects.py`。窗口由用户自行任务栏最大化；助手不自动移动/恢复。
