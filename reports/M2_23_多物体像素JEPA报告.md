# M2.23 报告：C1 多物体像素JEPA第一版失败——动作预测输给“状态不变”，unseen出现表征塌缩

> **2027-01-02 重要更正（M2.25b 发现）：** 本报告使用的RGB数据有渲染bug——逐spec创建`mujoco.Renderer`未close，spec1–5全黑/同图；因此本报告的“失败/塌缩”主要是坏数据导致，**结论作废，需在修复后的数据上重跑**。详见 `M2_25b_视觉分辨物体报告.md`。

**日期：** 2027-01-02
**方案：** [M2_23_多物体像素JEPA方案.md](M2_23_多物体像素JEPA方案.md)
**结果：** [m2_23_pixel_jepa_results.json](m2_23_pixel_jepa_results.json)
**代码：** `train_m2_23_pixel_jepa.py`；权重`runs/m2_23_pixel_jepa_seed{0,1,2}.pt`（ignored）。真实classic PowerShell窗口运行，数据已渲染本地`data/m2_23_pixel_multiobject.npz`（ignored）。

## 做了什么
- 按用户选C，停止人工物体描述符/随机化补丁，直接用真实MuJoCo RGB 64×64学习：
  - `VisualCNNER`：3×64×64→Conv16→Conv32→Conv32→FC128→latent16（L2归一化）
  - EMA target encoder：copy、stop-grad、每batch .99/.01
  - `VisualActionPredictor`：latent16+action5→64→64→16→L2
  - 损失 `normalized_mse(pred, target(next_img))` + 0.05×variance_regularizer(online z)
- 数据：六物体（不同尺寸/颜色/质量/摩擦），用真实相机渲染当前/下一图；共3584个转移：train2048（仅4个seen物体）、val_seen1024、val_unseen512（两个unseen物体只测试）；**不喂物体描述符/id**。25epochs×3seed；数据已缓存后训练约15.2s。

## 结果：未学会动作条件预测
| seed | seen action NMSE / persistence NMSE | unseen action NMSE / persistence NMSE |
|---:|---|---|
| 0 | .0046 / .0030 | .0002 / .0000 |
| 1 | .0031 / .0024 | .0002 / .0000 |
| 2 | .0033 / .0027 | .0003 / .0000 |

- **所有seed、seen与unseen均为 action NMSE > persistence NMSE**；`all_seeds_action_beats_persistence_seen=False`，`...unseen=False`。动作条件预测不如“假设下一张图编码=当前图编码”的笨基线。
- unseen persistence接近0、action约.0002–.0003：像素encoder在没见过的物体（颜色/尺寸域外）上塌缩/几乎输出相同表示。per-spec也可见：standard等seen物体还有.0124误差，unseen两个物体几乎0.0003/0.0000；不是模型物理好，而是表征退化。
- 结论：**C1像素JEPA第一版没有成功**；不能说已从视觉学出可泛化动作世界模型，更不是“不同场景可预测”。M2.12仍是当前正式最佳（21/21、486步）；M2.21固定7cm质量/摩擦/颜色物体条件一步预测仍是最有效的物体方向证据；M2.22尺寸泛化失败。

## 为什么失败/下一步（按C继续，不盲吹）
- 数据量太小（train2048 transitions、64×64）、单个普通CNN训练25epoch；图像相邻帧变化相对背景很小，action effect可能在像素差里很弱；纯像素潜预测容易学成“忽略动作/背景恒等”。
- 下一步C1b：
  1. **大幅加长训练**：更多状态/渲染更多帧、更大网络/更高分辨率（至少96/128）、更长epoch（100+）；使用多步rollout损失，防止一步恒等；
  2. **反塌缩**：更强的VICReg/方差协方差正则、EMA target、embedding std监控；检查unseen表示方差；
  3. **动作条件对比**：加入action-shuffled/ignore baseline训练，直接度量动作信息增量；若仍不赢，必须回退到“把物体属性从视觉估出来”的分阶段路线（C属性→条件动力学），不硬撑纯像素JEPA。
  4. 数据提升：随机相机位姿/光照/背景/清晰度，按物体/场景heldout；不要靠人工标签。
- 不再每步问用户，按C路线自动迭代长训练；只有真正阻塞/需要选方向才停。

## 实时/窗口
- 真实classic PowerShell窗口（标题`AGENT_LIVE_TRAIN - M2.23 multi-object pixel JEPA PowerShell`）已运行完成；用户从任务栏最大化。未再自动移动/恢复窗口；MuJoCo六物体窗口仍在任务栏。网页界面不再冒充真实PowerShell。
