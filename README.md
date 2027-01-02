# 世界模型 JEPA-Grasp（产品显示名：RuthlessGrasp）

> **桌面/窗口改名（2027-01-02）：** 实时交互软件窗口与桌面快捷方式 **`RuthlessGrasp`**；训练软件 **`RuthlessGrasp 训练`**（窗口标题 `RuthlessGrasp 模型训练软件`）。内部项目/仓库/包仍为 JEPA-Grasp / experiments.studio；不影响实验权重和报告链接。

**RuthlessGrasp（仓库名 JEPA-Grasp）** 是一个从零起步、以 MuJoCo 仿真闭环为先的机械臂世界模型抓取项目：用 JEPA 潜空间预测动作后果，再用 beam/value/DAgger 策略在环决策。当前平面臂九物体在 A–E 五布局 × 3 seed 达到 **135/135**：默认 **M2.54 去BC 135/135、均59.62步**，最快 **M2.49 BC top2 135/135、均57.64步**；M2.12 单方块 **21/21、486步**。项目包含 **实时交互软件 RuthlessGrasp** 与 **模型训练软件 RuthlessGrasp 训练**（训练演示曲线与正式M2.46/M2.54结果分开标注）；**M3.0a 简化直立4自由度臂模型已建**（脚本IK 45/45，未训练）。边界：同尺寸九物体/五套布局/状态输入，非无监督纯JEPA；六类随机视觉、分篮、直立臂训练与真机尚未做。

> **当前状态（2027-01-02 晚，最新）：** 平面臂九物体已到平台：**M2.54（去BC DAgger，规划不加载BC）A–E×3seed 135/135、均59.62步**；**M2.49（BC top2）仍最快135/135、57.64步**；M2.55再加一轮DAgger无提升（60.04），已冻结。M2.12单方块21/21、486步仍为正式最佳；M2.50实时节拍（M2.49控制器）缓存Renderer后19.82fps。**M2.54已接入studio新默认**（M2.53/M2.49保留可选）；M2.51/M2.52去BC负结果（0/27、5/27）。**M3.0a简化直立4自由度臂MJCF已建模**（A–E五布局脚本IK抓取45/45、抬升81.6–108.3mm、8接触；**仅机械/IK验证，尚未训练**，见[M3.0a报告](reports/M3_0_简化直立机械臂建模报告.md)）；九物体入篮/六类视觉/真机尚未做。完整现状与下一步：[当前项目状态总览_2027-01-02](reports/当前项目状态总览_2027-01-02.md) · **收尾交接：**[项目收尾与交接_2027-01-02](reports/项目收尾与交接_2027-01-02.md)。

GitHub 仓库：<https://github.com/Philip-9Y/JEPA-world-model>

> **最新权威状态（2027-01-02 晚）：** [当前项目状态总览_2027-01-02](reports/当前项目状态总览_2027-01-02.md)（含M2.54/M2.55、最佳成绩、边界、当下做什么/为什么）。

> **2027-01-01 完整项目总盘点（历史快照；最新看上面的总览）：** [reports/项目完整总盘点_2027-01-01.md](reports/项目完整总盘点_2027-01-01.md) · **大白话版（面向只会Python的小白）：** [reports/项目完整总盘点_大白话版_2027-01-01.md](reports/项目完整总盘点_大白话版_2027-01-01.md)

## 两大板块（从这里进）

| 板块 | 文件夹 | 用途 |
|---|---|---|
| **模型训练** | [模型训练/README.md](模型训练/README.md) | 训练软件 + 原版PowerShell训练监控 + M2.54/M2.49/M2.53原生MuJoCo仿真 + M3.0a直立臂预览；启动器 `.lnk/.bat` 都在文件夹里 |
| **实时交互** | [实时交互/README.md](实时交互/README.md) | 默认 **M2.54 去BC最佳九物体真JEPA**；可选M2.53/M2.49/M2.12/随机1物体规则MVP；训练监督；项目进程；M3.0a直立臂预览 |
| **完整指南** | [reports/模型训练与实时交互指南.md](reports/模型训练与实时交互指南.md) | 两板块怎么用、怎么联动、当前九物体抓取/入篮到哪一步、边界 |

> 代码共享 `experiments/studio/`；桌面快捷方式为 **`RuthlessGrasp`** / **`RuthlessGrasp 训练`**（窗口显示 RuthlessGrasp）；项目、仓库、Python包名/目录仍为 JEPA-Grasp / experiments.studio（内部名不改，历史报告保留旧称）。训练时在主软件“模型训练”页可一键打开三件套：训练软件 + 原版PowerShell训练台 + M2.54原生MuJoCo仿真，并可单独打开M3.0a直立臂预览；训练/研究写出的 metrics 与 `执行日志.md` 会自动驱动主软件更新（1s/2s）。

## 实时交互软件 + 模型训练软件（2027-01-02，`experiments/studio/`）

桌面快捷方式（已创建/修复）：**`RuthlessGrasp 实时交互软件`** 与 **`RuthlessGrasp 模型训练软件`**。旧快捷方式图标没变的原因：图标路径含中文/空格且被 Explorer 缓存；现把 icon 复制到 `%LOCALAPPDATA%\JepaGrasp\jepa_grasp.ico`（ASCII路径），`SHGetFileInfo` 实测两快捷方式都显示深蓝底机械臂图标。重装后运行 `scripts/create_studio_shortcut.ps1` 重建。图标源 `assets/jepa_grasp_icon.ico`（`scripts/make_jepa_icon.py`）。

- **实时交互软件**：`.\.venv\Scripts\python.exe -m experiments.studio.app`
  - 左侧三页：**实时控制 / 训练监督 / 项目进程**；旧网页的 M0→M2.12 里程碑已做成原生“项目进程”板（27项、可筛选、打开对应网页；底部按编号实时执行日志；2秒自动刷新，可一键重新导出）。
  - 五种实时模式（界面带真标签）：
    1. **[真JEPA·九物体·去BC最佳] M2.54 DAgger GRU**（最新，默认）：九物体127维状态→M2.46 encoder/predictor→M2.54 DAgger GRU（M2.49专家蒸馏，隐状态跨步，给首步top2候选/先验）→M2.47先验+readiness价值→H3/B8 beam→真实MuJoCo；**规划器不加载M2.41 BC**（训练用M2.49专家标签）；A–E×3seed 135/135、均59.62步；布局/目标/seed可选；无视觉/无篮。
    2. **[真JEPA·九物体·去BC旧] M2.53 DAgger GRU**（可选）：九物体127维状态→M2.46 encoder/predictor→M2.53 DAgger GRU（隐状态跨步，给首步top2候选/先验）→M2.47先验+readiness价值→H3/B8 beam→真实MuJoCo；**规划器不加载M2.41 BC**（训练用BC专家标签）；A–E×3seed 135/135、均61.81步；布局/目标/seed可选；无视觉/无篮。
    3. **[真JEPA·九物体·BC top2] M2.49 信任域规划**：九物体127维状态→M2.46 encoder/predictor→M2.41 BC top-2候选→M2.47先验+readiness价值→H3/B8 beam→真实MuJoCo；布局A–E可选、目标0–8、模型seed0–2；135/135；每步重新规划；同尺寸九物体，无视觉/无篮。
    4. **[真JEPA·单方块] M2.12 在线beam证据舱**：单方块状态23→z16→M2.11 predictor→M2.10价值/先验；21/21、486步。
    5. **[视觉+规则·非JEPA] 随机1物体→入篮MVP**：M2.25b视觉分类+规则IK/阶段抓取+手写放三色篮位；单物体、固定六类预设，颜色随类别，姿态对齐。
  - 界面优化：DPI感知；微软雅黑UI/等宽字体；窗口约1880×1170；实时画面 **896×672**（持久MuJoCo Renderer，实测约2ms/帧；旧版每帧重建Renderer约70ms）；状态/候选/耗时/显存原地刷新。
  - 支持：文字/结构化指令→GoalSpec；随机seed；开始/暂停/继续/终止/强制重规划；改篮/速度；手动接管点动；连续N次；规则vs随机；导出JSON；录GIF；加载训练产出的 latest/best 视觉模型；逐决策 z16/候选/beam/终值/plan_ms/显存/gain/contacts。
- **模型训练软件**：`.\.venv\Scripts\python.exe -m experiments.studio.train_app`
  - 真 PyTorch；任务：六类视觉（M2.25b）或九物体一步世界模型（M2.42，只预测未接规划）；每 epoch 写 `metrics.jsonl`，保存 `latest.pt/best.pt/manifest.json` 到 `runs/train_visual/`、`runs/train_world/`（ignored）；主软件的“训练监督”页每1秒自动刷曲线/指标/最佳 epoch，可一键加载最新/最佳视觉模型。
  - 命令行：`.\.venv\Scripts\python.exe -m experiments.studio.train_worker --task visual --epochs 40 --seed 0`（或 `--task world`）。
- **离线评测**：`.\.venv\Scripts\python.exe -m experiments.studio.eval_worker --mode both --n 12 --seed-start 50001 --visual-ckpt experiments\m2_sim
uns	rain_visualest.pt --out reports\demo_mvp_eval.json`
- **测试**：`.\.venv\Scripts\python.exe -m unittest experiments.studio.test_studio -v`
- 实测：视觉40ep val_acc1.000/macroF1 1.000；world100ep D ΔMSE .03318 vs .09936；MVP scripted 12/12 vs random 0/12；M2.12在线复现target0 13步/heldout8 24步；M2.49在线布局E目标0 54步成功（首步预热后约4.5ms）；**M2.53 DAgger在线布局E目标0 62步成功、gain81.7mm、8接触、plan均6.89ms、不加载BC**；**M2.54在线布局E目标0 59步成功、gain81.7mm、8接触、plan均5.10ms/p959.27ms、不加载BC**；单测9/9。
- 边界：**六类随机→世界模型实时规划→分拣入篮未接通**；M2.25b旧切分为图像hash（非轨迹隔离）；MVP是规则兜底；M2.54/M2.53/M2.49已接“九物体真JEPA”三种模式；M3.0a仅脚本IK预览未训练；九物体入篮未做。详见 [软件报告](reports/软件_实时交互与训练报告.md)。

## 公网实时预览与本地打开

- **公网实时网站（任何人可访问）：** <https://philip-9y.github.io/JEPA-world-model/>（首页已更新到 M2.54/M3.0a） · [历史里程碑总览（M0→M2.12，旧页面）](https://philip-9y.github.io/JEPA-world-model/experiments/m1_toy/index.html) · [实况台账](https://philip-9y.github.io/JEPA-world-model/experiments/m1_toy/evidence.html)
- **自动更新：** 每次推送到 `main`，GitHub Actions（`.github/workflows/pages.yml`）运行 `export_project_dashboard` → `scripts/build_preview_site.py` → 部署 GitHub Pages。部署通常几十秒到约2分钟；首页显示本次构建的 `commit`/`built_at (UTC)`。运行记录：[Actions](https://github.com/Philip-9Y/JEPA-world-model/actions)。
- **本机实时预览：** 双击 [打开实时预览.bat](打开实时预览.bat)，或运行 `.\.venv\Scripts\python.exe scripts\serve_preview.py --open`。打开后修改报告/网页，自动重新导出仪表盘数据并刷新浏览器；详见 [本地实时预览与仿真启动指南](reports/本地实时预览与仿真启动指南.md)。
- **自己打开真实 MuJoCo 仿真：** 双击 [打开M2.1仿真.bat](打开M2.1仿真.bat)，或运行 `.\.venv\Scripts\python.exe -m experiments.m2_sim.watch_m2_1 --seed 0 --speed 0.75`。出现真实桌面窗口，关窗/Ctrl+Q退出；这是脚本基线不是学习控制。完整键位/排错见 [本地实时预览与仿真启动指南](reports/本地实时预览与仿真启动指南.md) 与 [M2.1查看器操作指南](reports/M2_1_查看器操作指南.md)。

项目愿景、范围边界与 M0–M4 阶段门槛见 [项目立项书](JEPA机械臂抓取项目立项书.md)。

## 打开本地网站（UI）

三个离线页面（需要 Edge/Chrome 等浏览器，不需要服务器）。建议从 **项目进度总览** 开始：

- [项目进度总览](experiments/m1_toy/index.html)：每一步完成后集中展示 **M0→M2.10（24个里程碑）**——环境、玩具世界、正式基线、M1.5尺度修复、MuJoCo M2.0–M2.10（到达/抓取基线/轨迹/状态与像素潜模型/物理解码探针/多轮规划与价值分类/从home学习就绪门控9/9），仍只是窄试点，非JEPA端到端自主规划/真机。数据由报告 JSON 自动生成到 `project_dashboard_data.js`，不是手工截图。
- [实况台账 evidence.html](experiments/m1_toy/evidence.html)：逐阶段区分**真实MuJoCo新画面/采集**、**用已有真实数据训练或探针**、**网站是否更新**。M2.2b–f没有新物理仿真/新抓取画面，只有真实训练/评估/探针运行；不把表格冒充动画；
- [M1.1 世界查看器](experiments/m1_toy/viewer.html)：手动推动、键盘控制、回放真实验证轨迹；只展示规则和真实数据。
- [M1.2 模型实验室](experiments/m1_toy/model_lab.html)：**先看大白话预测**（“答案还没揭晓，模型先猜下一步在哪”；正常猜测青色、真实答案先藏住，揭晓后✓/✗；蒙眼测试用黄色警告条明确标成“不是正常预测”）；首屏对照卡说明“点击方向=合法输入/问题条件，真实下一步=严禁输入”，并解释确定性前向链**不掷骰子、随机种子只在训练用**；然后才是 **M1.3 六模型面板**、四动作预测卡、反事实、防偷看审计与**真实预测回放**。

在项目根目录 PowerShell 中打开：

```powershell
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
Start-Process $edge ([uri](Resolve-Path .\experiments\m1_toy\index.html)).AbsoluteUri
Start-Process $edge ([uri](Resolve-Path .\experiments\m1_toy\viewer.html)).AbsoluteUri
Start-Process $edge ([uri](Resolve-Path .\experiments\m1_toy\model_lab.html)).AbsoluteUri
```

![M1.1 玩具世界预览](reports/m1_1_preview.png)

另见 [动画 GIF](reports/m1_1_preview.gif)、[M1.1 界面截图](reports/m1_1_viewer_screenshot.png)、[项目进度总览截图](reports/project_overview_screenshot.png) 和 [M1.2 模型实验室截图](reports/m1_2_model_lab_screenshot.png)。M1.1 预览是规则环境和真实数据的可视化；M1.2 的模型预测显示在「M1.2 模型实验室」里，其预测位置来自诊断解码器而不是像素生成。

## M1.2 训练结果

![M1.2 训练曲线与潜表征诊断](reports/m1_2_training_curves.png)

- 单种子（seed 0）管线检查：验证 normalized latent MSE 从 1.85608 降到 **0.00631**；状态不变参考为 0.07845。
- 动作 top-1（物块确实移动的验证转移）：**100%**（2750 条）；随机水平 25%。位置线性探针 MSE 0.00158（均值基线 0.10234）。
- 潜表征未坍缩：online std 1.258、有效秩 4.33。
- 完整报告：[M1.2 训练报告](reports/M1_2_训练报告.md)。**这不是 M1 最终验收**；下一小步 M1.3 是忽略动作基线的三随机种子正式对比。

## 当前进度

- **M0 环境就绪：通过（2026-12-25）**
  - 项目虚拟环境：Python 3.11.9，位于 `.venv/`
  - PyTorch：`2.16.0+cu134`，CUDA 构建为 13.4，可用 GPU 为 RTX 4060 Laptop GPU（8GB）
  - NumPy：`2.4.6`
  - 实际 GPU 矩阵乘与反向传播检查通过
  - 详细证据见 [M0 环境检查报告](reports/M0_环境检查报告.md)
- **M1 已按冻结门槛通过（2026-12-26）**
  - M1.0 实验方案 v1.0 已冻结：[M1 实验方案](reports/M1_实验方案.md)
  - M1.1 玩具世界与数据已通过：[M1.1 报告](reports/M1_1_玩具世界与数据报告.md)；11 项契约测试通过，数据可确定性重建
  - M1.1 可视化已补充：静态预览图、动画 GIF、离线交互式玩具世界查看器
  - M1.2 最小动作条件模型训练与诊断已通过（seed 0；2026-12-25）：[M1.2 训练报告](reports/M1_2_训练报告.md)
  - M1.2 网站 UI 已补齐并优化：[M1.2 模型实验室](experiments/m1_toy/model_lab.html)，先显示模型预测，真实结果点按钮才揭晓；同一观测的四动作预测一目了然；提供**蒙眼测试与防偷看审计**；新增**真实预测回放**（每轮当时权重对验证样本的预测格）与顶部**M1.3 六模型面板**。另有 [项目进度总览](experiments/m1_toy/index.html) 集中展示 M0→M1.4 每一步的证据。
  - **M1.3 正式基线对比已完成（2026-12-26）：** seed 0/1/2 的动作条件单步 NMSE 均低于训练过的忽略动作基线与状态不变基线；M1 按冻结门槛 PASS。**多步 rollout 已诚实报告为失败**（2步起严重漂移），进入 M2 前先做此问题的诊断。详见 [M1.3 正式基线报告](reports/M1_3_正式基线报告.md)。
  - **M1.4 探索性多步诊断（2026-12-26）：** 不重训，只在自回归输入处做潜向量尺度校准（恢复到初始真实 online 范数）。动作条件 h2 1.219→0.0245、h5 1.521→0.168，强烈支持尺度漂移假设；但 h5 仍未全面胜过校准后的忽略动作，**不是正式门槛**。见 [M1.4 报告](reports/M1_4_多步稳定性诊断.md)。
  - **M1.5 训练时尺度一致性（2026-12-26，预注册方案）：** predictor输入/输出统一L2单位化到单位球，无需事后校准；六个独立模型（动作/忽略×seed0/1/2）。动作条件单步0.005895±0.001112，原生h2/h3/h5=0.014284/0.027907/0.079241，全部预注册标准通过（每个seed每horizon都低于单位球ignore与persistence）。见 [M1.5 实验报告](reports/M1_5_实验报告.md) 与 [M1.5 方案](reports/M1_5_实验方案.md)。
  - **M2 已开始 · M2.0 仿真器落地（2026-12-26）：** 选用 **MuJoCo 3.17.0**；自建2连杆平面机械臂+两旋转关节+位置伺服；三个随机seed目标的解析IK脚本到达基线 **3/3成功**（阈值4cm，误差~1e-13m）、经典OpenGL渲染640×480，4项M2契约测试通过。**仅到达，不含夹爪/物体抓取/世界模型规划；M2完整MVP未完成。** 见 [M2.0 报告](reports/M2_0_仿真器落地报告.md)、[选型记录](reports/m2_0_simulator_decision.md) 与 [截图](reports/m2_0_reach_baseline.png)。
  - **M2.0 的机械臂在哪里看？** 在 [项目进度总览的 M2.0 面板](experiments/m1_toy/index.html#m20)（不是 M1.2 模型实验室）；顶部导航现在直达最新 M2.1，也有M2.0入口。实际 MJCF 场景也已导出：[seed0 XML](experiments/m2_sim/scenes/m2_0_reach_seed0.xml)。截图里浅蓝大圆=底座，青/蓝两段=两连杆，红球=目标（黄色末端到点后与红球重合）。
  - **M2.1 脚本夹爪拾取（2026-12-26）：** 在M2.0平面臂末端增加升降slide关节+平行两指位置伺服夹爪，桌上放7cm可自由运动方块（质量0.06kg、摩擦/接触/重力）。固定脚本时序 approach→descend→close→lift→hold，**seed0…9 十次 10/10 成功**，每次方块抬高约10.57cm、最终水平误差≈0、8对手指-方块接触；[真实抓取GIF](reports/m2_1_grasp_replay_seed0.gif)、[报告](reports/M2_1_抓取基线报告.md)、[结果JSON](reports/m2_1_results.json)。**仍是解析IK+已知目标坐标/对齐朝向的脚本基线，不是M1.5学习控制或自动规划；M2完整MVP未完成。**
  - **M2.2 轨迹+状态潜动力学基线（2026-12-26）：** 采集64条带变化的真实MuJoCo轨迹（48 train seeds1000–1047 / 16 val seeds2000–2015；每条91状态、90转移，共5760转移；同时保存64×64 RGB）。状态23维(qpos+qvel)、动作5维伺服目标；3个seed训练状态JEPA（16维单位球，EMA目标，5024参数）。验证潜NMSE动作条件均值 **0.000395** vs persistence **0.002928**（↓86.5%）vs 忽略动作 **0.002284**（↓82.7%）；3/3 seed全部更低。**本轮只用结构化状态，RGB存了但未训练像素编码器；没有规划器/控制闭环。** 见 [报告](reports/M2_2_轨迹与潜动力学报告.md)、[结果JSON](reports/m2_2_dynamics_results.json)、[数据集摘要](reports/m2_2_dataset.json)。
  - **M2.2c 64×64像素编码器JEPA基线（2026-12-26）：** 同一轨迹/划分/动作，去掉qpos/qvel输入，仅读64×64 RGB训练小CNN+动作预测器（223,232参数，16维单位球，EMA目标，20 epochs，3个模型seed，RTX4060每个约6.3s，峰值CUDA86.6MiB）。动作条件验证NMSE均值 **0.001018** vs persistence **0.001361**（↓25.2%）vs ignore-action **0.001386**（↓26.5%），3/3 seed均更低、std0.238–0.241未坍缩。**像素表示初步可学但相对提升明显小于状态输入；尚未做物理解码探针，也无规划器/控制闭环。** 见 [报告](reports/M2_2c_像素编码器报告.md)、[结果JSON](reports/m2_2c_pixel_results.json)。
  - **M2.2d 冻结物理探针（2026-12-26，协议先写后跑）：** 对3seed状态/像素模型不更新权重，只用线性岭回归从16维潜向量读8个物理量。状态 action-predicted平均R² **0.959**、方块z RMSE **0.66cm/R²0.975**；像素 action-predicted平均R²仅 **0.348**、方块z RMSE **4.28cm/R²0.018**，升降R²≈0.035/手指≈0.10–0.12几乎读不出，且整体探针R²低于像素persistence(.363)。**关键负面结果：像素潜NMSE降低≠潜向量有可用物理意义；下一步先做物理接地像素编码器（辅助读出头/裁剪增强）再用同探针重测，暂不把像素latent接规划器。** 见 [报告](reports/M2_2d_物理探针报告.md)、[协议](reports/M2_2d_探针协议.md)、[结果JSON](reports/m2_2d_probe_results.json)。
  - **M2.2e 物理接地像素JEPA（2026-12-26，预写方案，部分成功/整体未达标）：** 只在训练时加两个线性qpos读出头（z_t→当前8量、ẑ→下一8量，λ=1）；推理仍只RGB+动作，读出头丢弃。同一M2.2d探针：像素action-predicted平均R² **.348→.891**，方块z R² **.018→.843**/RMSE **4.28→1.69cm**，升降.035→.931、左右指≈.10→.85。**但JEPA动作条件验证NMSE退步到0.004996>persistence0.001669（约3.0×）>ignore0.002075（约2.4×），3/3seed都更差**；按预写“物理可读上升且动作预测仍胜基线”整体未达标。**物理可读≠预测准；不能直接接规划器。** 见 [报告](reports/M2_2e_物理接地报告.md)、[预写方案](reports/M2_2e_实验方案.md)、[训练结果JSON](reports/m2_2e_grounded_results.json)、[探针结果JSON](reports/m2_2e_probe_results.json)。
  - **M2.2f 仅当前latent接地折中（2026-12-27，预写，主实验未达标）：** 删除readout_next，只保留当前在线z_t→当前qpos8量辅助头（λ=1.0；推理仍只RGB+动作、头丢弃；预测器只受JEPA主损失）。同一探针像素action-predicted平均R²**.885**、方块z R²**.848**/RMSE**.1.68cm**、升降.935、手指≈.79，物理可读仍高；但JEPA动作条件NMSE均值**.003331** vs persistence**.001637**（约2.03×）/ignore**.001966**（约1.69×），3/3seed更差→**整体未达标**。探索λ=.1（全3seed、非预写）：动作.001152 vs persist.001103（+4.4%）、探针R².669/z R².470/手指.35，仍无一λ同时达标。见 [报告](reports/M2_2f_物理接地折中报告.md)、[方案](reports/M2_2f_实验方案.md)、[正式结果](reports/m2_2f_current_results.json)、[正式探针](reports/m2_2f_probe_results.json)。
  - **M2.2g/h/i 结构改进（2026-12-27，预写，三种均未达标）：** g加宽预测器hidden64→256（joint current-only λ1，20ep）action均值**.002947** > persistence.001553/同容量ignore.001464，探针R².893/z.848；h冻结M2.2f encoder，只训hidden256直接预测器200ep，action**.003104** > persistence.001637/ignore.001596，探针R².907/z.877；i同h但persistence残差`normalize(z+delta)`初始化0，hidden128/200ep，action**.002990** > persistence.001637/ignore.001606，探针R².907/z.874。三者3/3seed均差于两基线，**物理可读仍高但动作预测未胜基线→均未达标**。见 [结果报告](reports/M2_2ghi_结构改进结果报告.md)、[g方案](reports/M2_2g_实验方案.md)、[h方案](reports/M2_2h_实验方案.md)、[i方案](reports/M2_2i_实验方案.md)。
  - **M2.3 状态潜模型真实闭环试点（2026-12-27，首次模型选动作的新物理仿真）：** 固定脚本暖启动1100步（approach650+descend450，张爪到方块两侧，不是模型选的）后，状态模型每25物理步对4个固定候选舵机目标 `hover/descend/close/lift` 做一步潜预测→train-only线性解码方块z→argmax→MuJoCo真执行→重读qpos/qvel→再选。主规则真实成功即停：**9/9成功（3模型seed×3场景seed）**，每次4次决策全选lift，真实抬高5.25cm、8对接触、水平误差≈0，模型选100物理步/总1200步。真实GIF `reports/m2_3_state_mpc_seed0.gif`（前1100步标注脚本暖启动，后段模型逐决策分数）。继续跑满46决策：8/9（model2/target1 在决策11预测hover=11.5116 vs lift=11.5112几乎平分错选hover掉落，最终接触0）；事后粘滞规则预测改善<0.2cm不换动作→9/9跑满6.16cm、8接触（非预写、需新场景验证）。**不是状态输入以外的通用规划器；不是像素路线，不能接未达标像素模型。** 见 [报告](reports/M2_3_状态闭环试点报告.md)、[预写协议](reports/M2_3_受控闭环协议.md)、[主结果JSON](reports/m2_3_state_mpc_results.json)、[真实GIF](reports/m2_3_state_mpc_seed0.gif)。
  - **M2.4 训练实况窗口 + 带时钟行为克隆技能策略从home无暖启动9/9（2026-12-27）：** `live_training_window.py`用官方MuJoCo `launch_passive`真实窗口回放训练数据（seed1000，91帧，0.045s/帧），`--live-window`叠加实时epoch/loss/val_acc并清楚声明数据回放不是模型控制；CUA窗口截图 `reports/training_live_window_screenshot.png`（1610×1042）显示EPOCH11/200 seed1 loss0.1079 val_acc96.7%，训练3seed×200epochs实际墙钟12.04s、含窗口停留25s总37.09s。新`train_m2_4_skill_policy.py`训练`ClockedSkillPolicy`（输入23维状态+1维时钟t/90→Linear128→128→4，20,228参数；200epochs×3seeds），val_acc99.93%/100%/99.93%、均值99.95%。`plan_m2_4_skill_policy.py`从初始home无暖启动：9/9真实成功、平均60.11决策（8次60/1次61）、真实抬高6.27cm、8接触、xy≈0、总1500–1525物理步；跑满90决策9/9最终10.57cm（1次10.59cm）。真实GIF `reports/m2_4_skill_policy_from_home_seed0.gif`（480×360、62帧、1,067,279 bytes）。**定位：行为克隆+内部时钟，不是JEPA世界模型/像素/真机；没有时钟的状态-only策略会卡在hover。** 见 [报告](reports/M2_4_训练实况窗口与技能策略报告.md)、[预写方案](reports/M2_4_技能策略实验方案.md)、[训练JSON](reports/m2_4_skill_policy_results.json)、[从home主结果](reports/m2_4_policy_closed_loop_results.json)。
  - **M2.5 反击事实状态世界模型：预测补课成功、简单JEPA从home规划0/9（2026-12-27，正式负结果）：** `collect_m2_5_counterfactual.py`从M2.2a的64轨迹×90状态×4候选在真实MuJoCo各执行25步=**23,040条分支**（train17,280/val5,760），原始数据1,640,420bytes本地ignored。`train_m2_5_counterfactual_state.py`重训State JEPA hidden128：3seeds×80epochs，CUDA总墙钟75s；val actionNMSE均值**.000347** vs target persistence**.085548**、ignore**.099142**（约为二者的1/247、1/286），4个候选动作分支均可预测。正式`plan_m2_5_jepa_from_home.py`（先写协议：[M2_5_简单JEPA规划测试协议](reports/M2_5_简单JEPA规划测试协议.md)）：3模型seed×3目标seed=9，从初始home（暖启动0）、无时钟、不用M2.4策略，每25步在4候选中选**预测方块z最高**、真MuJoCo执行→重读→再选，最多90决策。结果**0/9成功**；全部跑满90决策、最终真实抬高-0.12cm/接触0；模型seed0三次全选lift×90，seed1/2在descend/close/lift间切换但从未选hover。长视野纯潜/解码滚动诊断也漂移（非正式成绩）。**结论：世界模型预测分支变准了，但一步贪心缺长期信用分配，不会规划；仍未实现JEPA从home自主规划。** 下一步需要目标条件价值/奖励/长期Q/RL及长视野稳定；不能拿M2.4带时钟BC9/9冒充。见 [报告](reports/M2_5_反击事实状态世界模型报告.md)、[预写方案](reports/M2_5_反击事实状态世界模型方案.md)、[数据汇总](reports/m2_5_counterfactual_dataset.json)、[训练结果](reports/m2_5_counterfactual_state_results.json)、[0/9规划结果](reports/m2_5_jepa_greedy_from_home_results.json)。
  - **M2.6 安全门控JEPA从home：纯0/9→2/9部分改善（2026-12-27，预写）：** `plan_m2_6_gated_jepa.py`在M2.5反击事实状态JEPA之外加手写安全门控（finger>0.012→只lift；lift<0.04且张爪→close/lift；肩肘目标±0.12rad且高位张爪→只descend；否则hover/descend），只用当前真实qpos、无时钟、无暖启动、无M2.4动作。JEPA只在允许候选里按预测方块z最高选并真执行→重读→再门控。3模型seed×3场景=9：**2/9真实成功**（model1/target1 22决策、+5.10cm、4接触；model1/target2 17决策、+5.41cm、8接触）；平均决策74.3、平均抬高1.06cm；7失败多数门控7hover+2descend即误判low→lift失接触；合爪后只许lift没有张爪/回上恢复，90步空抓。**是手写安全约束下的部分改善，不是学习到的价值/通用JEPA自主规划；纯M2.5仍0/9，M2.4时钟BC9/9不算。** 见 [报告](reports/M2_6_安全门控JEPA规划报告.md)、[预写协议](reports/M2_6_安全门控JEPA规划协议.md)、[结果JSON](reports/m2_6_gated_jepa_results.json)。
  - **M2.7 LiftReadinessNet学习“现在lift能否稳抬”（2027-01-01，新模型训练，7/9部分成功）：** `collect_m2_7_readiness.py`对M2.5的23,040个真实反事实下一状态各真的执行lift最多3次决策（75物理步），以真实抬高≥5cm/xy≤5cm/≥1接触为标签：train正2,860/17,280=16.55%，val正940/5,760=16.32%（53.6s，标签本地ignored）。`train_m2_7_readiness.py`训练MLP 23→64→SiLU→64→SiLU→1，5,761参数，BCEWithLogitsLoss，Adam lr1e-3/wd1e-4，batch256，40epochs×3seeds，CUDA15.1s。val均值acc99.79%、balanced99.86%、AUC1.0000、TPR99.96%、TNR99.76%、F1约.994。`plan_m2_7_learned_readiness.py`从home无时钟/无暖启动/无BC动作：简单运动阶段手写，ready/恢复由学习p（p≥.5 lift；p低closed→hover重开，low open→close）。3seed×3场景：**7/9真实成功**（M2.6手写门控2/9），平均决策42.0、平均抬高4.85cm。2失败因标签参考当前高度：半空2.37cm/8接触时p=0被误恢复→hover松掉→循环；**高val分≠控制会用对**。下一步改标签为绝对任务成功并覆盖半空/夹持状态，学继续lift/恢复价值或长期Q；仍非JEPA端到端自主规划，运动门控手写。见 [报告](reports/M2_7_学习可抬起价值就绪模型报告.md)（含代码/逐轮日志/D2L对照）、[预写方案](reports/M2_7_学习可抬起价值就绪模型方案.md)、[训练结果](reports/m2_7_readiness_results.json)、[闭环结果](reports/m2_7_learned_readiness_closed_loop_results.json)。
  - **M2.8 绝对成功就绪价值：修标签后半空误恢复消失，从home真实MuJoCo 9/9（2027-01-01，预写）：** M2.7旧标签“相对当前状态再抬≥5cm”会让半空2.37cm/8接触误判p=0→hover松块→循环。M2.8对同23,040个真实反事实状态重新在真MuJoCo执行lift，标签改为**相对该场景初始home方块高度≥5cm、xy≤5cm、≥1接触=整局绝对成功**：train正7,611/17,280=44.05%（旧16.55%）、val正2,155/5,760=37.41%（旧16.32%），采集39.0s。同LiftReadinessNet MLP 23→64→64→1/5,761参数/BCE/Adam/40epochs×3seeds只换标签重训（独立`runs/m2_8_abs_readiness/`不覆盖旧）：val均值acc99.66%、AUC.99997、TPR99.61%、TNR99.69%、precision99.48%、F1.9954。从home无时钟/无暖启动/无BC动作、简单手写运动阶段门控+学习ready：**9/9真实成功**（旧7/9），平均决策28.3（旧42.0）、平均最终真实抬高5.68cm（旧4.85）、全部8接触；旧失败seed0/t0、seed1/t0都成功。全流程真实PowerShell控制台屏幕通过 http://127.0.0.1:8765/ 本机回放（非仪表盘/不回放）。**仍只是学习lift就绪+手写运动阶段窄试点，不是JEPA端到端自主规划/真机。** 见 [M2.8报告](reports/M2_8_绝对成功就绪价值报告.md)、[方案](reports/M2_8_绝对成功就绪价值方案.md)、[9/9结果](reports/m2_8_absolute_readiness_closed_loop_results.json)。
  - **M2.9 SkillGateNet四动作策略学习化：未见目标位置12/12（2027-01-01，新模型训练，行为克隆）：** 新`collect_m2_9_policy_data.py`用M2.8老师3seed从home真MuJoCo采成功轨迹，按场景位置train targets0–7/held-out8–11；老师32/36成功（失败teacher0/2 target7/11，失败不当监督）；监督train653（hover251/descend173/close71/lift158）/val335。新`train_m2_9_skill_policy.py`训练`SkillGateNet` MLP 23→64→SiLU→64→SiLU→4（5956参数）、CrossEntropyLoss、Adam lr1e-3/wd1e-4、batch64、120epochs×3seeds、CUDA6.9s；val acc均值83.78%/macro recall83.34%（数据小/未见位置边界，离线正确率有限）。新`plan_m2_9_learned_policy.py`部署只给真实state23→argmax4动作，不用q1/q2/高度阈值/手写阶段/readiness概率/时钟/暖启动。真MuJoCo held-out target8–11×策略0/1/2 = **12/12成功**（平均26.8决策、6.22cm、全8接触；0.54s）；已见target0–2回归9/9（27.1决策、6.29cm）。**离线acc≠闭环成功率**（83.78%→12/12，少量边界错可反馈纠正）；是模仿M2.8的BC策略，不是JEPA预测规划/RL；老师32/36、只用成功轨迹；仍仿真/一个方块/4固定候选/非真机。见 [报告](reports/M2_9_学习四动作技能策略报告.md)、[方案](reports/M2_9_学习四动作技能策略方案.md)、[老师数据](reports/m2_9_policy_dataset.json)、[训练结果](reports/m2_9_policy_train_results.json)、[held-out12/12](reports/m2_9_learned_policy_heldout_results.json)、[已见9/9](reports/m2_9_learned_policy_seen_results.json)。
  - **M2.10 JEPA价值头+辅助候选规划：JEPA预测四候选下一潜→价值评分真参与，21/21成功、改判3步全成功（2027-01-01）：** `train_m2_10_jepa_value.py`冻结M2.5 state JEPA，只训练`JepaGoalValueNet` 16→64→64→1、**5313参数**BCE（M2.8绝对标签；train17280/val5760；80epoch×3seeds，37.5s）；val均值acc98.72%、balanced98.83%、AUC.99924、TPR99.27%、TNR98.38%。`plan_m2_10_jepa_assisted.py`每步SkillGate logits→logπ；M2.5 online encoder→predictor(z,四候选真实action5)→预测四组下一潜→V；`score=logπ+1.0·V`→argmax→真MuJoCo执行。held-out8–11×3=**12/12** mean26.333决策6.337cm，JEPA改判1/316；已见0–2=9/9 mean25.889/6.296，改判2/233。合计21/21、总决策565→549少16(2.8%)，3次改判全hover→lift仍成功。**JEPA这次确实每步参与四候选评分并改变3决策，但主要动作仍由SkillGate先验决定；单步预测+价值不是多步CEM/MPC/RL/长期return；无RGB/真机/多物体。** 详见 [M2.10报告](reports/M2_10_JEPA辅助候选规划报告.md)、[方案](reports/M2_10_JEPA辅助候选规划方案.md)、[价值头结果](reports/m2_10_value_results.json)、[heldout结果](reports/m2_10_jepa_assisted_heldout_results.json)、[seen结果](reports/m2_10_jepa_assisted_seen_results.json)。
  - **M2.11 多步rollout微调JEPA predictor：多步误差大降，但一步分支退化超门槛（2027-01-01）：** `train_m2_11_multistep_jepa.py`冻结M2.5 encoder/target，只微调predictor 4,880参数（30epoch×3seed，420s），损失=一步反事实重放+1.0×真实M2.2轨迹多步开环loss（horizons2/3/5/8）；新权重`runs/m2_11_multistep_jepa/m2_5_counterfactual_state_jepa_seed*.pt`。真实验证轨迹开环rollout normalized_mse h2/h3/h5/h8全3seed大降（h8 .395/.450/.601→.030/.016/.059）；**一步反事实branch rawMSE官方.000307/.000367/.000367→.001214/.001139/.001248，约3.1–4.0×退化，超过预写1.5×门槛→`one_step_not_degraded_gt_1p5x_all_seeds=False`；虽仍远胜persistence，但不能算无条件成功**。与M2.10同规则真MuJoCo：held-out12/12 mean26.333/6.337cm，JEPA改1/316；seen9/9 mean25.222/6.142cm，改3/227；总21/21、总决策549→543再少6（较M2.9 565少22/3.9%）。多步微调让已见多省6步但仍由SkillGate先验主导，非CEM/MPC/独立规划。详见 [M2.11报告](reports/M2_11_多步JEPA预测器微调报告.md)。
  - **M2.12 JEPA潜空间动作先验 + 多步beam MPC：真展开未来3步，21/21、总步数486（2027-01-01）：** `train_m2_12_latent_action.py`只读冻结JEPA target潜向量训练动作先验16→64→64→4、**5508参数**CE，train653/val335，120ep×3seed、7.9s；val均值acc81.29%/macro recall81.81%（3seed）、≥70%验收通过。`plan_m2_12_beam_mpc.py`：H=3、B=8、λv=1.0；首步SkillGate(real state)logπ；后续预测潜向量用LatentActionPrior logπ；M2.11 predictor展开动作条件下一潜，M2.10价值头ΣV；beam保留8，取最优首动作真MuJoCo执行25步→重读→重规划。held-out8–11=**12/12**,总311/mean25.917,改首动作4/311; seen0–2=**9/9**,总175/mean19.444,改11/175; 合计21/21、486步（M2.11 543少57，M2.9 565少79，M2.10 549少63）；改15/486全成功。**真正多步搜索已进闭环且显著加速seen；仍是离散beam非CEM、依赖SkillGate首步与潜动作先验、非RL/纯JEPA/真机；heldout仅少5步、seen最终抬高均值5.55cm余量较小。** 详见 [M2.12报告](reports/M2_12_多步束搜索潜空间MPC报告.md)。
  - **M2.13 蒸馏锚点缓解多步/一步trade-off，但一步≤1.5×门槛未过（2027-01-01，负结果）：** `train_m2_11_multistep_jepa.py`新增`--anchor-weight`；M2.13a(anchor1/lr5e-5/20ep/214s)一步rawMSE/原=2.685/1.975/2.203；M2.13b(anchor3/lr2e-5/15ep/177s)=2.084/1.578/1.841（raw .000640/.000579/.000676 vs 原 .000307/.000367/.000367），仍>1.5×；多步h2/3/5/8仍全胜原M2.5但收益弱于M2.11。保守predictor=M2.13b接beam MPC：heldout12/12总321、seen9/9总204、总525，21/21但不如M2.12 486；M2.12仍最好。新权重不覆盖旧；两次相对路径metadata bug已修并如实记录。**简单锚点只能缓解不能解决一步泛化退化；下一步需多任务/双头/路由/更多混合动作轨迹，不再盲调anchor。** 详见 [M2.13报告](reports/M2_13_多步保留一步泛化报告.md)。
  - **M2.14 更低干扰多步微调：离双门槛只差0.05，但仍没过（2027-01-01，负结果）：** anchor5.0/lr1e-5/traj0.15/10ep/3seed、97.9s；一步rawMSE/原=1.550/1.226/1.479（raw .000476/.000450/.000543 vs 原.000307/.000367/.000367）；seed0超1.5×，故不通过；多步h8 .395/.450/.601→.129/.166/.229、h2→.067/.079/.171，仍胜原但收益很小；`all_horizons_gt1_improved=True`,`one_step_not_degraded_gt_1p5x_all_seeds=False`；按预写停止调参。M2.12仍最好486，未做beam复验/打包。详见 [M2.14报告](reports/M2_14_低干扰多步微调报告.md)。
  - **M2.15 双模式JEPA预测器路由：一步用M2.5/多步用M2.11，预测两全但beam总536步不如M2.12 486（2027-01-01）：** `plan_m2_12_beam_mpc.py`加`--one-step-dir`；depth0用M2.5头保一步泛化（原rawMSE1.0×），depth≥1用M2.11头保多步；共享同冻结encoder/target、不重训；M2.10价值+LatentActionPrior+SkillGate首步同前。真MuJoCo：heldout12/12总321/mean26.75改3/321，seen9/9总215/mean23.889改5/215，21/21全部8接触、总**536**；比M2.12 486慢50，比M2.11 543少7；M2.12仍最好。**路由能保证两种预测任务各自最好，但不是单一共享头两全，也拖慢beam；需要联合双头/一致性训练。** 详见 [M2.15报告](reports/M2_15_双模式JEPA预测器报告.md)。
  - **M2.8 独立验收（2027-01-01，#44）：** 读取已保存`runs/m2_8_abs_readiness/`3个checkpoint与`reports/m2_8_absolute_readiness_results.json`；SHA256/字节/config/seed/5761参数一致；加载每个state_dict对原始5760验证状态重算accuracy/balanced/AUC/TPR/TNR/precision/F1/confusion都与JSON一致；源episode48 train/16 val seeds无交集、每源360行只在一个split、train/val无相同state、checkpoint state_mean/std只等于train统计且不同于全量、验证只eval不反传、固定40epoch无val选模型；**17/17检查通过**。用保存权重从home真MuJoCo重跑3×3=**9/9**（平均28.333决策、5.678cm、全8接触，逐次与正式一致；独立输出未覆盖正式）。**当前JEPA本体= M2.5 counterfactual state JEPA（3个hidden128/latent16 checkpoint，预测下一潜向量）**：M2.3旧state JEPA暖启动评分9/9、M2.5纯JEPA从home0/9、M2.6 JEPA放安全门控内2/9；**M2.8从home9/9与M2.9 SkillGateNet12/12的控制路径都未加载JEPA**，不能把策略成功算JEPA规划。若接回：策略候选动作→JEPA预测下一潜→解码/学习价值评分/安全验证→真执行。见 [M2.8独立验收报告](reports/M2_8_独立验收报告.md)、[审计JSON](reports/m2_8_independent_verification.json)、[独立重跑JSON](reports/m2_8_independent_verification_closed_loop_results.json)。
- **M1 开跑前准备与详细行动计划（2026-12-25 更新）：** 见 [执行日志](执行日志.md) 的 #04、#05 与 [学习规划日志](学习规划日志.md) 的 #04、#05。

## 项目日志

- [项目现状问答与上手指南](reports/项目现状问答与上手指南.md)：逐条回答“在训练什么、属于什么范式、为什么先做玩具世界、当前进度、第一条命令和常见报错”。
- [执行日志](执行日志.md)：每次执行做了什么、结果/证据、问题和下一步。
- [学习规划日志](学习规划日志.md)：每次执行后需要学什么、核心概念直讲、自测题和系统学习清单。
- [项目协作约定](AGENTS.md)：保证每次执行后两份日志都被更新。

## 快速检查环境

在 PowerShell 中进入项目目录后运行：

```powershell
cd "D:\deepseek harness workplace\usually\世界模型JEPA-Grasp"
.\.venv\Scripts\python.exe .\scripts\check_env.py
```

看到最后一行 `RESULT: PASS - PyTorch can run real computations on the CUDA GPU.` 即表示 GPU 环境正常。如需同时保存 JSON 结果：

```powershell
.\.venv\Scripts\python.exe .\scripts\check_env.py --json .\reports\m0_check_result.json
```

## 复现 M1.1 玩具数据

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.m1_toy.test_toy_world -v
.\.venv\Scripts\python.exe -m experiments.m1_toy.generate_data
.\.venv\Scripts\python.exe -m experiments.m1_toy.make_preview
```

## 复现 M1.2 训练

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.m1_toy.test_toy_world experiments.m1_toy.test_models -v
.\.venv\Scripts\python.exe -m experiments.m1_toy.train_m1_2
.\.venv\Scripts\python.exe -m experiments.m1_toy.plot_m1_2
.\.venv\Scripts\python.exe -m experiments.m1_toy.export_model_lab
```

## M2.0 MuJoCo 到达基线

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.m2_sim.test_m2_0_reach -v
.\.venv\Scripts\python.exe -m experiments.m2_sim.reach_baseline
```

成功输出 `all_success=True`，并写 `reports/m2_0_results.json` 与 `reports/m2_0_reach_baseline.png`。使用 MuJoCo 3.17.0 + glfw2.11.1 + PyOpenGL4.0.0（见 `requirements.lock.txt`）。目前只是2连杆平面机械臂脚本IK**到达**，还没有夹爪/抓取/学习规划。

看实际仿真过程（不是只看结束帧）：

```powershell
.\.venv\Scripts\python.exe -m experiments.m2_sim.make_replay --seeds 0 1 2
.\.venv\Scripts\python.exe -m experiments.m2_sim.watch_m2_0 --seed 0 --speed 0.5
```

第一条重新导出三个真实帧序列 GIF 到 `reports/m2_0_replay_seed*.gif`；第二条打开 **MuJoCo 官方交互窗口**，半速循环播放 robot 从初始姿态到目标、再重播；关闭窗口即退出。网页总览只嵌入 GIF（不运行物理引擎），[M2.0 面板](experiments/m1_toy/index.html#m20) 可看动画。

## M2.1 MuJoCo 夹爪拾取基线

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.m2_sim.test_m2_1_grasp -v
.\.venv\Scripts\python.exe -m experiments.m2_sim.grasp_baseline
.\.venv\Scripts\python.exe -m experiments.m2_sim.make_grasp_replay --seed 0
.\.venv\Scripts\python.exe -m experiments.m2_sim.watch_m2_1 --seed 0
```

`grasp_baseline`跑seed0…9并写 `reports/m2_1_results.json`；成功输出 `success 10/10`。[M2.1面板](experiments/m1_toy/index.html#m21)含真实抓取过程GIF与10行结果表；官方窗口可实时看夹爪下落→合拢→抬起再循环。脚本基线不等于JEPA规划。

## M2.2 轨迹与状态潜动力学基线

```powershell
.\.venv\Scripts\python.exe -m experiments.m2_sim.collect_m2_2
.\.venv\Scripts\python.exe -m experiments.m2_sim.train_m2_2
.\.venv\Scripts\python.exe -m unittest experiments.m2_sim.test_m2_2_dynamics -v
```

数据保存在本地被gitignore的 `experiments/m2_sim/data/m2_2_trajectories.npz`，checkpoint在 `experiments/m2_sim/runs/`；摘要/指标写入 `reports/m2_2_dataset.json`、`reports/m2_2_dynamics_results.json`，[M2.2面板](experiments/m1_toy/index.html#m22)有数据集预览与三seed基线表。**这是状态潜预测，不是像素模型、不是自动规划。**

**MuJoCo窗口按键怎么用：** 先点一下窗口让它获得焦点；`F1`看官方帮助。鼠标左键拖动旋转、右键拖动平移、滚轮/中键缩放；`C`显示接触点、`F`接触力、`J`关节、`U`执行器。注意这是 `launch_passive` 被动查看窗口：`Space`/`Backspace`/方向键/`+``-`调速**不生效**（物理由Python脚本驱动）；关闭窗口或`Ctrl+Q`退出，换seed/速度用命令行的`--seed`/`--speed`。完整表见 [MuJoCo窗口操作指南](reports/M2_1_查看器操作指南.md)（依据 [官方Simulate快捷键表](https://mujoco.readthedocs.io/en/stable/programming/samples.html#shortcuts)）。

**MuJoCo窗口UI面板：** 左上 `Pause/Run` 在被动窗口灰/无效果；`Align`复位相机；`Watch`的Field/Index选择监视的物理量（本场景`qpos[0]`是方块x，把Index改`2`看方块z高度）；`Physics/Rendering/Visualization`是折叠设置区，`Joint/Control/Equality`在右侧（关节/5个伺服/等式约束；本场景无等式约束）。指南第0节有实际窗口截图和逐项表：[界面截图](reports/m2_1_mujoco_ui.png)。

## 环境使用约定

- **始终显式使用项目虚拟环境** `.venv\Scripts\python.exe`，或以后在 VS Code 中选择它作为解释器。直接输入 `python` 会用到系统 PATH 里的 Anaconda，那不是本项目环境。
- 不需要先执行 `Activate.ps1`；上面的显式路径写法已经足够，也不受 PowerShell 脚本执行策略影响。
- 没有修改全局 Python，也没有系统级安装 CUDA Toolkit。PyTorch 所需的 CUDA 运行库都在 `.venv` 内。
- `.wheelhouse/` 保存了本次安装所用的离线轮子（约 2.17GB，已校验 SHA256），用于重装或修复环境；日常学习和训练不需要操作它。如果以后磁盘紧张，可以再删除它，并重新下载依赖。

## 目录说明

| 路径 | 用途 |
|---|---|
| `JEPA机械臂抓取项目立项书.md` | 项目目标、范围与阶段验收 |
| `执行日志.md` | 每次执行的工作记录与下一步 |
| `学习规划日志.md` | 当前学习重点、概念讲解与系统学习清单 |
| `AGENTS.md` | 每次执行后的日志/验证/提交约定 |
| `experiments/m1_toy/` | M1 玩具世界、数据生成、模型/训练/绘图/UI 导出脚本、契约测试、世界查看器和模型实验室 |
| `reports/` | 每个阶段的检查/实验报告与机器可读结果 |
| `scripts/` | 可直接运行的小脚本；当前只有环境检查 |
| `logs/` | 安装和检查日志 |
| `requirements.lock.txt` | 当前虚拟环境的完整版本锁定清单 |
| `.venv/` | 本项目的独立 Python 环境（已被 Git 忽略） |
| `.wheelhouse/` | 离线安装备份（已被 Git 忽略） |

## 下一步

M1.3 已用与 M1.2 相同的配置（未再调参）训练忽略动作基线：seed 0/1/2 的动作条件单步 NMSE 为 0.00631/0.00635/0.00965，均低于忽略动作（0.07300/0.04859/0.03509）与状态不变基线；19 项契约测试通过，M1 按冻结门槛 PASS。
M1.5尺度修复/玩具世界已PASS；M2.1脚本抓取10/10；M2.2b状态探针R².959、NMSE.000395。像素路线：M2.2c潜NMSE.001018胜基线但探针R².348；M2.2d探针发现高度/夹爪不可读；M2.2e/f物理接地把探针提到.885–.891但动作NMSE .0033–.0050差于persistence；**继续训练M2.2g加宽256、M2.2h冻结encoder长训200ep、M2.2i persistence残差128均为3/3seed差于persistence/同容量ignore，均未达标**（探针仍.893–.907）。下一步建议：先用状态latent做M2.3候选动作评分→MuJoCo执行→重观测；像素目标需重新设计（如直接从图像监督qpos/状态蒸馏/更多数据），不要盲扫容量/λ或接规划器。当前无闭环/真机。详见 [M2.2g/h/i报告](reports/M2_2ghi_结构改进结果报告.md)。
