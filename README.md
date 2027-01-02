# RuthlessGrasp · JEPA 世界模型机械臂抓取

> 仓库名/内部包名仍为 **JEPA-Grasp** / `experiments.studio`；产品显示名与桌面软件为 **RuthlessGrasp** / **RuthlessGrasp 训练**。
> 项目路径（本机）：`D:\deepseek harness workplace\usually\世界模型JEPA-Grasp` · GitHub：<https://github.com/Philip-9Y/JEPA-world-model> · 公网预览：<https://philip-9y.github.io/JEPA-world-model/>

**RuthlessGrasp** 是一个从零起步、以 MuJoCo 仿真闭环为先的机械臂世界模型抓取项目：用 **JEPA 潜空间预测动作后果**，再用 beam / readiness value / DAgger 策略在环决策。当前聚焦**平面臂九物体**；**M3.0a 简化直立4自由度臂模型已建**（仅机械/IK验证，训练留到M3.0b）。

![M3.0a 简化直立4自由度臂 home 与脚本抓取预览](reports/m3_0_upright_preview.png)

> **当前状态（2027-01-02 收尾冻结）：** 平面臂九物体已到平台：**M2.54 去BC最佳（规划不加载BC）A–E×3seed 135/135、均59.62步**；**M2.49 BC top2 最快135/135、57.64步**；**M2.12 单方块正式最佳21/21、486步**。M2.46 JEPA预测在D/E未见布局一步动作NMSE **.0018–.0028**（persistence .017–.019）；M2.50缓存Renderer实时基准 FPS **19.82**（测的是M2.49控制器）。**M2.54 已接入 studio 默认**（M2.53/M2.49保持可选）；**M3.0a简化直立4自由度臂MJCF已建**（脚本IK 45/45，未训练）。
> 完整现状：[当前项目状态总览_2027-01-02](reports/当前项目状态总览_2027-01-02.md) · 最终交接：[项目收尾与交接_2027-01-02](reports/项目收尾与交接_2027-01-02.md) · GitHub简介记录：[GitHub项目简介_2027-01-02](reports/GitHub项目简介_2027-01-02.md)

## 1. 最终成绩（请勿混比）

| 项目 | 结果 | 说明 |
|---|---:|---|
| **M2.54 DAgger 去BC 最佳** | **A–E×3seed 135/135、均59.62步**（总8049，56–66） | studio默认；**规划时不加载M2.41 BC**；训练用M2.49专家标签DAgger；D/E零样本 |
| **M2.49 BC top2 最快** | **135/135、均57.64步**、plan均6.6ms | 规划时使用M2.41 BC top2候选/先验；top3=134/135，top2是稳定边界 |
| **M2.12 单方块正式最佳** | **21/21、486总步** | 状态JEPA+beam MPC；23维状态；单方块，非多物体/视觉 |
| M2.53 去BC（BC专家DAgger） | 135/135、均61.81步 | M2.54之前一步 |
| M2.46 多布局九物体JEPA预测 | D/E零样本一步NMSE **.0018–.0028**；H8 **.0040–.0070** | 对照persistence一步 .017–.019、H8 .0101–.0103；状态127→latent32；不是像素世界模型 |
| M2.50 实时节拍（M2.49控制器） | seed0 A/D/E **27/27**；640×480缓存Renderer **FPS19.82**、plan均6.42ms、render1.57ms | 不含Tk/IPC/视频编码；M2.54未做完整20Hz基准复测 |
| M2.55 再蒸馏 | seed0 45/45、均60.04步 | 未比M2.54 seed0 59.87更快→到平台，停止加轮 |
| **M3.0a 简化直立4自由度臂** | **脚本IK抓取A–E 45/45**、抬升81.6–108.3mm、8接触 | **仅机械/IK验证，不是学习策略**；未采数据/未训练；无真机 |

实时软件实测：**M2.54 E/target0 59步、gain81.7mm、8接触、plan均5.10ms、规划不加载BC**；studio单测 **9/9**，环境自检 PASS。

## 2. 软件：两个板块

桌面快捷方式：**`RuthlessGrasp`**（实时交互软件）与 **`RuthlessGrasp 训练`**（模型训练软件）。代码共享 `experiments/studio/`；文件夹入口见 [实时交互/README.md](实时交互/README.md)、[模型训练/README.md](模型训练/README.md)。

### 2.1 实时交互软件 `RuthlessGrasp`

- **真 MuJoCo 实时闭环、每步重新规划、不是回放**；Tkinter界面，画面896×672持久Renderer，支持开始/暂停/继续/终止/强制重规划、文字/结构化指令→GoalSpec、候选/beam/plan_ms/显存/gain/contacts显示、录GIF/导出JSON。
- **五种实时模式（真实标签）**：
  1. **`[真JEPA·九物体·去BC最佳] M2.54 DAgger GRU`（默认）**：127维状态→M2.46 encoder/predictor→M2.54 GRU（隐状态跨步，首步top2候选/先验）→M2.47先验+readiness→H3/B8 beam→真MuJoCo；规划不加载BC；训练用M2.49专家标签。
  2. **`[真JEPA·九物体·去BC旧] M2.53 DAgger GRU`**：BC专家DAgger版本，135/135、61.81步。
  3. **`[真JEPA·九物体·BC top2] M2.49`**：最快57.64步；使用M2.41 BC top2。
  4. **`[真JEPA·单方块] M2.12 在线beam证据舱`**：21/21、486步。
  5. **`[视觉+规则·非JEPA] 随机1物体→入篮MVP`**：M2.25b固定六类视觉分类+规则IK+手写放置；**不是世界模型规划**。
- 启动：`.\.venv\Scripts\python.exe -m experiments.studio.app`
- 实测9个单测（含M2.54 E/target0 59步复现）通过：`.\.venv\Scripts\python.exe -m unittest experiments.studio.test_studio -v`

### 2.2 模型训练软件 `RuthlessGrasp 训练`

- 真 PyTorch 训练界面：实时曲线、`metrics.jsonl`、`latest.pt`/`best.pt`/`manifest.json`；输出在 `experiments/m2_sim/runs/train_visual|train_world`（本地ignored）。
- 两个训练任务：
  - **六类视觉识别（M2.25b）**：固定预设、单物体裁剪、image-hash切分（**非轨迹隔离**）；只做分类，不是世界模型。
  - **九物体一步世界模型（M2.42）**：state127+action5→Δstate的普通MLP；D未见布局ΔMSE .0327–.0332 vs persistence .0994；**能预测但规划失败（M2.43/44），未接实时**。
- **训练监督页的world曲线是M2.42研究demo，不是正式M2.46 JEPA，也不是M2.54**；正式M2.46/M2.54看下方报告。训练曲线若过拟合（1500ep demo best .01865@325、最终val .11767）请取 `best.pt`，不要用 `latest.pt`。
- 启动：`.\.venv\Scripts\python.exe -m experiments.studio.train_app`
- 命令行训练：`.\.venv\Scripts\python.exe -m experiments.studio.train_worker --task world --epochs 100 --seed 0`（或 `--task visual`）
- 训练页可打开：M2.54原生viewer、M2.49、M2.53、M2.12、M3.0a直立臂预览；训练三件套=M2.54 viewer + 训练软件 + 原版PowerShell训练台。

> 真机边界：当前软件只连 MuJoCo 仿真，**没有真机SDK/ROS2/标定/安全急停适配**；上真机需要厂商控制器+示教器/专业软件做实时安全控制，本软件只能作为上层目标/策略/监督，需另写硬件后端、标定与安全接口。旧平面臂权重/状态不能直接迁直立臂/6轴。

## 3. 快速运行/验证

```powershell
cd "D:\deepseek harness workplace\usually\世界模型JEPA-Grasp"
$env:PYTHONPATH=(Get-Location).Path
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe -m experiments.studio.app
.\.venv\Scripts\python.exe -m experiments.studio.train_app
.\.venv\Scripts\python.exe -m unittest experiments.studio.test_studio -v
# M3.0a 直立臂脚本IK抓取检查（仅机械验证）
.\.venv\Scripts\python.exe -m experiments.m3_upright.upright_arm --layout A
# M3.0a 原生预览窗口（脚本IK循环；不是学习策略）
.\.venv\Scripts\python.exe scripts\watch_m3_0_upright.py
```

M3.0a模型：`experiments/m3_upright/upright_arm.py` / `upright_arm_scene.xml`；报告：[M3_0_简化直立机械臂建模报告.md](reports/M3_0_简化直立机械臂建模报告.md)。
预览：[m3_0_upright_preview.png](reports/m3_0_upright_preview.png)；脚本：`scripts/upright_arm_preview.py`。

## 4. 世界模型能预测什么、不能预测什么

- **能**：给当前127维状态+5维动作→预测未来潜表征/下一状态（M2.46 JEPA）；给状态+goal xy→readiness/lift成功概率（M2.47）；用beam展开H步比较候选动作。
- **不能/未验证**：像素/相机图像预测；任意新物体/尺寸/颜色/形状；六类随机多物体检测；分篮/放置；直立臂训练策略；真机；无监督学习。
- 当前模块关系：**M2.46 JEPA encoder/EMA/predictor** → **M2.47 prior/readiness** → **M2.54 GRU**（首步候选/先验）；**M2.49**仍最快但规划时用M2.41 BC top2；低层IK/夹爪/阶段执行器手写；不是CEM/RL/端到端电机控制。

## 5. 最新研究路线与负结果（2027-01-02 摘要）

- M2.46：A/B/C训练，D/E零样本；一步/H8动作预测优于persistence/动作打乱。是后续九物体JEPA规划的基础。
- M2.47：潜动作先验+readiness+beam；M2.48：BC top2信任域，成功108/108；M2.49：加入E布局→五布局135/135、57.64步；plan均6.6ms。
- M2.50：抽出多物体实时控制器；缓存Renderer把渲染43ms→1.57ms、FPS19.82；原每帧重建Renderer是卡顿根因。
- M2.51：无记忆goal-latent先验，BC-free **0/27**（阶段边界卡approach）；M2.52：GRU只在teacher轨迹训练，BC-free **5/27**（A5/9，D/E0/9）；离线acc .957–.969≠会闭环。
- **M2.53**：BC专家DAgger（GRU自己跑A/B/C，专家标它访问的状态）→BC-free135/135、61.81步；**M2.54**：M2.49专家DAgger→135/135、59.62步。训练仍用专家标签；只有规划时不加载BC。
- M2.55再蒸馏无提升→平面臂冻结；下一步M3.0b。

> **重要边界**：当前只在**同尺寸同色9物体、A–E五布局、goal xy给定、状态输入**下验收；不是无监督/纯JEPA；无六类随机视觉、无九物体入篮、无直立臂训练策略、无真机。M2.25b六类视觉是固定预设单物体MVP，不是世界模型。不得把它们说成已实现的分拣系统。

## 6. 直立臂 M3.0a → 下一步 M3.0b

- 已建 **4自由度直立串联臂**（`base_yaw`+`shoulder`+`elbow`+`wrist`俯仰）+ 双指滑动夹爪；肩高0.42m、上臂0.48m、前臂0.42m、掌心→指尖0.192m；`nq69 nv60 nu6`。
- 验证：IK/FK掌心位置误差~10⁻¹²mm；脚本IK抓取 A–E 五布局 **45/45**、抬升81.6–108.3mm、8接触、xy误差≤3.13mm；独立XML可由MuJoCo3.17加载。**没有训练JEPA/策略**；无腕roll/yaw，连杆/palm不参与接触（简化）。
- **M3.0b**：确认简化直立模板几何→新状态/动作schema→A/B/C教师轨迹+4动作反事实分支→新JEPA→新prior/readiness→BC/DAgger GRU→同A–E×3seed验收→实时节拍。旧M2.54权重不能直接迁。

## 7. 文档导航

- 最新权威状态：[reports/当前项目状态总览_2027-01-02.md](reports/当前项目状态总览_2027-01-02.md)
- 最终交接：[reports/项目收尾与交接_2027-01-02.md](reports/项目收尾与交接_2027-01-02.md)
- 软件使用指南：[reports/模型训练与实时交互指南.md](reports/模型训练与实时交互指南.md)、[实时交互/README.md](实时交互/README.md)、[模型训练/README.md](模型训练/README.md)
- 平面臂最新报告：[M2.54/M2.55 DAgger蒸馏报告](reports/M2_54_M2_55_M2.49专家DAgger蒸馏报告.md)、[M2.53 DAgger报告](reports/M2_53_DAgger无BC潜空间规划报告.md)、[M2.46 JEPA报告](reports/M2_46_反事实多布局JEPA报告.md)、[M2.49](reports/M2_49_五布局信任域与延迟报告.md)、[M2.50](reports/M2_50_实时节拍基准报告.md)
- 直立臂：[M3.0a报告](reports/M3_0_简化直立机械臂建模报告.md)、[实验说明](experiments/m3_upright/README.md)
- GitHub简介更新记录：[reports/GitHub项目简介_2027-01-02.md](reports/GitHub项目简介_2027-01-02.md) · 阶段JSON：[reports/stage_final_status_2027-01-02.json](reports/stage_final_status_2027-01-02.json)
- 执行日志：[执行日志.md](执行日志.md) · 学习规划日志：[学习规划日志.md](学习规划日志.md) · 协作约定：[AGENTS.md](AGENTS.md)
- **历史归档**：[旧README全文（M0→M2.15及更早）](reports/README_历史归档_2027-01-02.md) · 旧总盘点（2027-01-01）与阶段收尾（2027-01-01）仅历史快照；其中“当前进度/下一步”已过时
- 旧本地网页（M1.2模型实验室/旧M0→M2.10面板）：仅历史展示，链接与数据不代表最新状态；最新看本README、总览与报告

## 8. 目录速览

| 路径 | 作用 |
|---|---|
| `experiments/studio/` | 实时交互/训练软件（app/engine/train_app/train_worker、M2.49/M2.53/M2.54 live控制器） |
| `experiments/m2_sim/` | 平面臂MuJoCo环境、数据采集、JEPA/BC/prior/value/DAgger训练与beam规划代码 |
| `experiments/m3_upright/` | **M3.0a简化直立4自由度臂** MJCF、IK、预览（未训练） |
| `scripts/` | 训练检查、直播窗口、预览、工具脚本 |
| `reports/` | 报告、JSON结果、预览图、历史归档 |
| `experiments/m2_sim/data|runs` | 本地数据/权重（Git ignored；不在GitHub） |
| `模型训练/`、`实时交互/` | 两个桌面入口板块（快捷方式/说明/训练台） |

**当前状态：平面臂最终最好已冻结（M2.54 去BC 135/135、59.62步；studio默认）；M3.0a直立臂模型已建、脚本IK45/45，未训练。下一步M3.0b：确认简化直立几何→新数据/新训练。**
