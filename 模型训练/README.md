# 模型训练 板块

> **最新（2027-01-02 晚，收尾）：** 平面臂当前最好已冻结：M2.54去BC 135/135、均59.62步（M2.49专家DAgger；规划不加载BC）；M2.49最快135/135、57.64步；M2.55无提升。**studio默认已接M2.54**（M2.53/M2.49可选）；M3.0a简化直立4自由度臂模板已建（脚本IK45/45，未训练）。下一步M3.0b重采/重训。完整状态：[当前项目状态总览](../reports/当前项目状态总览_2027-01-02.md)。

> 位置：`世界模型JEPA-Grasp/模型训练/` · 与 [实时交互](../实时交互/README.md) 并列的两个板块之一。
> 入口仍运行 `experiments/studio/` 的代码；本文件夹放**入口、说明和原版训练工具**。

## 快速打开

- 双击 **`RuthlessGrasp 训练.lnk`** → 真 PyTorch 训练软件（曲线、metrics、latest/best）
- 双击 **`启动原版PowerShell训练台.bat`** → 经典 PowerShell 训练监控窗口，实时跟随 `runs/train_visual|train_world` 与项目最新里程碑
- 双击 **`启动M2.54原生MuJoCo仿真.bat`** → 最新 M2.54 DAgger GRU 九物体真JEPA原生 MuJoCo 窗口（布局E，9目标循环；规划不加载BC；另保留M2.53/M2.49 bat）
- 训练页 `打开M3.0a直立臂预览` → 简化直立4自由度臂脚本IK机械演示（45/45；**不是训练好的策略**）
- 也可在**实时交互软件 → 模型训练**页里：`打开训练软件` / `打开原版PowerShell训练台` / `打开M2.49原生MuJoCo仿真` / `训练三件套一键开`

## 命令

```powershell
cd "D:\deepseek harness workplace\usually\世界模型JEPA-Grasp"

# 训练软件（GUI，真实 PyTorch）
.\.venv\Scripts\python.exe -m experiments.studio.train_app

# 命令行真实训练（写 runs/train_visual|runs/train_world；训练软件与主软件自动刷新）
.\.venv\Scripts\python.exe -m experiments.studio.train_worker --task visual --epochs 40 --seed 0
.\.venv\Scripts\python.exe -m experiments.studio.train_worker --task world --epochs 100 --seed 0

# 原版 PowerShell 训练监控（默认只跟随；加 -Start 才真的起一轮 train_worker）
powershell -NoExit -ExecutionPolicy Bypass -File scripts\studio_training_console.ps1 -Task visual

# M2.54 原生 MuJoCo 仿真（独立窗口；规划不加载BC；非回放）
.\.venv\Scripts\python.exe -u scripts\watch_m2_54_policy.py --layout E
# M3.0a 直立臂脚本IK机械预览（未训练）
.\.venv\Scripts\python.exe -u scripts\watch_m3_0_upright.py
```

## 两个训练任务

| 任务 | 内容 | 产物 |
|---|---|---|
| 六类视觉识别 `train_visual` | M2.25b 分类器（128×128）；给实时MVP用 | 40 epochs，val_acc=1.000、macroF1=1.000（best@14），新场景 18/18 |
| 一步世界模型 `train_world` | M2.42 九物体 A/B/C→D 一步预测（研究预测，**未接规划**） | 100ep D ΔMSE .03318 vs persistence .09936；另有 1500ep 持续训练记录在本地 runs |

产物目录（ignored，不覆盖正式 M2.x 权重）：`experiments/m2_sim/runs/train_visual/`、`.../train_world/`。
最新项目主线的 M2.46/M2.47/M2.49 权重仍在其正式 `runs/m2_4x_*` 目录；实时交互页的 **M2.49 模式**直接读这些正式权重。

## 和实时交互板块怎么联动

- 训练软件/命令行每写一个 epoch → 实时交互软件的**模型训练**页 1 秒内自动刷新曲线、latest/best；`加载最新/最佳视觉` 可加载进随机1物体MVP。
- **实时交互**页的 `项目进程` 每 2 秒读 `执行日志.md` + 旧网页里程碑 → 新研究/新阶段会自动出现（现在已能看到 M2.49/M2.50）。
- **M2.54 DAgger 去BC最佳** 已是实时交互默认模式（布局A–E、目标0–8、模型seed0–2；135/135、59.62步、规划不加载BC）；M2.53（61.81步）与M2.49 top2（57.64步）保留可选；它不是本轮 train_worker 的视觉/世界模型任务，而是加载 M2.46/M2.47/M2.41 正式权重实时规划。
- 当前状态：**平面臂当前最好已冻结：M2.54去BC 135/135、均59.62步（M2.49专家DAgger；规划不加载BC）；M2.49 top2最快135/135、57.64步；M2.55无提升。studio默认已接M2.54（M2.53/M2.49可选）；M3.0a简化直立4自由度臂模板已建（脚本IK45/45，未训练）；九物体入篮尚未实现；单物体入篮仍是视觉+规则MVP（非JEPA）**。

## 注意

- `train_worker` 默认写 `runs/train_visual|train_world`；`train_app` 已有训练在跑时不要同时开第二个同任务训练（会互相覆盖）。原版 PowerShell 训练台默认**只跟随**，不会偷偷重训。
- 不要手动删除 `runs/m2_46_*`、`runs/m2_47_*`、`runs/m2_41_*`：M2.49 实时模式需要。
- 详细指南：[reports/模型训练与实时交互指南.md](../reports/模型训练与实时交互指南.md)。
