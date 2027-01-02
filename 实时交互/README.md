# 实时交互 板块

> **最新（2027-01-02 晚，收尾）：** 软件默认已接 **M2.54 去BC最佳九物体真JEPA**（A–E×3seed 135/135、均59.62步；M2.49专家DAgger；规划不加载BC）；M2.53/M2.49保留可选；M3.0a简化直立4自由度臂仅脚本IK45/45、未训练。下一步M3.0b新数据/训练。完整状态：[当前项目状态总览](../reports/当前项目状态总览_2027-01-02.md) · [项目收尾与交接](../reports/项目收尾与交接_2027-01-02.md)。

> 位置：`世界模型JEPA-Grasp/实时交互/` · 与 [模型训练](../模型训练/README.md) 并列的两个板块之一。
> 本文件夹放入口与说明；程序本体在 `experiments/studio/`。

## 快速打开

- 双击 **`RuthlessGrasp.lnk`** → `RuthlessGrasp 实时交互软件`（默认 **M2.54 去BC最佳 九物体真JEPA规划**）
- 桌面同款快捷方式；训练时另开模型训练板块的软件/PowerShell/仿真即可，主软件会自动更新。
- 支持 5 种实时模式（标签写清真实范围）：
  1. **`[真JEPA·九物体·去BC最佳] M2.54 DAgger GRU`**（最新，默认）
     - 九物体→M2.46 z32→M2.54 DAgger GRU（M2.49专家蒸馏，隐状态跨步）→M2.47 prior/readiness→H3/B8→真实MuJoCo；**规划不加载BC**
     - A–E×3seed **135/135**、均59.62步；studio E target0 **59步**、gain81.7mm、8接触、plan均5.10ms；训练用M2.49专家DAgger标签；不是无监督/纯JEPA，无视觉/无篮
  2. **`[真JEPA·九物体·去BC旧] M2.53 DAgger GRU`**（可选）：
     - 九物体127维状态→M2.46 encoder/predictor→M2.53 DAgger GRU（z32+goal→隐状态跨步，给首步top2候选/先验）→M2.47 latent prior+readiness→H3/B8 beam→真实MuJoCo重规划
     - **规划器不加载M2.41 BC**；训练用BC专家标签DAgger；A–E×3seed **135/135**（D/E零样本）、均61.81步；studio E target0 **62步**、gain81.7mm、plan均6.89ms
     - 边界：仍是同尺寸九物体、goal xy给定、低层IK手写；训练依赖BC专家标签；无视觉/无篮；非纯JEPA
  3. **`[真JEPA·九物体·BC top2] M2.49 信任域规划`**（可选，最快57.64步）
     - 九物体 127维状态 → M2.46 encoder/predictor → M2.41 BC top-2 候选 → M2.47 latent prior + readiness value → H=3/B=8 latent beam → 选首动作 → 真 `mj_step` → 重新观测/重规划
     - 布局 A–E、目标 0–8、模型 seed 0–2
     - 官方 A–E **135/135**；E 未见布局 **27/27**；均 57.64步；plan 均值 6.6ms/p95 11.2ms（M2.50 缓存Renderer后 19.82fps 端到端）
     - 边界：同尺寸九物体、goal xy 给定、依赖 BC top2 先验、低层 IK 手写；**不是纯JEPA、无视觉/六类/篮子**
  4. **`[真JEPA·单方块] M2.12 在线beam证据舱`**：单方块 23维→z16→M2.11预测/M2.10价值/先验→beam；官方 21/21、486步；无视觉无篮
  5. **`[视觉+规则·非JEPA] 随机1物体入篮MVP`**：M2.25b 视觉分类 + 规则IK抓取 + 手写放置三色篮位；六类固定预设、颜色随类别、姿态对齐；scripted 12/12 vs random 0/12；**不是世界模型规划，也没有九物体入篮**
- 左侧两板块分组：**模型训练**（训练监督） / **实时交互**（实时控制、项目进程）
- **项目进程**：旧网页 M0→M2.12 的 27 个里程碑 + `执行日志.md` 按编号实时最新记录（已能看到 M2.49/M2.50），每2秒自动刷新；可打开完整旧网页
- **模型训练**页：1秒自动刷新真实训练曲线/读数；显示项目最新里程碑；可打开训练软件、原版 PowerShell 训练台、M2.54 原生 MuJoCo 仿真（另保留 M2.53/M2.49）、M3.0a直立臂预览、训练三件套一键开
- 每次读取最新训练 metrics / 执行日志 / 旧网页数据；每步动作都从当前真实 MjData 重新计算，**不读回放 trace**
- 画面 896×672（持久 FrameRenderer，约 1–2.4ms/帧），窗口约1880×1170，Microsoft YaHei UI / Cascadia Mono

## 九物体抓取与入篮到哪一步

| 阶段 | 状态 | 证据 |
|---|---|---|
| 九物体**抓取 + 抬起** | ✅ 已实现并实时接入 | M2.54去BC最佳：五布局×3seed **135/135**、均59.62步、studio E target0 59步、规划不加载BC；M2.53 135/135/61.81步；M2.49 top2 135/135/57.64步；gain80–91mm、8接触 |
| 九物体**入篮** | ❌ 未实现 | M2.49 没有篮筐/目标颜色/视觉；只到抓取抬升与goal xy |
| 单物体**入篮** | ✅ 规则MVP（非JEPA） | 随机1物体→三色平垫篮位；scripted 12/12、random 0/12；无视觉世界模型规划 |
| 多物体视觉/六类/随机颜色偏航 | ❌ 未实现 | 目前九物体同尺寸同色；视觉分类只用于单物体MVP |
| 真JEPA闭环 | ✅ M2.49 多物体（带BC top2先验）/ M2.12 单方块 | M2.49 依赖 BC候选+先验，不是纯JEPA |

详见 [reports/九物体抓取与入篮_现状与下一步.md](../reports/九物体抓取与入篮_现状与下一步.md)。

## 程序入口

```powershell
cd "D:\deepseek harness workplace\usually\世界模型JEPA-Grasp"
.\.venv\Scripts\python.exe -m experiments.studio.app
.\.venv\Scripts\python.exe -m unittest experiments.studio.test_studio -v
```

代码：`experiments/studio/app.py`、`engine.py`、`m249_live.py`、`jepa_live.py`、`mvp_policy.py`、`scenes.py`、`monitor.py`、`train_app.py`；M2.54原生窗口：`scripts/watch_m2_54_policy.py`；M2.53/M2.49脚本保留。M3.0a：`scripts/watch_m3_0_upright.py`（仅脚本IK机械验证，不是Policy）。
