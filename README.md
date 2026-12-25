# 世界模型 JEPA-Grasp

一个从零起步、以仿真闭环为先的机械臂抓取项目：用 JEPA 式的潜空间预测，让机械臂在行动前先预测动作后果，再选择动作、执行、重新观测和重新规划。

GitHub 仓库：<https://github.com/Philip-9Y/JEPA-world-model>

项目愿景、范围边界与 M0–M4 阶段门槛见 [项目立项书](JEPA机械臂抓取项目立项书.md)。

## 当前进度

- **M0 环境就绪：通过（2026-12-25）**
  - 项目虚拟环境：Python 3.11.9，位于 `.venv/`
  - PyTorch：`2.16.0+cu134`，CUDA 构建为 13.4，可用 GPU 为 RTX 4060 Laptop GPU（8GB）
  - NumPy：`2.4.6`
  - 实际 GPU 矩阵乘与反向传播检查通过
  - 详细证据见 [M0 环境检查报告](reports/M0_环境检查报告.md)
- **下一步：M1 最小动作条件 JEPA 示例（尚未开始）**
- **M1 开跑前准备与详细行动计划（2026-12-25 更新）：** 见 [执行日志](执行日志.md) 的 #04 与 [学习规划日志](学习规划日志.md) 的 #04。

## 项目日志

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
| `reports/` | 每个阶段的检查/实验报告与机器可读结果 |
| `scripts/` | 可直接运行的小脚本；当前只有环境检查 |
| `logs/` | 安装和检查日志 |
| `requirements.lock.txt` | 当前虚拟环境的完整版本锁定清单 |
| `.venv/` | 本项目的独立 Python 环境（已被 Git 忽略） |
| `.wheelhouse/` | 离线安装备份（已被 Git 忽略） |

## 下一步（M1）

暂不安装仿真器、ROS 或购买任何硬件。M1 先在一个简单可控的玩具场景里做小型“动作条件预测”实验：观察 → 编码成潜表征 → 给定动作预测未来的潜表征，并与“状态不变”“忽略动作”的基线比较。
