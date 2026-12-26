# M2.0 仿真器选型记录：选择 MuJoCo 3.17.0

**日期：** 2026-12-26
**范围：** M2 的第一小步（仿真器可行性/落地），不是 M2 抓取闭环完成。

## 候选与实测

| 候选 | 在本机实测 | 结论 |
|---|---|---|
| PyBullet 3.2.7（`pip install pybullet==3.2.7`） | PyPI 给的是源码包 sdist（80.5MB），pip 在 Windows 上安装 build dependencies/编译阶段长时间无输出（>10分钟），构建环境停在 setuptools；未找到可用 MSVC/cmake 构建工具；取消安装并清理 `pip-build-env-*` | **本次不选**，不让环境搭建继续阻塞 |
| **MuJoCo 3.17.0** | 有官方 cp311-win_amd64 预编译 wheel（16,172,427 bytes）；`pip install` 曾卡在依赖下载，改为直接 curl 该 wheel + `pip install --no-deps` 成功。渲染另装 `glfw==2.11.1`、`PyOpenGL==4.0.0` 预编译轮后 `Renderer` 可导入；CPU 物理与 OpenGL 截图均跑通 | **选用** |

## 为什么选 MuJoCo 做下一小步

- 轻量、Windows/Python3.11 有轮子，CPU即可跑（本机3个1500步仿真每个约0.013s含循环/记录）；不占8GB显存的训练资源。
- 支持自定义 MJCF 与 OpenGL经典渲染；可复现随机种子、保存状态/图像。
- 先自建最小2连杆臂做到达基线，变量可控；等基线通过后再加夹爪、物体、接触与抓取任务。

## 当前安装证据

- 项目 `.venv`：`mujoco==3.17.0`、`glfw==2.11.1`、`PyOpenGL==4.0.0`；已加入 [requirements.lock.txt](../requirements.lock.txt)。
- 访问依赖小包时 pip 再次卡住;改由PyPI JSON取wheel URL、curl下载并 `pip install --no-deps` 成功；日志 `logs/m2_install_mujoco.log`（早先pipeline未完整，实际成功以import/render/测试为准）、`logs/m2_install_pybullet.log` 记录失败尝试。
- 无 GPU显存占用声明；MuJoCo物理是CPU。此选择只为本机最小实验，不是“MuJoCo一定优于PyBullet”的普遍结论。

## 边界

M2.0只做**脚本IK到达**（无模型评分、无夹爪/物体抓取、无RL），下一步M2.1才增加抓取对象与接触。暂不采购真机/相机/云GPU，不装ROS2。
