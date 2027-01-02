# M3.0a 简化直立4自由度机械臂（MuJoCo MJCF）

> 2027-01-02 · 没有具体真机型号时的**自建直立臂模板**。
> 这是机械结构/IK/脚本抓取验证，**不是训练好的JEPA策略，也不是真机模型**。

## 它是什么

- **4自由度直立串联臂**：`base_yaw`（底座绕z旋转）→ `shoulder`（肩俯仰）→ `elbow`（肘俯仰）→ `wrist`（腕俯仰）
- **双指平行夹爪**：`finger_left_joint` / `finger_right_joint`（两个滑动关节，0~0.046m）
- 肩/肘/腕的铰链轴是 `0 -1 0`；正角度把局部+x抬向+z
- 腕关节把工具（局部+x）压到正下方，适合桌面从上往下抓
- 固定在底座；9个同尺寸方块（半边长0.035m）在同一张桌上；沿用 M2.35 的质量/摩擦网格与布局 A–E

## 几何参数（米）

| 项目 | 数值 |
|---|---:|
| 肩关节高度 z | 0.42 |
| 上臂长度 L1 | 0.48 |
| 前臂长度 L2 | 0.42 |
| 夹爪掌心到指尖 | `0.10+0.092=0.192` |
| home 掌心目标 | r=0.36, z=0.62 |
| approach 掌心 z | 0.300 |
| grasp 掌心 z | 0.208 |
| lift 掌心 z | 0.325 |
| 闭合指控 | 0.038（左右各） |
| 质量/摩擦（九方块） | 0.035/0.06/0.10 kg；0.6/1.4/2.0 |

MJCF统计：`nq=69, nv=60, nu=6, njnt=15, ngeom=19`（其中9个方块是freejoint，共63 qpos；机械臂6个qpos=4铰链+2手指）。

## 文件

- `upright_arm.py`：生成MJCF、解析IK、home/阶段控制、IK/FK检查、脚本抓取检查
- `upright_arm_scene.xml`：A布局独立MJCF场景（可直接 `mujoco.MjModel.from_xml_path(...)`）
- `scripts/upright_arm_preview.py`：离屏预览（home + 脚本抬起target0）
- `scripts/watch_m3_0_upright.py`：原生MuJoCo可见演示窗口（循环脚本抓A布局九物体）
- 结果：`reports/m3_0_upright_arm_summary.json`、`reports/m3_0_upright_arm_check*.json`
- 图：`reports/m3_0_upright_preview.png`
- 报告：`reports/M3_0_简化直立机械臂建模报告.md`

## 运行

```powershell
cd "D:\deepseek harness workplace\usually\世界模型JEPA-Grasp"
$env:PYTHONPATH=(Get-Location).Path
.\.venv\Scripts\python.exe -m experiments.m3_upright.upright_arm --layout A --xml-out experiments\m3_upright\upright_arm_scene.xml
.\.venv\Scripts\python.exe scripts\upright_arm_preview.py
.\.venv\Scripts\python.exe scripts\watch_m3_0_upright.py
```

## 已验证

- IK/FK：A–E五布局每布局9物体×approach/grasp两个目标，共90个目标检查；全部可达，最大位置误差 ~10⁻¹²mm（指掌心）
- 脚本教师抓取（**只是机械/IK sanity check，不是学习**）：A–E五布局 **45/45**；抬升81.6–108.3mm；最少8接触；最终xy误差≤3.13mm
- 独立 `upright_arm_scene.xml` 可由MuJoCo 3.17加载，qpos有限
- 原生窗口日志：`MuJoCo : M3.0 simplified upright 4-DOF arm - layout A`

## 边界（重要）

- 没有训练世界模型/策略；当前只用手写解析IK+固定阶段
- 4自由度、没有腕部roll/yaw独立自由度；只能是竖直下抓，不适合任意6D姿态
- 所有手臂连杆/palm设置了 `contype=0`（不参与接触），只保留手指/方块/桌面碰撞；为简化模板，不是完整碰撞模型
- 质量/惯性/摩擦/电机kp为仿真简化值；没有真实相机标定/真机驱动
- 方块仍是同尺寸同色9个；goal xy给定；无视觉/无篮/无真机

## 下一步（M3.0b）

1. 确认这个简化直立臂是否作为M3.0基线（用户可在界面看，或发真机型号/URDF后再对齐）
2. 定新的状态/动作 schema（4铰链+2手指；新增直立臂坐标/限位）
3. 用同一套4技能（approach/descend/close/lift）采教师轨迹A/B/C + 反事实分支 → 新JEPA → 新prior/readiness → DAgger GRU
4. 不搬M2.54旧权重：关节数/运动学/状态维数全变了
