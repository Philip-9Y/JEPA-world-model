# DEMO 报告：独立模型训练软件 + 实时交互控制软件（Tkinter + 真实MuJoCo，不是回放）
**日期：** 2027-01-02
**位置：** `experiments/demo/`
**入口：**
- 模型训练软件：`.\.venv\Scripts\python.exe -m experiments.demo.train_app`
- 实时交互软件：`.\.venv\Scripts\python.exe -m experiments.demo.app`
- 命令行训练：`.\.venv\Scripts\python.exe -m experiments.demo.train_worker --task visual --epochs 40 --seed 0`
- 离线评测：`.\.venv\Scripts\python.exe -m experiments.demo.eval_worker --mode both --n 12 --seed-start 50001 --visual-ckpt experiments\m2_sim\runs\demo_train_visual\best.pt --out reports\demo_mvp_eval.json`
- 测试：`.\.venv\Scripts\python.exe -m unittest experiments.demo.test_demo -v`

> **选型说明：** 计划推荐 PyQt6，但 PyQt6 安装在本机卡住 >6 分钟；第一版改用 **Python 自带 Tkinter**，无新增第三方依赖。实时引擎在后台线程（`LiveEngine`），UI 线程只显示最新帧；后续可把同一接口换到 PyQt6/多进程。
> **M2.46/M2.47** 是另一个并行推进的研究结果，**没有接入本软件**；本软件的真JEPA实时模式接的是 **M2.12**（唯一已有官方闭环证据的推理链）。

## 1. 两个软件分别做什么

### 1.1 模型训练软件（`train_app.py`）
- 真实 PyTorch 训练；不用回放。
- 两个任务可切换：
  1. **六类视觉识别**（M2.25b ObjectEncoder，128×128 物体中心图）：训练数据 `experiments/m2_sim/data/m2_25_objectcentric_rgb.npz`，576 张，`train_mask` 462 / test 114。**旧数据是 image-hash 80/20 切分，不是按轨迹隔离；只能当识别器，不能当新物体泛化证据。**
  2. **九物体一步世界模型**（M2.42 结构）：A/B/C 布局训练、D 布局验证；state127+action5→Δstate127；只做一步预测，**未接实时规划**（M2.43/44已失败）。
- 每 epoch 写 `metrics.jsonl`，保存 `latest.pt` 和 `best.pt`、`manifest.json`、`result.json` 到 `experiments/m2_sim/runs/demo_train_visual/` 或 `demo_train_world/`；不覆盖 M2.x 正式 checkpoint。
- 实测：
  - 视觉：40 epoch，best@14 `val_acc=1.000, macroF1=1.000`；checkpoint 可被实时软件加载；六类×3个新场景 seed 18/18 正确。
  - world：100 epoch，D布局 `val_D ΔMSE .03318` vs persistence `.09936`。
- 训练软件不加载实时控制；与实时软件是两个独立入口。

### 1.2 实时交互软件（`app.py`）
界面真实标签（永远显示在顶部）：
- **模式① 真JEPA证据舱 · M2.12 单方块**
  绿色标签：状态23→编码器z16→M2.11 predictor展开 H=3/B=8→M2.10 value/先验→选首动作→真实MuJoCo执行→重新观测/重规划；**单方块、无视觉、无篮子**。
  逐决策显示：`gate_choice/chosen/changed_from_gate/best_sequence/best_sequence_score/best_terminal_v/z16头8/plan_ms/actual_gain/actual_xy_error/actual_contacts`；**不显示“预测距离”**（无训练好的latent读头，不伪造）。
- **模式② 随机1物体入篮MVP · 视觉+规则（非JEPA）**
  黄色标签：128×128物体中心图→M2.25b视觉分类；M2.1规则IK/阶段抓取；新写的放置轨迹；三色篮位（平垫，不是带壁篮）；**单物体、固定六类预设、颜色跟类别绑定、姿态对齐夹爪**。
  显示：识别类别+置信度、当前阶段、gain/contacts/bin_error、失败码（`MISCLASSIFIED/NOT_GRASPED/SLIPPED/NOT_LIFTED/WRONG_BIN/TIMEOUT/ABORTED/NO_TARGET`）、规划/规则耗时（JEPA有真实plan_ms；MVP规则为0）。
- **真正不是回放的对策：**
  - 控制路径只调用 `M212LiveController.choose_action(state)` 或 `MvpRulePolicy.step(...)`；**不读取任何 reports trace**。
  - 历史回放脚本 `scripts/watch_m2_12_mujoco.py` / `scripts/live_dual_view.py` 没有接进本软件控制路径。
  - 结果 JSON 记录每步 `source`、`state_hash`（JEPA）、`decision`、`plan_ms`、真实轨迹；可复现。
- 交互：随机生成物体；文字指令（如“把红色方块放进B篮，速度0.05”）→ `GoalSpec`；类别/篮/速度/优先级结构化输入；开始/暂停/继续/终止/强制重新规划；改目标篮；速度倍率；手动接管（关节点动：肩/肘/升/夹爪）；连续测N次（规则）；规则vs随机对比；导出JSON；录GIF；加载视觉最新/最佳；打开旧网页实践记录。

## 2. 实测证据

| 检查 | 结果 |
|---|---|
| unittest `experiments.demo.test_demo` | **5/5 通过**（指令解析、场景+分类、规则闭环、真JEPA在线单回合、短评估） |
| 真JEPA在线（`M212LiveController`，CUDA） | target seed0：**13步成功**，gain 6.46cm，xy0.86cm，8接触，mean plan 21.27ms（p95 68.22ms），wall0.30s；heldout target8：**24步成功**，gain6.60cm，mean plan10.17ms（p95 13.26ms），wall0.27s。官方M2.12仍是21/21、486步 |
| MVP随机1物体脚本评测（新seed 50001–50012，六类、A/B/C篮轮换） | **12/12 成功**，全 `OK`；识别置信度 0.954–1.000；每局146决策（headless实际约0.24–0.52s；带20Hz渲染/GIF约10s） |
| 随机动作基线（同12个seed） | **0/12**，失败 `WRONG_BIN`×12 |
| 视觉训练（`demo_train_visual`） | 40ep，best@14 val_acc1.000/macroF1 1.000；latest=epoch40，best=epoch14；六类×3 seed分类18/18 |
| world训练（`demo_train_world`） | 100ep，D `val_D ΔMSE .03318` vs persistence `.09936`；best@100 |
| 引擎实时测试（`LiveEngine`） | 预览→识别（small_light）→开始→暂停（停在决策11/12边界）→继续→成功146；JEPA seed0 13步成功；手动接管/改篮/终止无异常；手动移动后规则阶段可能失败（真实行为，需重置/重新开始） |
| 样例文件 | `reports/demo_examples/`：MVP/JEPA成功JSON+GIF，规则/随机12局JSON，JEPA在线复现JSON，训练manifest/metrics/result |

**失败原因/边界：**
- 规则MVP最初 `small_light` 在搬运中 `SLIPPED`：把该物体夹紧目标从 half+.003 调到 half+.005，并延长 hold/to_bin/lower_bin 后 5/5 通过；`unseen_small_slippery` 调到 half+.004 后 12局全过。调参是规则层的，不是世界模型。
- 桌面手动接管期间，MVP规则策略暂停推进阶段；手动把方块/夹爪挪动后交还自动可能抓空（例如测试得到 `NOT_GRASPED`）；需要重置或重新生成。JEPA模式手动后会按当前真实状态重新规划。
- 视觉分类器在**旧128px图像hash切分**上100%，但**不干净**；MVP的随机位置/篮位是新seed，不是新物体类别；颜色/姿态未随机。
- 软件里的“对比”只对 MVP 做规则 vs 随机；没有“视觉+世界模型规划”在同一六类场景的对照（目前不存在该能力）；M2.12真JEPA只在单方块状态场景单独运行。
- 录像是 **GIF**（Pillow，本机无cv2/imageio/ffmpeg）；不是MP4。显存显示为当前进程CUDA allocated；训练软件用CUDA，实时MVP分类器用CPU（所以MVP显示0）。
- 当前进程内是 **线程** worker，不是计划里的多进程；UI不卡但共享GIL/进程。PyQt6安装失败后采用Tkinter。
- `latest.pt/best.pt` 目前只对视觉训练任务自动对接实时软件；world训练产物未接规划器。

## 3. 文件清单

```
experiments/demo/
  __init__.py
  schema.py          GoalSpec / FailureCode / ResultRecord / RunManifest
  commands.py        中文/英文简单解析 → GoalSpec；结构化目标
  scenes.py          M2.12单方块场景；随机1物体+三色篮位场景；真实MuJoCo渲染；128px物体中心相机
  perception.py      M2.25b ObjectEncoder加载/128图分类
  jepa_live.py       从M2.12抽出的单步在线选择（不跑整回合、不读trace）
  mvp_policy.py      规则抓取+放置状态机（非世界模型）
  engine.py          后台实时引擎（线程）：pause/resume/stop/replan/bin/speed/manual/jog/GIF/JSON
  app.py             实时交互桌面软件
  eval_worker.py     随机1物体 N次 scripted/random 对照
  train_worker.py    独立训练CLI（visual/world）：latest/best/metrics/manifest
  train_app.py       模型训练桌面软件（实时曲线）
  test_demo.py       5个冒烟测试
```
其他：
- `experiments/m2_sim/runs/demo_train_visual/{latest.pt,best.pt,metrics.jsonl,manifest.json,result.json}`（ignored，本地）
- `experiments/m2_sim/runs/demo_train_world/...`（ignored）
- `reports/demo_examples/`（已提交样例）
- `reports/demo_live_results/`、`reports/demo_live_recordings/`（运行时产物，已ignore；当前窗口内结果仍在本机）

## 4. 当前窗口
- `JEPA-Grasp · 实时交互控制台（不是回放）`：已打开，自动随机生成预览（用 `demo_train_visual/best.pt`），用户从任务栏最大化/操作。
- `JEPA-Grasp · 模型训练软件（真实PyTorch训练，不是回放）`：已打开（用户已最小化到任务栏）。
- 没自动移动/恢复任何窗口。
