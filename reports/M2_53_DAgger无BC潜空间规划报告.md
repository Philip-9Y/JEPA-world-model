# M2.53 报告：DAgger 把无BC潜空间GRU策略从5/27救到 **135/135（五布局×3seed）**；规划器不再加载BC
**日期：** 2027-01-02
**代码：** `train_m2_53_dagger_latent_gru.py`、`plan_m2_52_gru_beam.py --gru-ckpt ...`（M2.53用DAgger GRU；`experiments/studio/jepa_multi_live.py`仍是BC top2的M2.49主线）
**结果：** [seed0](m2_53_dagger_seed0_ae.json)、[seed1](m2_53_dagger_seed1_ae.json)、[seed2](m2_53_dagger_seed2_ae.json)、[DAgger训练记录](m2_53_dagger_gru_results.json)（seed1/2另见同目录文件）

## 1. 背景与做法
- M2.51无记忆goal-latent先验 BC-free **0/27**；M2.52带GRU但只在teacher latent轨迹上训练，BC-free **5/27**（A5/9,D/E0/9）。
- M2.53：**DAgger/on-policy**——让当前GRU自己跑A/B/C三布局，把它访问到的状态交给 **M2.41 BC专家**（BC隐状态逐步传递）标动作；把这些on-policy状态 + 原teacher序列一起重训GRU（2轮，seed0/1/2各自；100ep/轮）。
  - 训练数据只用A/B/C（27 teacher序列 + 27 DAgger访问序列/轮）。
  - DAgger结束后，**planner不加载M2.41 BC**；首步候选/先验只来自学出来的GRU（latent32+goalxy2→GRU64→4）；后续先验=M2.47 latent prior；dynamics=M2.46 predictor；value=M2.47 readiness；H3/B8/top2；真实MuJoCo逐步重规划。
  - 低层IK/夹爪执行器仍手写；仍是同批9同尺寸同色物体、5布局、goalxy给定；非纯JEPA/RL/视觉。

## 2. DAgger训练（只seed0/1/2各自）
| seed | round0 D_teacher_acc | round1 D_teacher_acc |
|---:|---:|---:|
| 0 | .962 | **.972** |
| 1 | .953 | **.957** |
| 2 | .975 | **.964** |
- 离线teacher准确率与M2.52相近，但**闭环行为明显改善**：M2.52 5/27 → M2.53 **135/135**（对照下节）；说明增益来自DAgger把GRU推到它自己访问的状态上，而不是离线acc提高。

## 3. 正式BC-free闭环结果：135/135，无BC候选/首步
| seed | A | B | C | D(未见) | E(未见) | 合计 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 45/45 |
| 1 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 45/45 |
| 2 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 45/45 |
| **合计** | **27/27** | **27/27** | **27/27** | **27/27** | **27/27** | **135/135** |

- 成功抬升80.5–91.3mm、8接触（同前）；极少数targets 82.0/85.2mm，仍远超成功线。
- **步数**：M2.53总 **8344**、均 **61.81**（57–68）；每布局均：A62.04、B61.85、C61.96、D61.26、E61.93。
- 对比M2.49 BC top2：M2.49总7782、均57.64；M2.53慢 **+4.17步**（总+562步），但**规划时完全不加载M2.41 BC、不用BC候选/首步先验**。
- 对比M2.41 BC：108/108但只在A–D、且需要BC；M2.53是135/135、A–E，且用学出来的潜空间GRU替代BC。
- **这是第一次“去BC（规划时）”多物体/多布局JEPA潜空间beam闭环**（训练仍有BC专家标签、teacher数据；不是无监督/纯JEPA）。

## 4. 边界
- DAgger训练用BC专家标签；没有BC标签无法训出这个GRU；所以是“去BC推理依赖/去BC候选与首步”，不是“没用BC学习”。
- 后续prior M2.47、value M2.47 readiness仍来自BC/teacher监督；M2.46 predictor来自teacher+反事实；低层IK/夹爪仍手写。
- 只测同尺寸同色9物体、5手设布局、goalxy给定；不是视觉/六类/篮子/真机；未测实时端到端（规划延迟与M2.49同量级但未重复M2.50基准）。
- M2.12仍正式最佳21/21、486步（单方块）；M2.49 top2仍是最快多布局JEPA规划（57.64步）；M2.53是最佳去BC结果（135/135、61.81步）。
- 本轮没改studio/没开窗。

## 5. 下一步
1. 可把M2.53 DAgger GRU接实时UI（替代M2.41 BC候选）；先测同样实时节拍/缓存渲染。
2. 继续减少专家标签依赖：on-policy value/prior；或把M2.53的BC-free规划进一步省步（当前+4步）。
3. 视觉/六类/篮子/真机仍是后线；不把M2.53说成无监督纯JEPA。
