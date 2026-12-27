# M2.2g/h/i 结构改进结果报告：加宽、冻结encoder两阶段、persistence残差预测器——三者都仍未达双标准

**日期：** 2026-12-27
**预写方案：** [M2_2g](M2_2g_实验方案.md)、[M2_2h](M2_2h_实验方案.md)、[M2_2i](M2_2i_实验方案.md)
**正式结果：** [g结果](m2_2g_wide_results.json)/[g探针](m2_2g_wide_probe_results.json)、[h结果](m2_2h_frozen_results.json)/[h探针](m2_2h_frozen_probe_results.json)、[i结果](m2_2i_residual_results.json)/[i探针](m2_2i_residual_probe_results.json)
**代码：** `train_m2_2.py`（新增可选宽/多层`ActionStatePredictor`、`ResidualActionStatePredictor`）；`train_m2_2e_grounded.py`（新增`--predictor-hidden/--predictor-layers`）；新 `train_m2_2h_frozen_predictor.py`（冻结encoder单独训练predictor，支持`--residual`）；`probe_m2_2d.py`读取checkpoint的`predictor_config`。

## 1. 一句话结论

**三种结构性改进都没有让JEPA动作条件NMSE胜persistence/ignore，主实验均未达标。** 但物理可读性保持/略升，并排除了“只加宽预测器”与“冻结encoder后长训直接/残差 predictor”这些简单解释。下一步不应继续盲扫容量/epochs；建议转向已验证的状态latent M2.3候选评分/闭环，或重新设计像素目标/数据，而不是把当前M2.2g/h/i接规划器。

## 2. 三个预写主实验各自做了什么

| 编号 | 唯一结构改动 | 训练设置 | Checkpoint（本地ignored） |
|---|---|---|---|
| M2.2g | 从M2.2f current-only λ1出发，**动作预测器hidden64→256**（仍1层SiLU、直接输出单位球）；同容量ignore基线一起重训 | 联合训练encoder+aux_current λ1；20epochs；3seeds；同数据 | `runs/m2_2g_wide_pixel_seed*.pt` |
| M2.2h | **冻结M2.2f encoder/target_encoder**；在新的直接预测器hidden256上只训练200epochs；ignore同为hidden256/200epochs | encoder/target不求梯度；固定latents；loss=normalized latent MSE；Adam1e−3*wd1e−4；3seeds | `runs/m2_2h_frozen_pred_seed*.pt` |
| M2.2i | 同h冻结encoder/target，但预测器改为**残差**：`ẑ=normalize(z_t+delta(z_t,a))`，最后层0初始化→训练开始时精确等于persistence；hidden128、200epochs | 同上；新predictor仅4,880参数；同容量ignore仍hidden256直接预测器 | `runs/m2_2i_residual_pred_seed*.pt` |

- 共同基础：同一64条轨迹/5760转移（train4320/val1440）、64×64 RGB+5维动作、PixelEncoder/单位球16维、同一个M2.2d线性探针（ridge α1.0，8个qpos量，cm/度）。没有新采数据/新真机。
- M2.2g主模型含encoder+宽predictor共230,528参数；M2.2h predictor9,744参数；M2.2i predictor4,880参数。均在RTX4060运行；g总24.8s、h总61.4s（含3个ignore重训）、i总57.5s。

## 3. 真实验结果：动作预测 vs persistence/ignore-action

**均值（3seed）：**

| 实验 | action NMSE↓（新模型） | 同模型 persistence NMSE↓ | 同容量 ignore-action NMSE↓ | 结论 |
|---|---:|---:|---:|---|
| M2.2c旧像素基线 | .001018 | .001361 | .001386 | 潜NMSE胜但探针差 |
| M2.2f current-only λ1（对照） | .003331 | .001637 | .001966（hidden64） | 探针高、动作差 |
| **M2.2g 加宽256（20ep）** | **.002947** | **.001553** | **.001464** | 3/3seed仍差于两基线→未达标 |
| **M2.2h 冻结encoder+直接256（200ep）** | **.003104** | **.001637** | **.001596** | 3/3seed仍差→未达标 |
| **M2.2i 冻结encoder+残差128（200ep）** | **.002990** | **.001637** | **.001606** | 3/3seed仍差→未达标 |

**逐seed action NMSE（persistence/ignore见JSON）：**

- M2.2g: .003636 / .002172 / .003034，均>persistence .001573/.001454/.001631和ignore .001480/.001363/.001549。
- M2.2h: .004183 / .002623 / .002504，均>persistence .001703/.001590/.001619和ignore .001651/.001441/.001695。
- M2.2i: .004034 / .002547 / .002390，均>persistence .001703/.001590/.001619和ignore .001682/.001445/.001691。
- 动作预测器std健康（约.24），没有坍缩。M2.2g把动作NMSE从M2.2f .003331降到.002947（约↓11.5%），但仍高于persistence约1.9×、高于同容量ignore约2.0×；h/i继续长训/残差未再显著改善。
- **注意：** h/i的ignore基线也用更宽/更长/相同容量重训，所以不能用旧的.001966做比较；公平比较下新ignore约.001596–.001606，仍明显好于action。

## 4. 同一M2.2d探针：物理可读性仍高（甚至略升）

| 实验 | action-predicted平均R² | 方块z R² / RMSE | 升降R² | 左/右手指R² | 三seed平均R² |
|---|---:|---:|---:|---:|---|
| M2.2f（对照） | .885 | .848 / 1.68cm | .935 | .797/.791 | .889/.896/.870 |
| **M2.2g 宽256** | **.893** | **.848 / 1.69cm** | **.944** | **.817/.816** | .912/.882/.884 |
| **M2.2h 冻结+直接256** | **.907** | **.877 / 1.51cm** | **.950** | **.832/.828** | .910/.926/.885 |
| **M2.2i 冻结+残差128** | **.907** | **.874 / 1.52cm** | **.952** | **.832/.828** | .906/.928/.886 |

- 物理可读性一直高，说明encoder/current-only接地有效，也说明**探针可读性不是瓶颈**；瓶颈在动作条件动态预测的质量。
- action-predicted探针R²大于oracle（h/i的oracle约.802–.849）：与M2.2e一样，预测器训练让输出更容易被线性读出，但物理可读≠预测值接近真实下一状态（NMSE还差）。不能拿探针R²当规划成功。

## 5. 结果解释与边界

- 已排除的简单假设：①“只加宽预测器就会好”（g失败）；②“encoder冻结后给足200epochs长训直接预测器就会好”（h失败）；③“加persistence残差初始化的结构偏置就会好”（i失败）。三者最终train MSE约.006–.008但val action仍.0024–.0042；可能过拟合/表示本身含不可预测的当前随机细节，或像素+动作信息不足；需进一步诊断而非再盲扫。
- **仍没有同时满足“物理可读+动作预测胜基线”的像素模型**；按预写双标准g/h/i均**未达标**，不能接M2.3候选评分/规划器。没有新物理仿真、没有闭环/真机。
- 这是负面结果，不是项目完成。下一小步建议优先级：**A. 先用已验证的状态latent（M2.2b动作NMSE.000395、探针.959）做M2.3候选动作评分→MuJoCo执行→重观测→记录真实新轨迹**，获得真实闭环演示；**B. 像素路线重新设计方案**（例如直接用图像监督预测qpos而不是只靠JEPA潜MSE；或用state distillation/动作条件视觉表征更强的teacher；增加数据/视角等）。不要为了数值而把测试目标当输入。

## 6. 复现/验证

- 训练脚本/测试：老33项测试待收尾回归；g/h/i训练/探针实际运行日志在`logs/m2_2g_*.log`、`logs/m2_2h_*.log`、`logs/m2_2i_*.log`。
- Checkpoints、训练数据本地ignored；JSON/报告/代码将提交Git。公开站点应随main推送自动重新部署（GitHub Pages/实况台账）。
