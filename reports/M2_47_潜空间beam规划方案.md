# M2.47 方案：用 M2.46 多布局JEPA latent predictor 做潜空间 beam 规划

**2027-01-02。** 接M2.46（多布局九物体真JEPA，D动作条件预测好）。目标：用M2.46的encoder/predictor做真实滚动时域beam规划，验证“预测好”能否变成“闭环控制好”。
- 先训两个冻结latent小头（A/B/C训练、D未见）：latent action prior（32→64→64→4）与readiness value（latent+goalxy→真实lift分支成功；另有progress value对照但不用于最终planner）。
- Planner：H=3/B=8；首步先验=M2.41 BC（**必须携带GRU hidden，每目标独立重置**）；后续=latent prior；value=readiness；M2.46 multistep predictor预测latent；选首个动作→真实MuJoCo执行25步→重观测→重规划。A/B/C训练，D零样本；3seed×四布局；低层IK/夹爪仍手写；不是CEM/RL/视觉。
- 预写：若成功率低于BC 108/108或步数更多，如实报；不把“预测好/价值AUC1.0”直接说成规划成功。BC隐状态对照bc-topk=1必须能复现A/D 9/9，否则查harness。
