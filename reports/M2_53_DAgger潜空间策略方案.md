# M2.53 方案：DAgger 训练带记忆的潜空间GRU策略，做去BC规划

**2027-01-02。** M2.52 GRU goal-latent策略离线.957–.969但BC-free闭环仅5/27（teacher轨迹训练、闭环visited状态漂移）。M2.53按DAgger：当前GRU自己跑A/B/C，将visited状态交M2.41 BC专家标动作（BC hidden逐步）；把on-policy访问序列+teacher序列一起重训GRU（2轮、每seed）；DAgger后planner不加载BC：首步候选/先验只来自GRU，后续M2.47 latent prior，dynamics M2.46 predictor，value M2.47 readiness，真MuJoCo H3/B8/top2。预写：若135/135且不加载BC才算去BC成功；bc-free仍依赖BC专家标签训练，不吹无监督/纯JEPA。
