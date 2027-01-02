# M2.54/M2.55 方案：用M2.49专家DAgger把“去BC”步数追近BC top2

**2027-01-02。** M2.53 BC-free 135/135、均61.81步；M2.49 BC top2 135/135、均57.64步；差4.17步。M2.54从M2.53 round1 GRU出发，用M2.49（BC top2+beam+readiness）当DAgger专家，在GRU自己跑A/B/C的访问状态上标其首动作，重训GRU 100ep（seed0/1/2）；规划时仍**不加载BC**（GRU首步/候选+M2.46 predictor+M2.47 latent prior/readiness）。预写：若135/135且步数接近57.64则改善；若第二轮无提升则冻结M2.54/平面臂当前最好，进入直立臂M3.0迁移准备，不盲改旧权重。
