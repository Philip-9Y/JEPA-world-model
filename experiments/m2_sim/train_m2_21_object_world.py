"""M2.21: object-parameter randomization (mass/friction/color) + object-conditioned
one-step residual world model, built on frozen M2.5 state JEPA."""
from __future__ import annotations
import argparse, json, re, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco

from experiments.m1_toy.models import normalized_mse
from .grasp_baseline import build_grasp_xml, FINGER_OPEN, LIFT_HIGH, _set_arm_pose
from .plan_m2_3 import candidate_controls
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import StateEncoder, ActionStatePredictor


SPECS = [
    ("standard", .06, 1.4, (1.0, .47, .10), True),
    ("light_smooth", .035, .8, (.2, .55, 1.0), True),
    ("heavy_rough", .10, 1.8, (.25, .85, .35), True),
    ("unseen_slippery", .08, .55, (.95, .85, .2), False),
    ("unseen_grippy_light", .04, 2.0, (.65, .35, .95), False),
]


def object_xml(seed: int, mass: float, fric: float, rgb):
    xml, meta = build_grasp_xml(seed)
    repl = f'<geom name="cube_geom" type="box" size="0.035 0.035 0.035" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>'
    xml2 = re.sub(r'<geom name="cube_geom"[^>]*/>', repl, xml, count=1)
    if xml2 == xml: raise RuntimeError("cube geom regex failed")
    return xml2, meta


def descriptor(mass, fric, rgb):
    return np.array([mass / .06, fric / 1.4, *rgb], dtype=np.float32)


class ObjectResidualAdapter(nn.Module):
    def __init__(self, hidden=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(26, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 16))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, z, a, d): return self.net(torch.cat([z, a, d], dim=-1))


def build_dataset(n_train=2048, n_val=512, seed=0):
    br = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False); S = br["states"].astype(np.float32); A = br["actions"].astype(np.float32); SN = br["next_states"].astype(np.float32); tr = br["is_train"].astype(bool); ai = br["action_index"].astype(np.int64)
    # group rows by original state (each state has its four candidate actions in order)
    groups = {}
    for i in range(len(S)): groups.setdefault(tuple(S[i].tolist()), []).append(i)
    tr_groups = [v for v in groups.values() if tr[v[0]]]; va_groups = [v for v in groups.values() if not tr[v[0]]]
    rng = np.random.default_rng(seed); tr_sel = rng.choice(len(tr_groups), size=min(n_train, len(tr_groups)), replace=False); va_sel = rng.choice(len(va_groups), size=min(n_val, len(va_groups)), replace=False)
    print(f"M2.21 building real MuJoCo randomized-object dataset | unique states train={len(tr_groups)} val={len(va_groups)} | sampled states/spec: {len(tr_sel)}/{len(va_sel)} | specs={len(SPECS)}", flush=True)
    data = {k: [] for k in ["states", "actions", "next_states", "desc", "spec", "split"]}
    for si, (name, mass, fric, rgb, is_seen) in enumerate(SPECS):
        # one XML per target seed; branch states come from multiple target seeds. Build per-state correctly by target metadata is not stored.
        # We use target seed 0 scene for all sampled states; robot/cube qpos from state are restored exactly, so only gravity/mass/friction differ.
        xml, meta = object_xml(0, mass, fric, rgb); model = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(model)
        t0 = time.perf_counter(); nnew = 0
        # iterate selected groups by resolving from tr_groups/va_groups directly
        for split, groups_all, sel in [("train", tr_groups, tr_sel), ("val", va_groups, va_sel)]:
            for gi in sel:
                rows = groups_all[int(gi)]; st = S[rows[0]].astype(np.float64); d.qpos[:] = st[:12]; d.qvel[:] = st[12:]; mujoco.mj_forward(model, d)
                for a_i in range(4):
                    d.qpos[:] = st[:12]; d.qvel[:] = st[12:]; mujoco.mj_forward(model, d); d.ctrl[:] = A[rows[a_i]]
                    for _ in range(25): mujoco.mj_step(model, d)
                    mujoco.mj_forward(model, d)
                    data["states"].append(st.astype(np.float32)); data["actions"].append(A[rows[a_i]]); data["next_states"].append(np.concatenate([d.qpos, d.qvel]).astype(np.float32)); data["desc"].append(descriptor(mass, fric, rgb)); data["spec"].append(si); data["split"].append(1 if split == "train" else 0); nnew += 1
        print(f"  spec {si} {name} seen={is_seen} new_transitions={nnew} ({time.perf_counter()-t0:.2f}s)", flush=True)
    out = {k: np.asarray(v) for k, v in data.items()}; return out


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--out",type=Path,default=REPORTS_DIR/"m2_21_object_results.json"); ap.add_argument("--ckpt-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--data",type=Path,default=ROOT/"experiments/m2_sim/data/m2_21_object_variants.npz"); ap.add_argument("--reuse-data",action="store_true")
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.data.exists() and args.reuse_data: d=np.load(args.data,allow_pickle=False); data={k:d[k] for k in d.files}
    else:
        data=build_dataset(); args.data.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.data,**data)
    states=data["states"].astype(np.float32); actions=data["actions"].astype(np.float32); nxt=data["next_states"].astype(np.float32); desc=data["desc"].astype(np.float32); spec=data["spec"].astype(np.int64); split=data["split"].astype(bool)
    print(f"dataset ready: transitions={len(states)} train={int(split.sum())} val={int((~split).sum())} specs={np.bincount(spec).tolist()} | device={device}",flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        ck=torch.load(ROOT/"experiments/m2_sim/runs"/f"m2_5_counterfactual_state_jepa_seed{seed}.pt",map_location="cpu",weights_only=False);cfg=ck["config"]
        enc=StateEncoder(23,cfg["latent_dim"],cfg["hidden"]).to(device);enc.load_state_dict(ck["encoder"]);enc.eval();tar=StateEncoder(23,cfg["latent_dim"],cfg["hidden"]).to(device);tar.load_state_dict(ck["target_encoder"]);tar.eval();bp=ActionStatePredictor(cfg["latent_dim"],5,cfg["hidden"]).to(device);bp.load_state_dict(ck["predictor"]);bp.eval()
        for p in list(enc.parameters())+list(tar.parameters())+list(bp.parameters()): p.requires_grad_(False)
        means=ck["state_mean"].to(device);stds=ck["state_std"].to(device);am=ck["action_mean"].to(device);ast=ck["action_std"].to(device)
        with torch.no_grad():
            st_n=(torch.from_numpy(states).to(device)-means)/stds; an=(torch.from_numpy(actions).to(device)-am)/ast; zt=tar((torch.from_numpy(nxt).to(device)-means)/stds); z=enc(st_n); base=bp(z,an); ad=torch.from_numpy(desc).to(device); spt=torch.from_numpy(spec).to(device); tr=torch.from_numpy(split).to(device)
        seen_mask=torch.tensor([SPECS[int(i)][4] for i in spec.tolist()],dtype=torch.bool,device=device)
        train_mask=tr & seen_mask; eval_mask=(~tr)
        adapter=ObjectResidualAdapter().to(device); opt=torch.optim.Adam(adapter.parameters(),lr=3e-4,weight_decay=1e-4); t0=time.perf_counter()
        for ep in range(args.epochs):
            adapter.train(); idx=torch.nonzero(train_mask).squeeze(1); perm=idx[torch.randperm(len(idx),device=device)]; losses=[]
            for i in range(0,len(perm),256):
                ii=perm[i:i+256]; pred=F.normalize(bp(z[ii],an[ii])+adapter(z[ii],an[ii],ad[ii]),dim=-1); loss=normalized_mse(pred,zt[ii]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if ep==0 or (ep+1)%5==0 or ep==args.epochs-1: print(f"object_adapter seed {seed} epoch {ep+1:02d}/{args.epochs}: train_loss={np.mean(losses):.5f}",flush=True)
        adapter.eval(); tsec=time.perf_counter()-t0
        with torch.no_grad():
            base_pred=base; adapt_pred=F.normalize(bp(z,an)+adapter(z,an,ad),dim=-1)
            base_mse=((base_pred-zt)**2).sum(-1).mean(-1) if False else normalized_mse(base_pred,zt) # per-row helper below
            # per-row normalized_mse
            br=((base_pred-zt).pow(2).sum(-1)); ar=((adapt_pred-zt).pow(2).sum(-1))
            spec_rows=[]
            for si,(name,mass,fric,rgb,seen) in enumerate(SPECS):
                m=(spt==si)&eval_mask; b=float((br[m]).mean()); a=float((ar[m]).mean()); spec_rows.append({"spec":si,"name":name,"mass":mass,"friction":fric,"seen":seen,"base_nmse":b,"adapter_nmse":a,"relative_improvement":float((b-a)/b) if b>0 else 0.0})
            unseen_ok=all(r["relative_improvement"]>=.20 for r in spec_rows if not r["seen"]); seen_ok=all(r["adapter_nmse"]<=r["base_nmse"]*1.02 for r in spec_rows if r["seen"])
        ckpt=args.ckpt_dir/f"m2_21_object_residual_seed{seed}.pt"; torch.save({"adapter":adapter.state_dict(),"config":{"hidden":128,"in_dim":26},"base_jepa_seed":seed},ckpt)
        rows.append({"seed":seed,"epochs":args.epochs,"train_seconds":tsec,"adapter_params":int(sum(p.numel() for p in adapter.parameters())),"per_spec":spec_rows,"unseen_improve_ge20pct":unseen_ok,"seen_not_worse":seen_ok,"checkpoint":str(ckpt.resolve().relative_to(ROOT.resolve())).replace("\\","/"),"checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"seed {seed}: " + " | ".join(f"{r['name']}{'(unseen)' if not r['seen'] else ''}: base={r['base_nmse']:.4f}->adapter={r['adapter_nmse']:.4f} ({r['relative_improvement']*100:+.1f}%)" for r in spec_rows) + f" | unseen>=20%: {unseen_ok}; seen not worse: {seen_ok}",flush=True)
    passed=all(r["unseen_improve_ge20pct"] and r["seen_not_worse"] for r in rows)
    payload={"stage":"M2.21","protocol":"reports/M2_21_物体随机化世界模型方案.md","scope":"first object-randomization stage: fixed 7cm box, varied mass/friction/color; frozen M2.5 encoder/target/base; train object-conditioned residual one-step world model; unseen object params held out; NOT full shape/size/multi-object/vision/RL/CEM/real robot","specs":[{"name":n,"mass":m,"friction":f,"rgb":list(c),"seen":s} for n,m,f,c,s in SPECS],"train_states_sampled":2048,"val_states_sampled":512,"train_transitions_by_source_split":int(split.sum()),"val_transitions":int((~split).sum()),"seeds":args.seeds,"epochs":args.epochs,"results":rows,"all_seeds_unseen_improve_ge20pct":passed,"wall_seconds_total":time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(f"wrote {args.out} | all_specs_pass={passed} | wall={payload['wall_seconds_total']:.1f}s",flush=True);return 0


if __name__=="__main__": raise SystemExit(main())
