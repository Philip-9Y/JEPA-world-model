"""M2.22: multi-stage size+mass+friction+color randomized object world model.
Warm-start from M2.21 object-conditioned residual; add size descriptor & geometry."""
from __future__ import annotations
import argparse, json, re, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from experiments.m1_toy.models import normalized_mse
from .grasp_baseline import build_grasp_xml
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import StateEncoder, ActionStatePredictor

SPECS = [
    ("standard", .035, .06, 1.4, (1.0, .47, .10), True),
    ("small_light", .029, .04, .9, (.2, .55, 1.0), True),
    ("big_heavy", .041, .10, 1.7, (.25, .85, .35), True),
    ("tall_medium", .039, .055, 1.3, (.9, .2, .2), True),
    ("unseen_small_slippery", .031, .07, .6, (.95, .85, .2), False),
    ("unseen_large_grippy", .040, .05, 2.0, (.65, .35, .95), False),
]


def object_xml(half, mass, fric, rgb):
    xml, meta = build_grasp_xml(0)
    repl = f'<geom name="cube_geom" type="box" size="{half} {half} {half}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>'
    xml2 = re.sub(r'<geom name="cube_geom"[^>]*/>', repl, xml, count=1)
    xml2 = re.sub(r'(<body name="cube" pos="[^ ]+ [^ ]+ )[^"]+(")', lambda m: m.group(1) + f'{half + .001:.6f}' + m.group(2), xml2, count=1)
    if xml2 == xml: raise RuntimeError('xml replace failed')
    return xml2, meta


def descriptor(half, mass, fric, rgb):
    return np.array([mass / .06, fric / 1.4, *rgb, half / .035], dtype=np.float32)


class ObjectResidualAdapterS(nn.Module):
    def __init__(self, hidden=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(27, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 16))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, z, a, d): return self.net(torch.cat([z, a, d], dim=-1))


def load_m221_warmstart(adapter, seed):
    old = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_21_object_residual_seed{seed}.pt", map_location="cpu", weights_only=False)["adapter"]
    with torch.no_grad():
        adapter.net[0].weight[:, :26].copy_(old["net.0.weight"]); adapter.net[0].weight[:, 26:].zero_()
        adapter.net[0].bias.copy_(old["net.0.bias"]); adapter.net[2].load_state_dict({"weight": old["net.2.weight"], "bias": old["net.2.bias"]}); adapter.net[4].load_state_dict({"weight": old["net.4.weight"], "bias": old["net.4.bias"]})
    return adapter


def build_dataset(n_train=2048, n_val=512):
    br = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False); S = br["states"].astype(np.float32); A = br["actions"].astype(np.float32); tr = br["is_train"].astype(bool)
    groups = {}
    for i in range(len(S)): groups.setdefault(tuple(S[i].tolist()), []).append(i)
    tr_groups = [v for v in groups.values() if tr[v[0]]]; va_groups = [v for v in groups.values() if not tr[v[0]]]
    rng = np.random.default_rng(222); tr_sel = rng.choice(len(tr_groups), min(n_train, len(tr_groups)), replace=False); va_sel = rng.choice(len(va_groups), min(n_val, len(va_groups)), replace=False)
    print(f"=== STAGE 1 DATA === unique states train={len(tr_groups)} val={len(va_groups)} sampled/spec={len(tr_sel)}/{len(va_sel)} specs={len(SPECS)}", flush=True)
    data = {k: [] for k in ["states", "actions", "next_states", "desc", "spec", "split"]}
    for si, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        xml, _ = object_xml(half, mass, fric, rgb); model = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(model); t0 = time.perf_counter(); nnew = 0; delta = half - .035
        for split, groups_all, sel in [("train", tr_groups, tr_sel), ("val", va_groups, va_sel)]:
            for gi in sel:
                rows = groups_all[int(gi)]; st = S[rows[0]].astype(np.float64).copy(); st[2] += delta
                for a_i in range(4):
                    d.qpos[:] = st[:12]; d.qvel[:] = st[12:]; mujoco.mj_forward(model, d)
                    act = A[rows[a_i]].astype(np.float64).copy(); act[3:] = np.clip(act[3:] + (delta if act[3] > .02 else 0) + (delta if act[4] > .02 else 0) * 0, 0, .046)
                    # uniform size shift for closed finger targets (open stays 0)
                    act[3] = np.clip(A[rows[a_i]][3] + (delta if A[rows[a_i]][3] > .02 else 0), 0, .046); act[4] = np.clip(A[rows[a_i]][4] + (delta if A[rows[a_i]][4] > .02 else 0), 0, .046)
                    d.ctrl[:] = act
                    for _ in range(25): mujoco.mj_step(model, d)
                    mujoco.mj_forward(model, d)
                    nxt = np.concatenate([d.qpos, d.qvel]).astype(np.float32).copy(); nxt[2] -= delta
                    data["states"].append((st - np.array([0, 0, delta] + [0]*20)).astype(np.float32)); data["actions"].append(act.astype(np.float32)); data["next_states"].append(nxt); data["desc"].append(descriptor(half, mass, fric, rgb)); data["spec"].append(si); data["split"].append(1 if split == "train" else 0); nnew += 1
        print(f"  spec{si} {name} half={half} seen={seen}: new={nnew} {time.perf_counter()-t0:.2f}s", flush=True)
    return {k: np.asarray(v) for k, v in data.items()}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--seeds', type=int, nargs='+', default=[0,1,2]); ap.add_argument('--out', type=Path, default=REPORTS_DIR/'m2_22_size_world_results.json'); ap.add_argument('--ckpt-dir', type=Path, default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data', type=Path, default=ROOT/'experiments/m2_sim/data/m2_22_size_variants.npz'); ap.add_argument('--reuse-data', action='store_true')
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.data.exists() and args.reuse_data: z = np.load(args.data, allow_pickle=False); data = {k: z[k] for k in z.files}
    else:
        data = build_dataset(); args.data.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(args.data, **data)
    states = data['states'].astype(np.float32); actions = data['actions'].astype(np.float32); nxt = data['next_states'].astype(np.float32); desc = data['desc'].astype(np.float32); spec = data['spec'].astype(np.int64); split = data['split'].astype(bool)
    print(f"=== STAGE 2 DATA READY === transitions={len(states)} train={int(split.sum())} val={int((~split).sum())} specs={np.bincount(spec).tolist()}", flush=True)
    rows = []; tstart = time.perf_counter()
    for seed in args.seeds:
        ck = torch.load(ROOT/'experiments/m2_sim/runs'/f'm2_5_counterfactual_state_jepa_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = ck['config']
        enc = StateEncoder(23, cfg['latent_dim'], cfg['hidden']).to(device); enc.load_state_dict(ck['encoder']); enc.eval(); tar = StateEncoder(23, cfg['latent_dim'], cfg['hidden']).to(device); tar.load_state_dict(ck['target_encoder']); tar.eval(); bp = ActionStatePredictor(cfg['latent_dim'], 5, cfg['hidden']).to(device); bp.load_state_dict(ck['predictor']); bp.eval()
        for p in list(enc.parameters()) + list(tar.parameters()) + list(bp.parameters()): p.requires_grad_(False)
        means = ck['state_mean'].to(device); stds = ck['state_std'].to(device); am = ck['action_mean'].to(device); ast = ck['action_std'].to(device)
        with torch.no_grad():
            z = enc((torch.from_numpy(states).to(device)-means)/stds); an = (torch.from_numpy(actions).to(device)-am)/ast; zt = tar((torch.from_numpy(nxt).to(device)-means)/stds); base = bp(z, an); ad = torch.from_numpy(desc).to(device); spt = torch.from_numpy(spec).to(device); tr = torch.from_numpy(split).to(device)
        seen_mask = torch.tensor([SPECS[int(i)][5] for i in spec.tolist()], dtype=torch.bool, device=device); train_mask = tr & seen_mask; eval_mask = ~tr
        adapter = ObjectResidualAdapterS().to(device); load_m221_warmstart(adapter, seed); print(f"=== STAGE 3 TRAIN seed {seed} === warm-started from M2.21 adapter; train transitions={int(train_mask.sum())}", flush=True)
        opt = torch.optim.Adam(adapter.parameters(), lr=3e-4, weight_decay=1e-4); t0 = time.perf_counter()
        for ep in range(args.epochs):
            adapter.train(); idx = torch.nonzero(train_mask).squeeze(1); perm = idx[torch.randperm(len(idx), device=device)]; losses = []
            for i in range(0, len(perm), 256):
                ii = perm[i:i+256]; pred = F.normalize(bp(z[ii], an[ii]) + adapter(z[ii], an[ii], ad[ii]), dim=-1); loss = normalized_mse(pred, zt[ii]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if ep == 0 or (ep+1) % 5 == 0 or ep == args.epochs-1: print(f"size_adapter seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.5f}", flush=True)
        adapter.eval(); tsec = time.perf_counter()-t0
        with torch.no_grad():
            apred = F.normalize(bp(z, an) + adapter(z, an, ad), dim=-1); br = (base-zt).pow(2).sum(-1); ar = (apred-zt).pow(2).sum(-1); spec_rows = []
            for si, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
                m = (spt == si) & eval_mask; b = float(br[m].mean()); a = float(ar[m].mean()); spec_rows.append({'spec': si, 'name': name, 'half': half, 'mass': mass, 'friction': fric, 'seen': seen, 'base_nmse': b, 'adapter_nmse': a, 'relative_improvement': float((b-a)/b) if b > 0 else 0.0})
            unseen_ok = all(r['relative_improvement'] >= .20 for r in spec_rows if not r['seen']); seen_ok = all(r['adapter_nmse'] <= r['base_nmse']*1.02 for r in spec_rows if r['seen'])
        ckpt = args.ckpt_dir/f'm2_22_size_adapter_seed{seed}.pt'; torch.save({'adapter': adapter.state_dict(), 'config': {'hidden':128, 'in_dim':27}, 'base_jepa_seed': seed}, ckpt)
        rows.append({'seed': seed, 'epochs': args.epochs, 'train_seconds': tsec, 'adapter_params': int(sum(p.numel() for p in adapter.parameters())), 'per_spec': spec_rows, 'unseen_improve_ge20pct': unseen_ok, 'seen_not_worse': seen_ok, 'checkpoint': str(ckpt.resolve().relative_to(ROOT.resolve())).replace('\\','/'), 'checkpoint_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"=== STAGE 4 EVAL seed {seed} === " + ' | '.join(f"{r['name']}{'(unseen)' if not r['seen'] else ''}: base={r['base_nmse']:.3f}->adapter={r['adapter_nmse']:.3f} ({r['relative_improvement']*100:+.1f}%)" for r in spec_rows) + f" | unseen>=20%: {unseen_ok}; seen not worse: {seen_ok}", flush=True)
    passed = all(r['unseen_improve_ge20pct'] and r['seen_not_worse'] for r in rows)
    payload = {'stage':'M2.22','protocol':'reports/M2_22_尺寸随机化物体世界模型方案.md','scope':'object randomization stage2: 6 box objects, vary size + mass + friction + color; warm-start M2.21 object adapter; frozen M2.5; one-step object-conditioned residual; NOT shape/vision/multi-object/closed-loop/RL/CEM/real robot','specs':[{'name':n,'half':h,'mass':m,'friction':f,'rgb':list(c),'seen':s} for n,h,m,f,c,s in SPECS],'train_transitions':int(split.sum()),'val_transitions':int((~split).sum()),'seeds':args.seeds,'epochs':args.epochs,'results':rows,'all_seeds_unseen_improve_ge20pct':passed,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8'); print(f"=== DONE === wrote {args.out} | all_specs_pass={passed} | wall={payload['wall_seconds_total']:.1f}s", flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
