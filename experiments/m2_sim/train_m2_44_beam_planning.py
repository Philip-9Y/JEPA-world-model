"""M2.44: beam-search / receding-horizon planning with M2.42 world model.
Uses BC policy as action prior, learned value + predicted target-cube height as score.
Compare with greedy planning (0-2/9) and BC-only (9/9)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .train_m2_42_multilayout_world import World
from .train_m2_43_world_planning import Value
from .train_m2_41_multilayout_policy import GoalXYGRU
from .m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .reach_baseline import REPORTS_DIR, ROOT


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_41_multilayout_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_44_beam_planning_results.json'); ap.add_argument('--depth',type=int,default=4); ap.add_argument('--width',type=int,default=8); ap.add_argument('--beta',type=float,default=1.0); ap.add_argument('--gamma',type=float,default=4.0)
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); d=np.load(args.data,allow_pickle=False); P=d['positions'].astype(np.float32); lnames=[str(x) for x in d['layout_names']]
    wck=torch.load(ROOT/'experiments/m2_sim/runs/m2_42_multilayout_world/m2_42_multilayout_world_seed0.pt',map_location='cpu',weights_only=False); wm=World().to(device); wm.load_state_dict(wck['model']); wm.eval(); wsm=wck['sm']; wss=wck['ss']; wam=wck['am']; wast=wck['ast']
    vck=torch.load(ROOT/'experiments/m2_sim/runs/m2_43_world_planning/m2_43_value_seed0.pt',map_location='cpu',weights_only=False); val=Value().to(device); val.load_state_dict(vck['value']); val.eval(); vsm=vck['sm']; vss=vck['ss']; vgm=vck['gm']; vgs=vck['gs']
    bck=torch.load(ROOT/'experiments/m2_sim/runs/m2_41_multilayout_policy/m2_41_multilayout_policy_seed0.pt',map_location='cpu',weights_only=False); bc=GoalXYGRU().to(device); bc.load_state_dict(bck['policy']); bc.eval(); bsm=bck['sm']; bss=bck['ss']; bgm=bck['gm']; bgs=bck['gs']
    names=['approach','descend','close','lift']; beta=args.beta; gamma=args.gamma
    def normw(s): return (s-wsm)/wss
    def plan_step(state, goal_xy, obj, target, cs):
        # beam of (score, seq, raw_state, prev_skill); expand with world model
        beams=[(0.0,[],state,-1)]
        for dep in range(args.depth):
            cand=[]
            for score,seq,st,prev in beams:
                for k in range(4):
                    a=np.asarray(cs[names[k]],dtype=np.float32); xin=np.concatenate([normw(st),(a-wam)/wast]).astype(np.float32)[None]
                    with torch.no_grad():
                        pred=wm(torch.tensor(xin).to(device)).cpu().numpy()[0]; sn=-0  # placeholder
                        snext=st+pred*wss
                        # BC prior at current state
                        bcin=torch.tensor(np.concatenate([(st-bsm)/bss,(goal_xy-bgm)/bgs]).astype(np.float32)[None]).to(device)
                        lp=float(F.log_softmax(bc(bcin)[0],-1)[0,k].item())
                        vin=torch.tensor(np.concatenate([(snext-vsm)/vss,(goal_xy-vgm)/vgs]).astype(np.float32)[None]).to(device)
                        vv=float(val(vin).item())
                    z=float(snext[obj*7+2]); z0=float(st[obj*7+2])
                    step_score=-vv + beta*lp + gamma*(z-z0)*10.0
                    cand.append((score+step_score,seq+[k],snext,k))
            cand.sort(key=lambda x:x[0],reverse=True); beams=cand[:args.width]
        return beams[0][1][0]
    def run_layout(lname):
        pos=LAYOUTS[lname]; m,d0,targets=build_scene('M2.44 beam',positions=pos); runs=[]
        for obj,t in enumerate(targets):
            set_home(m,d0); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{obj}'); z0=float(d0.xpos[cube][2]); goal_xy=np.array([t[0],t[1]],dtype=np.float32); cs=controls(t); seq=[]
            for step in range(90):
                st=np.concatenate([d0.qpos,d0.qvel]).astype(np.float32); sk=plan_step(st,goal_xy,obj,t,cs); seq.append(sk); d0.ctrl[:]=cs[names[sk]]
                for _ in range(25): mujoco.mj_step(m,d0)
                if step>5 and float(d0.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d0,obj)>=1: break
            gain=float(d0.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d0,obj); runs.append({'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq),'seq':seq})
        return runs
    out={}; tstart=time.perf_counter()
    for lname in ['A','B','C','D']:
        runs=run_layout(lname); ok=sum(r['success'] for r in runs); out[lname]={'success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs],'seq_first20':[r['seq'][:20] for r in runs]}; print(f'BEAM layout {lname}: {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]} steps {[r["steps"] for r in runs]}',flush=True)
    payload={'stage':'M2.44','protocol':'reports/M2_44_beam世界模型规划方案.md','scope':'beam search / receding-horizon planning with M2.42 world model + M2.41 BC prior + M2.43 value + target-z progress; decisions on layout A/B/C/D; still hand executor','depth':args.depth,'width':args.width,'beta':args.beta,'gamma':args.gamma,'planning':out,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
