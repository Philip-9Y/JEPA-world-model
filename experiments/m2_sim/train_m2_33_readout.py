"""M2.33: hidden mass/friction readout from early+final trajectory states on
corrected low-surface-friction 3x3 grid. Ridge regression (no deep net)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from .reach_baseline import REPORTS_DIR, ROOT

HOLDOUT=[2,6]


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_33_same_size_history_lowfric.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_33_readout_results.json'); ap.add_argument('--lam',type=float,default=.1)
    args=ap.parse_args(); d=np.load(args.data,allow_pickle=False); S=d['states'].astype(float); oid=d['obj_id']; ts=d['target_seed']; mass=d['mass']; fric=d['friction']
    tr=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i] in [0,1,3]]); sv=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i]==4]); un=np.array([i for i in range(len(S)) if oid[i] in HOLDOUT])
    def ridge(F,y):
        xm=F[tr].mean(0); xs=F[tr].std(0)+1e-9; A=np.c_[np.ones(len(F)),(F-xm)/xs]; W=np.linalg.solve(A[tr].T@A[tr]+args.lam*np.eye(A.shape[1]),A[tr].T@y[tr])
        return {nm:float(np.sqrt(((A[idx]@W-y[idx])**2).mean())) for nm,idx in [('seen',sv),('unseen',un)]}, W
    out={'stage':'M2.33','protocol':'reports/M2_33_低摩擦修正_readout报告.md','scope':'hidden mass/friction readout from 2 trajectory snapshots (t10 early settling + t89 hold) on corrected table/finger friction=0.05 grid; model=ridge; train 7 objs seeds0,1,3; seen_val seed4; unseen holdout2 all seeds; not closed-loop/JEPA final','lam':args.lam,'baseline_constant':{'seen':{'mass_rmse':float(np.sqrt(((mass[sv]-mass[tr].mean())**2).mean())),'friction_rmse':float(np.sqrt(((fric[sv]-fric[tr].mean())**2).mean()))},'unseen':{'mass_rmse':float(np.sqrt(((mass[un]-mass[tr].mean())**2).mean())),'friction_rmse':float(np.sqrt(((fric[un]-fric[tr].mean())**2).mean()))}},'features':{}}
    for name,F in [('t10',S[:,10,:]),('t89',S[:,-1,:]),('t10+t89',np.concatenate([S[:,10,:],S[:,-1,:]],1))]:
        mm,_=ridge(F,mass); ff,_=ridge(F,fric); out['features'][name]={'mass':mm,'friction':ff}; print(name,'mass',mm,'fric',ff)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out); return 0


if __name__=='__main__': raise SystemExit(main())
