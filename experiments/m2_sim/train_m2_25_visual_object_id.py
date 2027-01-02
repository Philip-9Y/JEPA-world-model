"""M2.25: first small C step — visual identification of six MuJoCo objects.
Only perception: 6-way object classification + visible size/color readout.
Does NOT train dynamics, does NOT predict hidden mass/friction."""
from __future__ import annotations
import argparse, hashlib, json, time, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw
from .train_m2_22_size_world import SPECS
from .reach_baseline import REPORTS_DIR, ROOT


class ObjectEncoder(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,16,4,2,1), nn.SiLU(), nn.Conv2d(16,32,4,2,1), nn.SiLU(), nn.Conv2d(32,64,3,2,1), nn.SiLU(), nn.AdaptiveAvgPool2d((8,8)), nn.Flatten(), nn.Linear(64*8*8,128), nn.SiLU(), nn.Linear(128,latent))
        self.cls = nn.Linear(latent, len(SPECS)); self.attr = nn.Linear(latent, 4)
    def forward(self, x):
        z = self.encoder(x); return z, self.cls(z), self.attr(z)


def load_unique_images(path=None):
    z = np.load(path or (ROOT/'experiments/m2_sim/data/m2_23_pixel_multiobject.npz'), allow_pickle=False)
    cur = z['cur']; spec = z['spec'].astype(np.int64)
    by_spec = {}
    for si in range(len(SPECS)):
        seen = set(); idx = []
        for i in np.nonzero(spec == si)[0].tolist():
            h = hashlib.blake2b(cur[i].tobytes(), digest_size=8).digest()
            if h in seen: continue
            seen.add(h); idx.append(i)
        by_spec[si] = idx
    return cur, by_spec, spec


def make_split(by_spec, rng):
    tr, te = [], []
    for si, idx in by_spec.items():
        idx = list(idx); rng.shuffle(idx); n = max(1, int(round(len(idx)*.2)))
        te += idx[:n]; tr += idx[n:]
    return np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)


def augment(x):
    # brightness and contrast only, per-image; keep shape [B,3,64,64] in [0,1]
    b = torch.empty(x.size(0),1,1,1,device=x.device).uniform_(.85,1.15)
    c = torch.empty(x.size(0),1,1,1,device=x.device).uniform_(.85,1.15)
    return torch.clamp((x-.5)*c+.5*b, 0, 1)


def evaluate(model, x, y, attr_t, device):
    model.eval(); logits=[]; pred=[]; attrs=[]
    with torch.no_grad():
        for i in range(0,len(x),128):
            xx=x[i:i+128].to(device); _, lg, at=model(xx); logits.append(lg.cpu()); pred.append(lg.argmax(1).cpu()); attrs.append(at.cpu())
    logits=torch.cat(logits); pred=torch.cat(pred); attrs=torch.cat(attrs)
    ret={'accuracy':float((pred==y).float().mean())}
    # macro F1 and per-class recall
    recalls=[]; fm=[]
    for c in range(len(SPECS)):
        m=(y==c); tp=int((pred[m]==c).sum()); n=int(m.sum()); recall=tp/n if n else 0.0; recalls.append(recall)
        prec=tp/max(1,int((pred==c).sum())); f=2*prec*recall/(prec+recall) if prec+recall>0 else 0.0; fm.append(f)
    ret['macro_f1']=float(np.mean(fm)); ret['per_class_recall']=[float(x) for x in recalls]
    cm=np.zeros((len(SPECS),len(SPECS)),dtype=np.int64)
    for yy,pp in zip(y.tolist(),pred.tolist()): cm[yy,pp]+=1
    ret['confusion']=cm.tolist()
    at=attrs.numpy(); a=attr_t.numpy()
    ret['size_mae_mm']=float(np.abs(at[:,0]-a[:,0]).mean()*40*1000) # attr[0] is half/.04; 1.0 unit = .04m = 40mm
    ret['rgb_mae_255']=float(np.abs(at[:,1:]-a[:,1:]).mean()*255)
    return ret, pred.numpy()


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_25_visual_object_id_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=None); ap.add_argument('--tag',default='m2_25')
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cur, by_spec, zspec = load_unique_images(args.data); print(f"M2.25 VISUAL OBJECT ID | unique images per spec={ {k:len(v) for k,v in by_spec.items()} } | six classes; image-hash split; no dynamics, no mass/friction", flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        rng=random.Random(seed); tr_idx, te_idx = make_split(by_spec, rng)
        tr_x=torch.tensor(cur[tr_idx],dtype=torch.float32).permute(0,3,1,2)/255.; te_x=torch.tensor(cur[te_idx],dtype=torch.float32).permute(0,3,1,2)/255.
        tr_y=torch.tensor(zspec[tr_idx]); te_y=torch.tensor(zspec[te_idx]); all_attr=torch.tensor([[*([SPECS[int(s)][1]/.04, *SPECS[int(s)][4]])] for s in zspec.tolist()],dtype=torch.float32)
        tr_a=all_attr[tr_idx]; te_a=all_attr[te_idx]
        torch.manual_seed(seed); model=ObjectEncoder().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
        counts=torch.bincount(tr_y,minlength=6).float(); cw=(len(tr_y)/(6*counts.clamp(min=1))).to(device); ce=nn.CrossEntropyLoss(weight=cw); t0=time.perf_counter()
        for ep in range(args.epochs):
            model.train(); perm=torch.randperm(len(tr_idx)); losses=[]; correct=0
            for i in range(0,len(tr_idx),32):
                ii=perm[i:i+32]; xx=augment(tr_x[ii].to(device)); yy=tr_y[ii].to(device); aa=tr_a[ii].to(device)
                _, logits, pred_attr=model(xx); loss=ce(logits,yy)+2.0*F.mse_loss(pred_attr[:,0],aa[:,0])+F.mse_loss(pred_attr[:,1:],aa[:,1:])
                opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach())); correct+=int((logits.argmax(1)==yy).sum())
            if ep==0 or (ep+1)%10==0 or ep==args.epochs-1: print(f"visual_object_id seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.4f} train_acc={correct/len(tr_idx):.3f}",flush=True)
        clean, pcls=evaluate(model, te_x, te_y, te_a, device)
        aug, _=evaluate(model, torch.clamp(te_x*.75+.1,0,1), te_y, te_a, device) # dim lighting robustness check
        ckpt=args.ckpt_dir/f'{args.tag}_visual_object_encoder_seed{seed}.pt'; torch.save({'encoder':model.encoder.state_dict(),'cls_head':model.cls.state_dict(),'attr_head':model.attr.state_dict(),'classes':[s[0] for s in SPECS],'config':{'latent':32}},ckpt)
        rows.append({'seed':seed,'epochs':args.epochs,'train_seconds':time.perf_counter()-t0,'train_n':int(len(tr_idx)),'test_n':int(len(te_idx)),'per_spec_unique':{SPECS[k][0]:len(v) for k,v in by_spec.items()},'test_clean':clean,'test_dim_lighting':aug,'checkpoint':str(ckpt.resolve().relative_to(ROOT.resolve())).replace('\\','/'),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"seed {seed}: clean acc={clean['accuracy']:.3f} macroF1={clean['macro_f1']:.3f} per_class_recall={[round(x,2) for x in clean['per_class_recall']]} size_MAE={clean['size_mae_mm']:.2f}mm rgb_MAE={clean['rgb_mae_255']:.1f}/255 | dim-light acc={aug['accuracy']:.3f}",flush=True)
        # contact sheet: 12 held-out images with true/pred labels
        if seed==args.seeds[0]:
            n=min(12,len(te_idx)); tile=132; cols=6; rowsc=(n+cols-1)//cols; canvas=Image.new('RGB',(tile*cols,tile*rowsc),(245,245,245)); dr=ImageDraw.Draw(canvas)
            for j in range(n):
                im=Image.fromarray(cur[te_idx[j]]).resize((120,120)); canvas.paste(im,((j%cols)*tile+6,(j//cols)*tile+6)); dr.text(((j%cols)*tile+6,(j//cols)*tile+126),f"{SPECS[int(te_y[j])][0]} -> {SPECS[int(pcls[j])][0]}",fill=(0,0,0))
            ImageDraw.Draw(canvas); canvas.save(REPORTS_DIR/f'{args.tag}_visual_object_predictions.png')
    passed=all(r['test_clean']['accuracy']>=.90 and r['test_clean']['macro_f1']>=.90 for r in rows)
    payload={'stage':'M2.25','protocol':'reports/M2_25_视觉分辨物体方案.md','scope':'C prerequisite only: visual 6-way object identification + visible size/color readout from real MuJoCo RGB64; image-hash split; NOT dynamics, NOT JEPA action prediction, NOT unseen-object generalization, NOT mass/friction inference','classes':[s[0] for s in SPECS],'seeds':args.seeds,'epochs':args.epochs,'results':rows,'all_seeds_clean_acc_f1_ge90pct':passed,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(f"wrote {args.out} | all_clean_acc_macroF1>=90pct={passed} | wall={payload['wall_seconds_total']:.1f}s",flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
