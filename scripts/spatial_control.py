"""Same-rank control for the six matched objective comparisons. No test-time tuning."""
import argparse
from pathlib import Path
import time
import json
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from eval_benchmarks import load_model, load_task, _score_predictions

TASKS = ('siena','bcic2a','sleepedf','physiomi','tuab','tusz')
RANK = 128
SHUFFLES = (1101,1102,1103)
CS = (.001,.01,.1,1.)

@torch.no_grad()
def embed(model, td, device):
    parts=[]
    for i in range(0,len(td['y']),256):
        x=torch.as_tensor(np.array(td['X'][i:i+256],copy=True),dtype=torch.float32,device=device)
        mask=td['mask']
        m=None if mask is None or td['op'] is not None else torch.as_tensor(mask[i:i+256],device=device)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            d=model.embed_blocks(x,m,td['op'])
        parts.append(torch.cat([d[k].float() for k in ['global','global_max','sites','sites_max']],dim=1))
    return torch.cat(parts,dim=0)

def variants(x):
    # Permute raw site pairs before training-fold calibration. Global coordinates stay fixed.
    n,width=x.shape
    assert width%40==0
    d=width//40
    g=x[:,:2*d]
    yield 'global_peak',g
    yield 'site',x
    local=x[:,2*d:].view(n,2,19,d)
    for seed in SHUFFLES:
        rng=torch.Generator(device=x.device).manual_seed(seed)
        ix=torch.rand(n,19,device=x.device,generator=rng).argsort(1)
        perm=local.gather(2,ix[:,None,:,None].expand(-1,2,-1,d))
        yield 'perm_'+str(seed),torch.cat([g,perm.flatten(1)],1)

@torch.no_grad()
def project(x,tr,te):
    # Truncated randomized PCA using a 160-dimensional range and three power iterations.
    # The small symmetric eigensystem avoids an SVD of the entire feature matrix.
    idx=lambda z:torch.as_tensor(z,dtype=torch.long,device=x.device)
    a=x.index_select(0,idx(tr))
    sd,mu=torch.std_mean(a,dim=0,unbiased=False)
    inv=torch.where(sd>1.e-12,1/sd,1.)
    a.sub_(mu).mul_(inv)
    b=x.index_select(0,idx(te)).sub_(mu).mul_(inv)
    assert min(a.shape)>160
    gen=torch.Generator(device=x.device).manual_seed(0)
    v=torch.randn(a.shape[1],160,generator=gen,device=x.device)
    def orth(z): return torch.linalg.qr(z,mode='reduced')[0]
    for _ in range(3):
        v=orth(a.T@orth(a@v))
    z=a@v
    cov=z.double().T@z.double()
    _,eig=np.linalg.eigh(cov.cpu().numpy())
    v=v@torch.as_tensor(eig[:,-RANK:].copy(),device=x.device,dtype=x.dtype)
    # Whiten retained components with training statistics to condition the probe.
    atr=a@v
    scale=atr.std(0,unbiased=False).clamp_min(1.e-8)
    return (atr/scale).cpu().numpy().astype(float),((b@v)/scale).cpu().numpy().astype(float)

def probe(x,td):
    y=td['y']
    pid=td['pid']
    tr,va,te=[np.where(td['split']==s)[0] for s in ('train','val','test')]
    assert not set(pid[te]) & set(pid[np.r_[tr,va]])
    folds=[(tr,va)] if len(va) else [(tr[i],tr[j]) for i,j in GroupKFold(3).split(tr,y[tr],pid[tr])]
    def predict(a,labels,b,c):
        clf=LogisticRegression(C=c,max_iter=1500,class_weight='balanced',solver='lbfgs').fit(a,labels)
        if np.max(clf.n_iter_)>=clf.max_iter: raise RuntimeError('Probe reached its iteration limit')
        return clf.predict_proba(b)
    scores=[]
    for i,j in folds:
        assert not set(pid[i]) & set(pid[j])
        a,b=project(x,i,j)
        values=[]
        for c in CS:
            p=predict(a,y[i],b,c)
            values.append(roc_auc_score(y[j],p[:,1]) if td['binary'] else balanced_accuracy_score(y[j],p.argmax(1)))
        scores.append(values)
    c=CS[np.argmax(np.mean(scores,axis=0))]
    alltrain=np.r_[tr,va]
    a,b=project(x,alltrain,te)
    p=predict(a,y[alltrain],b,c)
    rec=td['rec'][te] if td['rec'] is not None else None
    m=_score_predictions(y[te],p,td['binary'],rec)
    metric='auroc_rec' if rec is not None else ('auroc' if td['binary'] else 'bacc')
    return dict(score=m[metric],C=c,metric=metric,n_test=len(te),n_people=len(set(pid[te])))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',default='study/followup.json',type=Path)
    ap.add_argument('--out',default='results/followup/whitened',type=Path)
    ap.add_argument('--runs',default='results/runs_v2',type=Path)
    ap.add_argument('--cache',default='work/followup_cache',type=Path)
    ap.add_argument('--wait',type=int,default=0)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    plan=json.loads(args.plan.read_text())['spatial']
    runs=[run+f'_r{s}' for name,a,b in plan for s in range(3) for run in (a,b)]
    assert len(set(runs))==36
    tasks={}
    stop=time.time()+args.wait
    todo=[(run,t) for run in runs for t in TASKS if not (args.out/(run+'__'+t+'.json')).exists()]
    last=None
    while todo:
        pair=next(((run,t) for run,t in todo if (args.runs/run/'embed.pt').exists() and
                   (args.cache/(t+('_meta' if t in ('tuab','tusz') else '')+'.npz')).exists()),None)
        if pair is None:
            if time.time()>stop: raise RuntimeError('Missing inputs for '+str(todo))
            time.sleep(8)
            continue
        todo.remove(pair)
        run,t=pair
        start=time.time()
        if t not in tasks: tasks[t]=load_task(t,args.cache,args.cache)
        if last!=run:
            model,stats=load_model(str(args.runs/run/'embed.pt'),device)
            last=run
        td=tasks[t]
        blocks=embed(model,td,device)
        scores={k:probe(x,td) for k,x in variants(blocks)}
        del blocks
        item=dict(run=run,task=t,rank=RANK,readouts=scores)
        out=args.out/(run+'__'+t+'.json')
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(item,allow_nan=False))
        tmp.replace(out)
        print(run,t,'done',round(time.time()-start,2),'remaining',len(todo),flush=True)
if __name__=='__main__':
    main()
