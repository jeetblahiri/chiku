"""Run the complete three-inner-fold evaluation for the models in Supplement S6."""
import argparse
import time
from pathlib import Path
import json
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from eval_benchmarks import load_task, load_model, extract_embeddings, precompute_bg, _fit_probe

def fit(X,td,device):
    pid,y=td['pid'],td['y']
    binary=td['binary']
    m=len(np.unique(pid))
    k=m if m<=15 else 5
    preds=np.zeros((len(y),td['n_classes']))
    seen=np.zeros(len(y),int)
    params=[]
    for a,b in GroupKFold(k).split(X,y,pid):
        assert not set(pid[a]) & set(pid[b])
        for i,j in GroupKFold(3).split(X[a],y[a],pid[a]):
            assert not set(pid[a[i]]) & set(pid[a[j]])
            assert min(len(np.unique(y[a[i]])),len(np.unique(y[a[j]])))>=2
        probs,c=_fit_probe(X[a],y[a],pid[a],None,None,X[b],binary,device=device,fast_inner=False)
        preds[b]=probs
        seen[b]+=1
        params.append(c)
    assert (seen==1).all() and np.isfinite(preds).all()
    def metric(i):
        return 100*(roc_auc_score(y[i],preds[i,1]) if binary else balanced_accuracy_score(y[i],preds[i].argmax(1)))
    macro=[metric(pid==s) for s in sorted(set(pid)) if len(set(y[pid==s]))>1]
    return dict(score=metric(np.arange(len(pid))),macro=float(np.mean(macro)),n_ids=m,n_scored=len(macro),
                outer=k,inner=3,n=len(y),selected_C=params)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',default='work/followup_cache')
    ap.add_argument('--runs',default='results/runs_v2',type=Path)
    ap.add_argument('--plan',default='study/followup.json',type=Path)
    ap.add_argument('--out',default='results/followup/cv',type=Path)
    ap.add_argument('--tasks',nargs='+',default=['siena','tusl','bcic2a'])
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--wait',type=int,default=0,help='Seconds to wait for remaining checkpoint files')
    args=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    all_runs=[key+'_r'+str(s) for key in json.loads(args.plan.read_text())['cv']
              for s in range(5 if 'distill' in key else 3)]
    all_runs.append('analytic')
    def ckpt(name):
        return args.runs/(all_runs[0] if name=='analytic' else name)/'embed.pt'
    data={t:load_task(t,args.cache,args.cache) for t in args.tasks}
    bg={t:precompute_bg(td,device) for t,td in data.items()}
    todo=sorted(all_runs)[args.shard::args.shards]
    stop=time.time()+args.wait
    while todo:
        key=next((k for k in todo if ckpt(k).exists()),None)
        if key is None:
            if time.time()>=stop: raise FileNotFoundError(todo)
            time.sleep(8)
            continue
        todo.remove(key)
        model,stats=load_model(str(ckpt(key)),device)
        ro='analytic' if key=='analytic' else 'chiku_peak'
        for task,td in data.items():
            path=args.out/(key+'__'+task+'.json')
            if path.exists(): continue
            start=time.time()
            features=extract_embeddings(None if key=='analytic' else model,stats,td,device,
                                        batch=256,bg_pre=bg[task],readouts=[ro])[ro]
            result=fit(features,td,device)
            result.update(run=key,task=task,readout=ro)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
            print(key,task,round(result['score'],4),round(time.time()-start,2),flush=True)
        del model
if __name__=='__main__':
    main()
