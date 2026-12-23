"""Use final frozen probes to assess early loss and task-specific EEG diagnostics."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import csv
import numpy as np
from scipy.stats import spearmanr
from reproduce import RUNS, TEN, LP, T, eta, score, read, mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'derived'
OUT.mkdir(exist_ok=True)

def export(name, rows):
    with (OUT / (name+'.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def tab(name, header, rows):
    spec = 'l' + 'r' * (len(header)-1)
    content = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+'@{}}',
               r'\toprule', ' & '.join(header)+r' \\',r'\midrule']
    content.extend(' & '.join(map(str,row))+r' \\' for row in rows)
    content.append(r'\bottomrule\end{tabular*}')
    (ROOT/'tables'/(name+'.tex')).write_text('\n'.join(content)+'\n')

def series(k):
    return next(label for prefix,label in [
        ('v2_ms_', 'Multi'),('v2_tuh_', 'Public'),('v2_p1','Objective'),
        ('v2_msd4_', 'Compression'),('v2_ms','Supply')] if k.startswith(prefix))

def rho(x,y):
    return float(spearmanr(x,y).statistic)

def fit(x,y,g):
    # Each experiment series is predicted once, with no seed from that series in training.
    X=np.column_stack([np.ones(len(y)),x])
    pred=np.empty_like(y)
    for group in np.unique(g):
        mask=g!=group
        pred[~mask]=X[~mask]@np.linalg.lstsq(X[mask],y[mask],rcond=None)[0]
    return pred

def diagnostics():
    configs=defaultdict(list)
    for k in sorted(RUNS):
        if all((k,LP,t) in T for t in TEN):
            configs[k[:-3] if k[-3:-1]=='_r' else k].append(k)
    assert len(configs)==87 and sum(map(len,configs.values()))==225
    components=['state','event','location']
    rows=[]
    for k,runs in configs.items():
        row=dict(config=k,series=series(k),seeds=len(runs),parameters=int(RUNS[runs[0]]['parameters']),updates=int(RUNS[runs[0]]['steps']))
        for key in components+['eta']:
            row[key]=mean(eta(r,LP,'dev',key) for r in runs)
        for t in TEN:
            row[t]=mean(T[r,LP,t] for r in runs)
        row['overall']=mean(row[t] for t in TEN)
        rows.append(row)
    export('configurations',rows)
    g=np.array([r['series'] for r in rows])
    print('Series:',np.unique(g,return_counts=True))
    col=lambda t: np.array([r[t] for r in rows])
    labels=['TUAB','TUSZ','Siena','Sleep','BCI-IV-2a','PhysioMI','Slowing','P300','LRP','N2pc','Overall']
    summary=[]
    preds=[]
    for task,label in zip((*TEN,'overall'),labels):
        y=col(task)
        result=dict(task=task)
        for key in components+['eta']:
            result[key]=rho(col(key),y)
        budget=np.log(np.column_stack([col('parameters'),col('updates')]))
        for key,x in [('baseline',np.empty((len(y),0))),('eta',col('eta')),('state',col('state')),
                      ('joint',np.column_stack([col(c) for c in components])),('budget',budget),
                      ('augmented',np.column_stack([budget,col('state')]))]:
            p=fit(x,y,g)
            error=np.abs(y-p)
            result[key+'_mae']=np.mean(error)
            for j,r in enumerate(rows):
                preds.append(dict(task=task,config=r['config'],series=g[j],predictor=key,
                                  observed=y[j],estimate=p[j],error=error[j]))
        summary.append(result)
        print(label,*(f'{v:.2f}' for v in list(result.values())[1:]))
    export('diagnostic_summary',summary)
    export('out_of_series',preds)
    tab('alignment',['Task','State','Event','Location',r'$\eta$','Mean',r'$\eta$','State','Joint','Budget','Budget+S'],
        [[label]+[f'{x:.2f}' for x in list(r.values())[1:]] for label,r in zip(labels,summary)])
    within=[dict(series=j,task=t,state=rho(col('state')[g==j],col(t)[g==j])) for j in np.unique(g) for t in TEN]
    export('within_series',within)
    for t in ['sleepedf','tusl','bcic2a']:
        print(t,[(j,round(rho(col('state')[g==j],col(t)[g==j]),2)) for j in np.unique(g)])

def matching():
    v={(r['run'],int(r['updates'])):float(r['val_loss']) for r in read('validation')}
    rows=[]
    for sz,opt,seed in product('sml',['adamw','muon'],range(3)):
        def get(n):
            k=f'v2_ms_chiku_{sz}_{opt}_w{n}k_r{seed}'
            assert int(RUNS[k]['steps'])==n*1000//128
            return dict(run=k,early=v[k,6000],end=v[k,n*1000//128],
                        **{t:T[k,LP,t] for t in TEN},overall=score(k,LP))
        a,b=get(800),get(1600)
        rows.extend([a,b])
    export('loss_transfer',rows)
    diff=lambda field: np.diff(np.array([r[field] for r in rows]).reshape(-1,2)).ravel()
    summary=[]
    for t,l in zip((*TEN,'overall'),['TUAB','TUSZ','Siena','Sleep','BCI-IV-2a','PhysioMI','Slowing','P300','LRP','N2pc','Overall']):
        d=diff(t)
        agreement=lambda field:int(np.sum(diff(field)*d<0))
        a=dict(task=t,short=mean(r[t] for r in rows[::2]),long=mean(r[t] for r in rows[1::2]),
               gain=d.mean(),early=agreement('early'),end=agreement('end'),ties=int(sum(d==0)))
        print(l, *(round(x,3) for x in list(a.values())[1:]))
        summary.append(a)
    export('agreement',summary)
    tab('agreement',['Task','Short','Long','Change','At 6,000','At completion','Ties'],
        [[l]+[f"{a[k]:.2f}" for k in ('short','long','gain')]+[a[k] for k in ('early','end','ties')]
         for l,a in zip(['TUAB','TUSZ','Siena','Sleep','BCI-IV-2a','PhysioMI','Slowing','P300','LRP','N2pc','Overall'],summary)])
    print('Loss and LP signs',np.sign(diff('early')),np.sign(diff('end')),np.sign(diff('overall')))

if __name__=='__main__':
    matching()
    diagnostics()
