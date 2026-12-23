"""Summarize the saved frozen-probe evaluations. All scores are in percentage points."""
import argparse
import json
from statistics import mean
from pathlib import Path
from alignment import ROOT, RUNS, eta, export, tab

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,default=ROOT/'analysis'/'inputs'/'frozen')
args=parser.parse_args()
models = {f'Chiku-{k.upper()}':[f'v2_ms_chiku_{k}_muon_w1600k_r{i}' for i in range(3)]
          for k in 'lms'}
models['Flat-Wave M']=[f'v2_ms_W_m_muon_w1600k_r{i}' for i in range(3)]
models.update({'PRATIBHA-2':['pratibha2'],'AXON':['axon'],'CBraMod':['cbramod']})
keys=['global_peak','full','mean_only','max_only','local_only','plus_time']
perm=['shuffle1101','shuffle1102','shuffle1103']
rows=[]
def get(run,task,rank):
    obj=json.loads((args.input/f'{run}__{task}.json').read_text())
    assert obj['run']==run and obj['task']==task and obj['bins']==4
    assert obj['sites']==(19 if run in RUNS else 22)
    scores=obj['scores'][str(rank)]
    assert set(scores)==set(keys+perm)
    vals={k:scores[k]['test'] for k in keys}
    vals['shuffle']=mean(scores[k]['test'] for k in perm)
    choice=max(keys,key=lambda k:scores[k]['validation'])
    vals['selected']=scores[choice]['test']
    rows.append(dict(run=run,task=task,rank=rank,choice=choice,**vals))
    return vals

table=[]
for rank in [128,64]:
    for model,runs in models.items():
        scores=[get(k,'bcic2a',rank) for k in runs]
        vals=[mean(x[key] for x in scores) for key in [*keys,'shuffle','selected']]
        row=[model,rank]+[f'{x:.2f}' for x in vals]
        print(*row)
        table.append(row)
    z=[r for r in rows if r['rank']==rank and '_chiku_' in r['run']]
    for key in [*keys,'shuffle','selected']:
        delta=[r[key]-r['full'] for r in z]
        print(rank,key,round(mean(delta),3),sum(x>0 for x in delta),sum(x==0 for x in delta))
tab('pooling',['Model','Rank','Global','Full','Means','Maxima','Local','+Time','Shuffled','Selected'],table)
table=[]
for c in ('0.25','1','4'):
    runs=[f'v2_msf_state_s_c{c}_r{i}' for i in range(3)]
    summary=[]
    for run in runs:
        meta=RUNS[run]
        assert meta['loss']=='state' and meta['size']=='s' and meta['optimizer']=='adamw'
        values=[float(meta['validation']),eta(run,'learned_peak','dev','state')]
        values.extend(get(run,t,rank)['full'] for rank in (128,64) for t in ('tusl','bcic2a'))
        summary.append(values)
    v=list(map(mean,zip(*summary)))
    row=[int(meta['steps']),f"{int(meta['steps'])*128:,}"]+[f"{x:.3f}" if i<2 else f"{x:.2f}" for i,x in enumerate(v)]
    table.append(row)
    print(*row)
tab('budgets',['Updates','Windows','Loss','State','TUSL 128','BCI 128','TUSL 64','BCI 64'],table)
table=[]
for rank in [128,64]:
    for model in ('Chiku-L','Chiku-M','Chiku-S'):
        vals=[get(k,'erpcore_p3',rank) for k in models[model]]
        table.append([model,rank]+[f"{mean(v[key] for v in vals):.2f}" for key in [*keys,'shuffle','selected']])
    z=[r for r in rows if r['rank']==rank and r['task']=='erpcore_p3']
    delta=[r['plus_time']-r['full'] for r in z]
    print('P300',rank,mean(delta),sum(x>0 for x in delta))
tab('p3pool',['Model','Rank','Global','Full','Means','Maxima','Local','+Time','Shuffled','Selected'],table)
assert len(rows)==84
export('pooling_scores',rows)
