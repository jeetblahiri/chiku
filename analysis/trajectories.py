"""Summarize repeated pretraining validation measurements and plot schedule contrasts.

Each row in inputs/validation.csv is a periodic validation pass from one log.
No task labels or downstream scores enter the timing comparison.
"""
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

root = Path(__file__).resolve().parent.parent
inputs = root / 'analysis' / 'inputs'

def rows(file):
    with (inputs / file).open() as f:
        yield from DictReader(f)

runs = {r['run']: r for r in rows('runs.csv')}
traces = defaultdict(dict)
for row in rows('validation.csv'):
    k, u = row['run'], int(row['updates'])
    assert u not in traces[k]
    assert int(row['validation_windows']) == 2048
    assert int(row['microbatch']) * int(row['grad_accum']) == 128
    traces[k][u] = float(row['val_loss'])

# Student training logs use the current distillation batch in the validation
# field. Direct controls have genuine held-out loss and enter this inventory.
eligible = {k for k,r in runs.items() if int(r['steps']) and r['loss'] != 'distill'}
assert set(traces) == eligible and len(traces) == 384
for k, trace in traces.items():
    n = int(runs[k]['steps'])
    assert list(trace) == list(range(1000, n, 1000)) + [n]
    assert np.all(np.isfinite(list(trace.values())))
repeated = {k: list(t.values()) for k,t in traces.items() if len(t) >= 2}

groups = [
    ('Objective screen', ('p1','p1b')),
    ('Fixed computation', ('msf',)),
    ('Matched updates', ('msu',)),
    ('Data supply', ('msd','msp','mss')),
    ('Public transfer', ('tuh',)),
    ('Multi-site transfer', ('ms',)),
    ('Direct student controls', ('msd4',)),
]
summary = [
    r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}',
    r'\toprule\rowcolor{tblHead}Series & Eligible & Repeated & Checks & Lower at end & Minimum at end \\',
    r'\midrule'
]
total = np.zeros(5,dtype=int)
for name, tags in groups:
    keys = [k for k in eligible if k.split('_')[1] in tags]
    obs = [repeated[k] for k in keys if k in repeated]
    counts = np.array([len(keys), len(obs), sum(map(len,obs)),
                       sum(t[-1] < t[0] for t in obs), sum(t[-1] == min(t) for t in obs)])
    summary.append(' & '.join([name, *map(str,counts)]) + r' \\')
    total += counts
assert list(total) == [384,336,1952,327,225]
summary += [r'\midrule', ' & '.join([r'\textbf{Total}', *[r'\textbf{'+str(x)+'}' for x in total]]) + r' \\',
            r'\bottomrule\end{tabular*}']
(root/'tables'/'history.tex').write_text('\n'.join(summary)+'\n')
print('Repeated checks per run', sorted(Counter(map(len,repeated.values())).items()))
print('Totals', total)

# 3 sizes x 2 optimizers x 3 seeds, each with separate short and long runs.
def trajectory(size, optimizer, n, seed):
    key = f'v2_ms_chiku_{size}_{optimizer}_w{n}k_r{seed}'
    assert runs[key]['loss'] == 'dual_nll' and runs[key]['corpus'] == 'Multi'
    assert int(runs[key]['steps'])*128 == n*1000
    return list(traces[key].values())

def schedule(n):
    return np.array([[[trajectory(s,o,n,i) for i in range(3)]
                      for o in ['adamw','muon']] for s in 'sml'])

short, long = schedule(800), schedule(1600)
assert short.shape == (3,2,3,7) and long.shape == (3,2,3,13)
for a in (short,long):
    gap = a[:,0] - a[:,1]
    print('AdamW minus Muon at each check',gap.mean((0,1)))
    assert np.all(gap > 0) and np.all(gap[:,:,0] > gap[:,:,-1])
# Last shared periodic validation (6,000 updates), then each planned end.
changes = []
for t in [5,-1]:
    d = long[:,:,:,t] - short[:,:,:,t]
    changes.append(d.ravel())
    print('Short / long / lower for short', short[:,:,:,t].mean(),long[:,:,:,t].mean(),(d>0).sum())
    print('Long minus short by size and optimizer',d.mean(2))
assert np.sum(changes[0]>0)==14 and np.all(changes[1]<0)


