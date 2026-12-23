"""Regenerate the preprint's design comparisons with NumPy and Matplotlib."""
import csv, json
from pathlib import Path
from collections import Counter
from statistics import mean, stdev
from math import sqrt
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
root=base.parent
def records(name):
    with (base/'inputs'/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)
def values(name,keys,value='score'):
    lst=list(records(name))
    z={tuple(r[k] for k in keys):float(r[value]) for r in lst}
    assert len(z)==len(lst)
    return z
runs={r['run']:r for r in records('runs')}
early={r['run']:r for r in records('exploratory')}
assert len(early)==613 and sum(int(r['steps'])>0 for r in early.values())==520
assert len(runs)==427 and sum(int(r['steps'])>0 for r in runs.values())==409
T=values('transfer',('run','readout','task'))
E=values('eta',('run','readout','split'),'eta')
S=values('spatial',('run','readout','task'))
CV=values('cv_matched',('run','task'))
assert len(CV)==111 and all(int(r['inner'])==3 for r in records('cv_matched'))
assert len(S)==1080 and all(int(r['rank'])==128 for r in records('spatial'))
six=('tuab','tusz','siena','sleepedf','bcic2a','physiomi')
seven=six+('tusl',)
ten=seven+('erpcore_p3','erpcore_lrp','erpcore_n2pc')
LP,PA='learned_peak','chiku_peak'
assert Counter(sum((k,LP,t) in T for t in ten) for k in runs)=={10:225,3:6,0:196}
assert sum((k,LP,'test') in E for k in runs)==164
assert sum((k,LP,'dev') in E for k in runs)==427
enc=json.loads((base/'inputs/hardware_profile_cpu.json').read_text())['models']
def group(size,opt='muon',draws=1600):
    return 'v2_ms_chiku_%s_%s_w%dk'%(size,opt,draws)
def seeds(k):
    return [k+'_r'+str(i) for i in range(5 if '_msd4_' in k else 3)] if k.startswith('v2_') else [k]
def scores(k,tasks=ten,ro=PA,cv=False):
    if k.startswith('ext_') and ro==PA: ro='peak_analytic'
    return np.array([mean(CV[a,t] if cv and t in ('siena','tusl','bcic2a') else T[a,ro,t] for t in tasks) for a in seeds(k)])
def avg(k,*args,**kwargs):return scores(k,*args,**kwargs).mean()
def se(x):return stdev(x)/sqrt(len(x))
grades=[group(c) for c in 'lms']+['v2_tuh_dual_s_muon_w800k','v2_msd4_distill_t2_w400k']
ext=['ext_'+c for c in ['pratibha2','axon','reve','cbramod','luna']]
for b in ('ssm','conv','tf','cc'):
    for o in ('mae','obj'):
        d=[float(early[f's1a_{b}_{o}_s_w400k_r{i}']['eta'])-float(early[f's1a_{b}_{o}_s_twin_r{i}']['eta']) for i in range(3)]
        print('screen gain',b,o,round(mean(d),4),round(se(d),4))
print('t2 direct, LP, +A',avg('v2_msd4_direct_t2_w400k'),avg(grades[-1],ro=LP),avg(grades[-1]))
def table(key,fmt,head,lines):
    data=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+fmt+'@{}}',
      r'\toprule\rowcolor{tblHead}',head+r' \\',r'\midrule']
    for row in lines:
        data.append(r'\midrule' if not row else ' & '.join(row)+r' \\')
    data.append(r'\bottomrule\end{tabular*}')
    (root/'tables'/(key+'.tex')).write_text('\n'.join(data)+'\n')
lines=[]
for opt in ('adamw','muon'):
    for n in (800,1600):
        if lines: lines.append([])
        for c in 'sml':
            k=group(c,opt,n)
            sr=[runs[s]for s in seeds(k)]
            assert all(int(r['steps'])*int(r['batch'])==1000*n and r['optimizer']==opt and r['loss']=='dual_nll' for r in sr)
            pf=mean(int(r['flops']) for r in sr)*1e-15
            vals=[scores(k,ten,r) for r in ('global',LP,PA)]
            lines.append(['AdamW' if opt=='adamw' else 'Muon',str(n*1000//128),c.upper(),f"{enc[c]['enc_params']/1e6:.2f}",f'{pf:.2f}']+[f"{v.mean():.2f}" for v in vals[:2]]+['$%.2f \\pm %.2f$'%(v.mean(),se(v)) for v in vals[2:]])
table('crossed','lrrrrrrr',r'Optimizer & Steps & Size & Enc. M & PFLOP & Global & LP & Peak+A',lines)
for ro in (LP,PA):
    a=np.array([[[scores(group(c,o,n),ten,ro) for c in 'sml']for n in (800,1600)]for o in ('adamw','muon')])
    print(ro,'order optimizer, draws, size, seed',a.mean(axis=-1))
    for axis in (0,1,2):
        dif=np.take(a,-1,axis)-np.take(a,0,axis)
        print('matched',axis, np.round(dif.mean(axis=-1),4),dif.mean(),(dif>0).sum(),dif.size)
rows=[]
pts=[]
for obj in ('dual_nll','state'):
    keys=sorted({k for k,_,_ in S if runs[k]['loss']==obj})
    assert len(keys)==18
    modes=['global_peak','site','perm_1101','perm_1102','perm_1103']
    z=np.array([[[S[k,r,t] for t in six]for r in modes]for k in keys])
    v=np.stack((z[:,0],z[:,1],z[:,2:].mean(axis=1)),axis=1)
    g=v[:,1]-v[:,0]
    assert np.all(v.mean(2)[:,1]>v.mean(2)[:,0]) and np.all(v.mean(2)[:,1]>v.mean(2)[:,2])
    pts.append((g,v.mean(2)))
    print(obj, v.mean((0,2)),g.mean(axis=0),g[:,[0,1,2,3,5]].mean())
for i,t in enumerate(['TUAB','TUSZ','Siena','Sleep-EDF','BCI-IV-2a','PhysioMI','Mean']):
    if i==6:rows.append([])
    row=[t]
    for g,v in pts:
        u=g[:,i] if i<6 else g.mean(1)
        row += [f'{u.mean():+.2f}',f'{u.min():+.2f}',f'{u.max():+.2f}',str((u>0).sum())+'/18']
    rows.append(row)
table('by_task','lrrrrrrrr','Task & Dual & Min & Max & Gains & Spectral & Min & Max & Gains',rows)

ink='#122C47'
blue='#245FB3'
teal='#007670'
ochre='#AC5120'
mute='#4A6076'
rule='#D6E0E9'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.1,'font.family':'DejaVu Sans','text.color':ink,
    'axes.labelcolor':ink,'axes.edgecolor':rule,'xtick.color':mute,'ytick.color':mute,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def save(fig,name):
    fig.savefig(root/'figures'/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.05,2.41))
fig.subplots_adjust(left=.083,right=.98,top=.81,wspace=.29,bottom=.24)
for idx,(ax,ro) in enumerate(zip(axs,(LP,PA))):
    ax.set_title(['A    Learned site features','B    Site features and analytic spectra'][idx],loc='left',weight='bold',fontsize=8.8,pad=8)
    ax.set_ylim(65.2,69.3)
    ax.set_yticks([66,67,68,69])
    ax.grid(axis='y',color=rule,lw=.6)
    ax.set_xlim(-.12,2.12)
    ax.set_xticks([0,1,2],['S   2.51M','M   8.48M','L   23.74M'])
    if not idx:ax.set_ylabel('Overall score')
    for opt,col,mark in [('adamw',ochre,'s'),('muon',blue,'o')]:
        for n,ls in [(800,'--'),(1600,'-')]:
            z=[scores(group(c,opt,n),ten,ro) for c in 'sml']
            ax.errorbar([0,1,2],[u.mean() for u in z],yerr=[se(u) for u in z],color=col,ls=ls,marker=mark,ms=4.1,lw=1.25,elinewidth=.85,capsize=2,markerfacecolor='white' if n==800 else col,label=('AdamW' if opt=='adamw' else 'Muon')+('   800k' if n==800 else '   1.6M'))
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.51,-.006),frameon=False,fontsize=7.8)
save(fig,'choices')
fig=plt.figure(figsize=(7.05,2.62))
ax=fig.add_axes([.076,.17,.303,.685])
ax.set_title('A    Spatial control',loc='left',fontsize=9,weight='bold',pad=11)
ax.set_xlim(-.2,2.2)
ax.set_ylim(60,73)
ax.set_yticks([60,63,66,69,72])
ax.grid(axis='y',color=rule,lw=.6)
ax.set_xticks([0,1,2],['Global','Sites','Shuffled'])
for i,(_,v) in enumerate(pts):
    color=(teal,ochre)[i]
    for vec in v:ax.plot([0,1,2],vec,c=color,alpha=.20,lw=.68)
    ax.plot([0,1,2],v.mean(0),c=color,marker=('o','s')[i],ms=4,lw=1.75)
ax=fig.add_axes([.55,.17,.426,.685])
ax.set_title('B    Site minus global score by task',loc='left',fontsize=9,weight='bold',pad=11)
ax.axvline(0,color=ink,lw=.8)
ax.set_yticks(range(6),['TUAB','TUSZ','Siena','Sleep-EDF','BCI-IV-2a','PhysioMI'])
ax.set_ylim(5.5,-.5)
ax.set_xticks([-4,0,4,8,12,16])
ax.grid(axis='x',color=rule,lw=.55)
for i,(g,_) in enumerate(pts):
    color=(teal,ochre)[i]
    for k,vals in enumerate(g.T):
        y=k+(.13 if i else -.13)
        ax.scatter(vals,np.full(18,y),s=5,c=color,alpha=.28,linewidth=0)
    ax.scatter(g.mean(0),np.arange(6)+(.13 if i else -.13),c=color,edgecolors='white',linewidths=.55,marker=('o','s')[i],s=28,zorder=4,label=('Dual target','Spectral target')[i])
fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,-.015),frameon=False,fontsize=8)
save(fig,'sites')

# The early screen used different seed counts in the two arms.
def earlyrows(prefix, split='dev'):
    return [row for k,row in early.items() if k.startswith(prefix+'_r') and row['split']==split]

def score_se(rows):
    vals=[float(r['eta']) for r in rows]
    return f'${mean(vals):.3f} \\pm {se(vals):.3f}$'
lines=[]
for tier in ['t1','t2','t3','xs','s']:
    a,b=[earlyrows(f's4_{arm}_{tier}_w400k') for arm in ('best','distill')]
    assert (len(a),len(b))==(5,3)
    d=mean(float(r['eta']) for r in b)-mean(float(r['eta']) for r in a)
    lines.append([tier.upper() if tier=='s' else tier, f"{int(a[0]['params']):,}",score_se(a),score_se(b),f'{d:+.3f}'])
table('c1_distill','lrrrr',r'Size & Training parameters & Direct (5 seeds) & Distilled (3 seeds) & Difference',lines)
lines=[]
for tier in ['t3','S','M']:
    for opt in ['AdamW','Muon']:
        rows=earlyrows(f's5_chiku_{tier.lower()}_{opt.lower()}_w800k','test')
        assert len(rows)==3
        lines.append([tier,opt,score_se(rows)]+[f'{mean(float(r[k]) for r in rows):.3f}' for k in ('state','event','where')])
table('c1_last','llrrrr',r'Size & Optimizer & $\etatest$ & State & Event & Location',lines)


# The teacher was the specific AdamW run used to generate token targets.
# The Muon L benchmark row averages three different runs.
teacher=group('l','adamw')+'_r0'
counts=json.loads((base/'inputs/external_counts.json').read_text())
def frozen_row(name,count,ids,lp=LP,fused=PA):
    def metric(tasks,readout):
        return mean(T[k,readout,t] for k in ids for t in tasks)
    vals=[metric(ten,lp),metric(('tusl',),fused),metric(ten,fused)]
    return [name, f'{count:,}', str(len(ids))]+[f'{v:.2f}' for v in vals]
lines=[frozen_row('Teacher L (AdamW)',enc['l']['enc_params'],[teacher]),
       frozen_row('Chiku-L (Muon)',enc['l']['enc_params'],seeds(group('l'))),[]]
for tier in ['t1','t2','t3','xs','s']:
    group_id='v2_msd4_distill_'+tier+'_w400k'
    lines.append(frozen_row('Distilled '+('S' if tier=='s' else tier),enc[tier]['enc_params'],seeds(group_id)))
lines.append([])
for k,name in zip(ext,['PRATIBHA-2','AXON','REVE','CBraMod','LUNA']):
    lines.append(frozen_row(name,counts[k],[k],'peak','peak_analytic'))
table('teacher','lrrrrr','Model & Parameters & Runs & Learned & TUSL & Overall',lines)
print('Student t2, overall by seed',scores(grades[-1]))
print('t2 encoder reduction vs L',enc['l']['enc_params']/enc['t2']['enc_params'])
print('t2 encoder reduction vs smallest external',min(counts.values())/enc['t2']['enc_params'])
