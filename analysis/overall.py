"""Rebuild the transfer tables and comparison plots from unrounded task scores."""
import re
from design import (T, E, CV, ten, LP, PA, root, base, grades, group, seeds, ext,
                    mean, se, scores, avg, table, np, plt, save, blue, ochre, rule, ink, teal, json)
from reproduce import contrasts

info=json.loads((base/'inputs/table_fields.json').read_text())
tasks=('tuab','tusz','tusl','siena','sleepedf','bcic2a','physiomi',*ten[-3:])
cols=['TUAB','TUSZ','TUSL','Siena','Sleep','BCI','Physio','P3','LRP','N2pc']
assert set(tasks)==set(ten)
L,M,S,TU,t2=grades
TM='v2_tuh_dual_m_muon_w800k'
flat='v2_ms_W_m_muon_w1600k'
spec='v2_ms_state_m_muon_w800k'
block='v2_ms_ccraw_m_adamw_w800k'
t3=t2.replace('_t2_', '_t3_')
ds=t2.replace('_t2_', '_s_')
refs=['PRATIBHA-2','AXON','REVE','CBraMod','LUNA']
names=dict(zip([L,M,S,TM,TU,t2,t3,ds,flat,spec,block,*ext,'analytic','riemann','eegnet'],
               ['Chiku-L','Chiku-M','Chiku-S','Chiku-TUH M','Chiku-TUH S','Distilled t2','Distilled t3','Distilled S','Flat-Wave M','Spectral M','Block-Wave M',*refs,'Analytic','Riemannian','EEGNet']))
def default(k):
    return k if k in ['analytic','riemann','eegnet'] else PA
def val(k,tasks=ten,ro=None,cv=False):
    return avg(k,tasks,ro or default(k),cv)
def fmt(x):return f'{x:.2f}'
def row(k,r=None):
    r=r or default(k)
    tag=names[k]+(' (learned)' if r==LP else ' (global)' if r=='global' else '')
    vals=scores(k,ten,r)
    out=fmt(vals.mean()) if len(vals)==1 else r'$%.2f \pm %.2f$'%(vals.mean(),se(vals))
    return [tag]+[fmt(val(k,[t],r)) for t in tasks]+[out]
def mark(lines,start=1):
    for idx in range(start,len(lines[0])):
        def number(r): return float(re.search(r'[0-9.]+',r[idx]).group())
        ranks=sorted({number(r)for r in lines if r and r[idx]!='--'},reverse=True)
        for r in lines:
            if not r or r[idx]=='--' or number(r) not in ranks[:2]:continue
            best=number(r)==ranks[0]
            if r[idx].startswith('$'):
                r[idx]=re.sub(r'[\d.]+',lambda m:('\\mathbf' if best else '\\underline')+'{'+m.group()+'}',r[idx],count=1)
            else:r[idx]=(r'\textbf' if best else r'\underline')+'{'+r[idx]+'}'
    return lines
def export(n,head,lines):
    table(n,'l'+'r'*(len(head)-1),' & '.join(head),lines)
lines=[row(L),row(L,LP),*[row(k)for k in [M,S,TM,TU,ds,t2,t3,spec,flat,block]],[]]
for k in ext:
    lines.append(row(k))
    if k in ext[:2]:lines.append(row(k,'global'))
lines+= [[],*[row(k)for k in ['analytic','riemann','eegnet']]]
# Keep the model label together in the manuscript table.
for entry in lines:
    if entry and entry[0] == 'Flat-Wave M':
        entry[0] = r'\mbox{Flat-Wave M}'
export('bench_main',['Model',*cols,'Overall'],mark(lines))
def validation(k):
    return [names[k]]+[fmt(val(k,[t],cv=True))for t in ['siena','bcic2a','tusl']]+[fmt(val(k)),fmt(val(k,cv=True))]
for tag,ks in [('grouped',[L,M,flat,*ext]),('cv_smalln',[L,M,S,TM,flat,t3,ds,t2,*ext,'analytic','riemann'])]:
    export(tag,['Model','Siena','BCI-IV-2a','TUSL','Fixed','With grouped estimates'],mark([validation(k)for k in ks]))
for tag in ('flag_multi_all','flag_tuh_all'):
    lines=[]
    for k,(name,) in info[tag]:
        result=[fmt(val(k,[t])) for t in tasks]
        v=scores(k)
        lines.append([name]+result+[fmt(val(k,ro=r)) for r in ['global',LP]]+[r'$%.2f \pm %.2f$'%(v.mean(),se(v))])
    lines.sort(key=lambda r:-float(r[-1][1:6]))
    export(tag,['Configuration',*cols,'Glob.','LP','Peak+A'],mark(lines))
for tag in ('phase1','msdata'):
    lines=[]
    for k,fields in info[tag]:
        if tag=='phase1':
            lines.append(fields+[fmt(avg(k,t,LP)) for t in [[tasks[-3]],[tasks[-2]],[tasks[-1]],tasks[-3:],ten]])
        else:
            if len(lines) in (14,22):lines.append([])
            lines.append(fields+[fmt(mean(T[k,LP,t]for t in tasks))])
    if tag=='phase1':
        table(tag,'llllrrrrrrrrr',r'Pretraining & Mask & Sup. & Loss & $\etadev$ & State & Event & Loc. & P3 & LRP & N2pc & ERP & Overall',mark(lines,8))
    else:export(tag,['Condition','Hours','IDs','Ratio',r'$\etadev$','State','Event','Loc.','Overall'],lines)
lines=[]
for tier,fields in zip(['t1','t2','t3','xs','s'],info['distill']):
    lines.append(fields+[r' $\to$ '.join(fmt(val('v2_msd4_'+mode+'_'+tier+'_w400k')) for mode in ('direct','distill'))])
export('distill',['Tier','Enc.','CPU ms','Direct (5)','Distill (5)',r'Gain ($p$)',r'90\% CI vs. Dir.~S',r'$p_{\rm NI}$',r'$p_{\neq 0}$',r'$\etatest$','Overall'],lines)
export('finetune',['Checkpoint',*cols[:7]],info['finetune'])
lines=[]
for k in [L,M,S,TM,ds,t3,t2,flat,*ext,'analytic']:
    modes=['global','global_peak','global_analytic','global_peak_analytic',LP,PA]
    if k in ext:modes=['global','peak','global_analytic','peak_analytic',None,PA]
    if k=='analytic':modes=[None]*5+['analytic']
    lines.append([names[k]]+[fmt(val(k,ro=r)) if r and (r==PA or (seeds(k)[0],r,'tuab')in T)else '--' for r in modes])
export('readout_fair',['Encoder','Glob.','M+X','Glob.+A','M+X+A','Site LP','Default'],mark(lines))
lines=[]
for k in [M,S,ds,flat,*ext,'analytic','eegnet']:
    x=np.array([val(L,[t])-val(k,[t])for t in tasks])
    loo=(x.sum()-x)/(len(x)-1)
    lines.append([names[k],f'{x.mean():+.2f}',f'{loo.min():+.2f}',cols[loo.argmin()],f'{loo.max():+.2f}',cols[loo.argmax()],str((loo>0).sum())+'/10'])
export('sensitivity',['Comparator','Full gap','Minimum','Omitted','Maximum','Omitted','Chiku-L ahead'],lines)
# The target and optimizer comparisons are paired by pretraining seed.
lines=[]; plotted=[]; counts=[]
for name,a,b in contrasts():
    typ,corpus,size,opt,n=name.split()
    tag=('MS' if corpus=='Multi' else 'TUH')+' '+size+' '+(('Muon' if opt=='muon' else 'AdamW') if typ=='Target' else n)
    if typ=='Update' and len(lines)==6:lines.append([])
    def change(r):return scores(a,ten,r)-scores(b,ten,r)
    def sens(r):return np.array([E[i,r,'test']-E[j,r,'test']for i,j in zip(seeds(a),seeds(b))])
    x=sens(LP);y=change(LP);g=change('global')
    plotted.append((tag,x,y,g))
    lines.append([tag,f'{x.mean():+.3f}',f'{y.mean():+.2f}',f'{g.mean():+.2f}',f"{change('global_peak').mean():+.2f}",f'{change(PA).mean():+.2f}',f'{sens(PA).mean():+.3f}',str(((x<0)&(y>0)).sum())+'/3'])
export('divergence',['Pair',r'$\Delta\eta$','LP','Global','M+X','Peak+A',r'$\Delta\eta$ (+A)','Seeds'],lines)
fig,axs=plt.subplots(1,3,figsize=(7.05,3.45))
fig.subplots_adjust(left=.185,right=.98,wspace=.16,bottom=.109,top=.838)
for i,ax in enumerate(axs):
    ax.set_title(['A   Site sensitivity','B   Site transfer','C   Global transfer'][i],fontweight='bold',fontsize=8.7,pad=9)
    ax.set_yticks(range(13),[r[0]if i==0 else '' for r in plotted],fontsize=7.2)
    ax.set_ylim(12.65,-.65)
    ax.axvline(0,color=ink,lw=.65)
    ax.axhline(5.5,color=rule,lw=.8)
    ax.grid(axis='y',color=rule,lw=.36)
    for z,r in enumerate(plotted):
        y=r[i+1]; c=teal if z<6 else blue
        ax.plot([min(y),max(y)],[z,z],color=c,lw=.88)
        ax.scatter(y,[z]*3,c=c,s=9,alpha=.62)
        ax.scatter(y.mean(),z,c=c,s=19,marker='D',edgecolors='white',linewidth=.42,zorder=5)
    ax.tick_params(labelsize=7.3)
    if i:
        yall=np.hstack([r[j] for r in plotted for j in (2,3)])
        ax.set_xlim(yall.min()-.18,yall.max()+.18)
fig.text(.015,.935,'+ Waveform',weight='bold',fontsize=7.6,color=teal)
fig.text(.015,.886,'+ Muon',weight='bold',fontsize=7.6,color=blue)
save(fig,'contrasts')
# Each comparator is shown in every task. No choice of a single favorable comparator.
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.90),gridspec_kw={'width_ratios':[1.21,1]})
fig.subplots_adjust(left=.112,right=.97,bottom=.195,top=.86,wspace=.45)
ax.set_title('A   Fixed participant splits',fontsize=8.8,weight='bold',loc='left',pad=9)
ax.set_yticks(range(10),cols,fontsize=7.5)
ax.set_ylim(9.65,-.65)
ax.set_xlim(30,100);ax.grid(axis='x',color=rule,lw=.48)
ax.set_xlabel('Task score')
for i,t in enumerate(tasks):
    x=[val(k,[t]) for k in ext]
    ax.plot([min(x),max(x)],[i]*2,color='#9AAABA',lw=.7)
    ax.scatter(x,[i]*5,color='#8494A8',s=12,alpha=.88,label='Published encoders' if i==0 else None)
    ax.scatter(val(L,[t]),i,s=30,color=teal,marker='D',edgecolor='white',linewidth=.45,zorder=4,label='Chiku-L'if i==0 else None)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,frameon=False,fontsize=7.1,columnspacing=.8,handletextpad=.18)
bx.set_title('B   Motor imagery on BCI-IV-2a',fontsize=8.8,weight='bold',loc='left',pad=9)
for k in [L,*ext,flat]:
    y=[val(k,['bcic2a'],cv=flag) for flag in (False,True)]
    c=teal if k==L else ochre if k==flat else '#8494A8'
    bx.plot([0,1],y,'o-',c=c,lw=1.65 if k==L else .91,ms=4 if k==L else 2.9)
    if k in (L,flat):bx.text(1.06,y[1],names[k],fontsize=7.2,color=c,weight='bold',va='center')
bx.set_ylim(36,56); bx.set_xlim(-.18,1.83);bx.set_yticks([36,40,44,48,52,56])
bx.set_xticks([0,1],['Fixed split','Leave one out'],fontsize=7.6)
bx.set_ylabel('Balanced accuracy (%)')
bx.grid(axis='y',color=rule,lw=.55)
fig.subplots_adjust(bottom=.24)
save(fig,'lead')
# NeuralBench. Retain the published normalized scores to avoid reversing rounding.
from design import records
pub=json.loads((base/'inputs/neuralbench_meta.json').read_text())
nb=[r for r in records('neuralbench')if r['axis']=='fixed']
protocols=['lpft_no-agg_attentive','frozen_no-agg_attentive']
nt=['dementia_diagnosis','audiovisual_stimulus','mismatch_negativity','mental_arithmetic','p3','n170','ssvep','lrp','perception_imagination']
captions=['Dementia','Audiovisual','MMN','Arithmetic','P3','N170','SSVEP','LRP','Perception']
ub='Universal Brain Model'
models=['Chiku-L','Chiku-M','Chiku-TUH M','Distilled t3',*pub['scores'][protocols[0]]]
def show(a):return 'UBM*' if a==ub else a
ids=dict(zip(models[:4],[L+'_r2',M+'_r1',TM+'_r0',t3+'_r0']))
cats=pub['categories']
raw={};norm={}
def overall(p,m,omit=(),by_category=True):
    ts=[t for t in nt if t not in omit]
    if by_category:
        return mean(mean(norm[p,m,t]for t in ts if cats[t]==k)for k in sorted({cats[t]for t in ts}))
    return mean(norm[p,m,t] for t in ts)
for p in protocols:
    for m in models:
        for t in nt:
            if m in ids:
                pick=[r for r in nb if (r['task'],r['run'],r['protocol'])==(t,ids[m],p)]
                assert sorted(int(r['seed'])for r in pick)==[33,34,35]
                raw[p,m,t]=a=100*mean(float(r['balanced_accuracy'])for r in pick)
                d=pub['dummy'][t]
                norm[p,m,t]=(a-d)*100/(100-d)
            else:
                z,raw[p,m,t]=pub['scores'][p][m][t]
                norm[p,m,t]=100*z
        print(p,m,fmt(overall(p,m)),fmt(overall(p,m,by_category=False)))
    assert pub['UBM_full'][p]['n_tasks']==35
    rows=[]
    for m in models:
        if m==ub:rows.append([])
        rows.append([show(m),*[f'{raw[p,m,t]:.1f}'for t in nt],fmt(overall(p,m))])
    export('neuralbench' if p==protocols[0]else 'neuralbench_frozen',
           ['Model','Dem.',r'AV$^\ddagger$','MMN','Arith.','P3','N170','SSVEP','LRP','Perc.','Score'],mark(rows))
p=protocols[0]
erp=['p3','lrp','n170','mismatch_negativity']
lines=[]
for m in models:
    if m==ub:lines.append([])
    lines.append([show(m),fmt(overall(p,m)),fmt(overall(p,m,by_category=False)),fmt(overall(p,m,erp)),fmt(overall(p,m,erp+['audiovisual_stimulus'])),fmt(overall(p,m,pub['UBM_flags']))])
export('neuralbench_sens',['Model','Category weights','Task weights','No ERP CORE','No ERP CORE or AV','No flagged tasks'],lines)

# Exploratory comparisons of pretraining pools. Use both sizes over the full
# crossed dual-NLL/Muon grid, matching exposure and seed within each size.
from design import runs, enc
from matplotlib.patches import Rectangle
def fmt_delta(z):
    return f'{z:+.2f}'
def source_pair(size):
    left='v2_tuh_dual_'+size+'_muon_w800k'
    right=group(size,'muon',800)
    for a,b in zip(seeds(left),seeds(right)):
        x,y=runs[a],runs[b]
        for col in ('seed','size','batch','steps','loss','optimizer','flops','parameters','mask','backbone','scope'):
            assert x[col]==y[col],(a,b,col)
        assert (x['corpus'],y['corpus'])==('TUH','Multi')
        assert x['loss']=='dual_nll' and int(x['steps'])*int(x['batch'])==800000
    return left,right
pools={};lines=[]
for size in 'sm':
    names_pair=source_pair(size)
    for mode in (PA,LP):
        for k in names_pair:
            task_scores=np.asarray([scores(k,[t],mode) for t in tasks])
            pools[size,mode,k]=np.vstack((task_scores,task_scores.mean(axis=0)))
def pairdata(c,mode):
    a,b=source_pair(c)
    left,right=pools[c,mode,a],pools[c,mode,b]
    return left,right,right-left
for i,task in enumerate(cols+['Overall']):
    row=[task]
    for size in 'sm':
        a,b,d=pairdata(size,PA)
        row+=[fmt(a[i].mean()),fmt(b[i].mean()),fmt_delta(d[i].mean()),
              str((d[i]>0).sum())+'/3',fmt_delta(pairdata(size,LP)[2][i].mean())]
    if i==len(cols): lines.append([])
    lines.append(row)
export('pool_pairs',['Task']+([r'S TUH',r'S multi',r'$\Delta$','Gains',r'$\Delta$ LP']+
        [r'M TUH',r'M multi',r'$\Delta$','Gains',r'$\Delta$ LP']),lines)
a,b,d=pairdata('m',PA)
assert (d[2]>0).all() and (d[3]<0).all()
assert fmt_delta(d[2].mean())=='+3.08' and fmt_delta(d[3].mean())=='-1.41'
assert fmt_delta(d[-1].mean())=='-0.17'
# The smaller, hour-matched experiment used separate single-target objectives.
lines=[]
for obj,name in [('state','Spectral'),('rawsec','Waveform')]:
    if lines:lines.append([])
    for sel,site in [('tuh','TUH'),('clin','India'),('multi','Multi')]:
        k='v2_mss_'+obj+'_s_'+sel+'500_r0'
        assert int(runs[k]['ids'])==2000 and float(runs[k]['hours'])==500
        assert int(runs[k]['steps'])*int(runs[k]['batch'])==400000
        x=[T[k,LP,t] for t in tasks]
        lines.append([name+' '+site]+[fmt(v) for v in x+[mean(x)]])
export('source_500',['Target and pool',*cols,'Overall'],lines)
fig,axs=plt.subplots(1,2,figsize=(7.05,2.92))
fig.subplots_adjust(left=.105,right=.987,bottom=.20,top=.805,wspace=.31)
for ax,sz,color,tag in zip(axs,'sm',[blue,teal],['A    Chiku-S     2.51M','B    Chiku-M     8.48M']):
    ax.set_title(tag,loc='left',fontsize=9,fontweight='bold',pad=7)
    a,b,d=pairdata(sz,PA)
    ax.set_ylim(10.65,-.62)
    ax.set_xlim(-5.4,8.46)
    ax.set_yticks(range(11),cols+['Overall'],fontsize=7.15)
    ax.set_xticks([-4,-2,0,2,4,6],['−4','−2','0','+2','+4','+6'])
    ax.grid(axis='y',color=rule,linewidth=.39)
    ax.tick_params(axis='x',labelsize=7.2)
    ax.axvline(0,color=ink,lw=.7)
    ax.axhline(9.5,color=ink,lw=.42)
    ax.set_xlabel('Multi-site minus TUH (points)',fontsize=7.7,labelpad=3)
    for i,v in enumerate(d):
        ax.plot([v.min(),v.max()],[i,i],lw=.95,c=color,alpha=.75)
        ax.scatter(v,[i]*3,s=13,color=color,alpha=.55,linewidth=0,zorder=3)
        ax.scatter(v.mean(),i,s=23,marker='D',edgecolor='white',linewidth=.58,c=color,zorder=4)
        ax.text(8.38,i,fmt_delta(v.mean()).replace('-','−'),color=ink,fontsize=6.85,
                va='center',ha='right',weight='bold' if i==10 else 'normal')
save(fig,'pretraining_pools')
# Compare every dual-target model and student with grouped predictions.
selected=[L,M,S,TM,ds,t3,t2]
assert {k.rsplit('_r',1)[0] for k,t in CV if k.startswith('v2_') and k.rsplit('_r',1)[0]!=flat}==set(selected)
lines=[]
for k in selected+[flat]+ext:
    if k in [flat,ext[0]]:lines.append([])
    if k in ext:
        sz=json.loads((base/'inputs/external_counts.json').read_text())[k]
        modes=['global','peak','peak_analytic']
    else:
        sz=enc[runs[seeds(k)[0]]['size']]['enc_params'] if k!=flat else None
        modes=['global',LP,PA]
    fixed=scores(k,['bcic2a'])
    grouped=scores(k,['bcic2a'],cv=True)
    if k in selected:
        assert fixed.min()>max(val(e,['bcic2a']) for e in ext)
        assert grouped.min()>max(val(e,['bcic2a'],cv=True) for e in ext)
    spread=lambda v: f'{v.min():.2f}--{v.max():.2f}' if len(v)>1 else '---'
    lines.append([names[k],f'{sz:,}' if sz else '---',str(len(fixed)),
                  *[fmt(val(k,['bcic2a'],mode)) for mode in modes],spread(fixed),fmt(grouped.mean()),spread(grouped)])
export('bci_detail',['Encoder','Parameters','Runs','Global','Learned','Fixed','Range','Grouped','Range'],lines)
assert sum(len(seeds(k))for k in selected)==27
all_external={k:max(val(k,['bcic2a'],mode) for mode in ['global','global_analytic','peak','peak_analytic'])for k in ext}
assert fmt(max(all_external.values()))=='46.53'
print('Best observed fixed BCI readout per external encoder',all_external)

# Raw balanced accuracy differences in percentage points for each checkpoint.
delta=np.array([[raw[protocols[0],m,t]-raw[protocols[0],ub,t]for m in models[:4]] for t in nt])
assert [int(z)for z in (delta>0).sum(axis=0)]==[2,2,2,2]
assert all(raw[protocols[1],ub,t]>raw[protocols[1],'Chiku-L',t]for t in nt)
print('Chiku minus UBM, fine-tuned',delta)
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,3.08),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.127,right=.987,wspace=.505,top=.776,bottom=.198)
mods=['NeuroRVQ',ub,'REVE','Chiku-M','Chiku-L','Chiku-TUH M','LaBraM','LUNA','CBraMod','Distilled t3']
ax.set_yticks(range(len(mods)),list(map(show,mods)),fontsize=7.08)
ax.set_ylim(len(mods)-.5,-.5)
for i,m in enumerate(mods):
    x=[overall(p,m)for p in protocols]
    ax.plot(x,[i]*2,color='#A4B7C5',lw=1.1)
    for j,c in enumerate([blue,ochre]):
        ax.scatter(x[j],i,c=c,s=21,zorder=3,marker=['o','s'][j],label=['Fine-tuned','Frozen'][j] if not i else None,edgecolor='white',linewidth=.4)
ax.set_xlim(-1,47)
ax.set_xlabel('Category-weighted score',fontsize=7.6,labelpad=3)
ax.tick_params(axis='x',labelsize=7.3)
ax.grid(axis='x',lw=.55,color=rule)
ax.legend(frameon=False,ncol=2,fontsize=7.45,loc='lower left',bbox_to_anchor=(-.05,1.002),handletextpad=.2,columnspacing=1)
fig.text(.068,.925,'A   Shared NeuralBench tasks',fontsize=8.9,weight='bold')
fig.text(.543,.925,'B   Chiku minus UBM after fine-tuning',fontsize=8.9,weight='bold')
bx.set_xlim(-.5,3.5);bx.set_ylim(8.5,-.5)
bx.set_yticks(range(9),['Dementia','Audiovisual','MMN','Arithmetic','P3','N170','SSVEP','LRP','Perception'],fontsize=7.15)
bx.xaxis.tick_top()
bx.set_xticks(range(4),['L','M','TUH M','t3'],fontsize=7.3)
for side in bx.spines.values():side.set_visible(False)
for i in range(len(nt)):
    for h,x in enumerate(delta[i]):
        c=teal if x>0 else '#9F4A24'
        bx.add_patch(Rectangle((h-.488,i-.48),.976,.96,facecolor=c,alpha=.10+.85*min(1,abs(x)/22),edgecolor='none'))
        bx.text(h,i,(f'{x:+.2f}' if abs(x)<.1 else f'{x:+.1f}').replace('-','−'),ha='center',va='center',color='white' if abs(x)>13 else ink,fontsize=7.42)
bx.set_xlabel('Balanced accuracy difference (points)',fontsize=7.6,labelpad=12)
save(fig,'neuralbench_v2')
# Assertions for the headline results, using unrounded source values.
assert round(val(L),2)==68.79 and round(val(ds),2)==68.75
assert round(val(L,['bcic2a'])-max(val(k,['bcic2a'])for k in ext),2)==8.54
assert round(val(L,['bcic2a'],cv=True)-max(val(k,['bcic2a'],cv=True)for k in ext),2)==4.16
assert fmt(overall(protocols[0],ub))=='40.24' and fmt(overall(protocols[0],'Chiku-M'))=='35.09'
assert fmt(overall(protocols[0],'Chiku-L'))=='34.19'
prior=json.loads((base/'inputs/neuralbench_external.json').read_text())
for p,tag in zip(protocols,['apft','frozen']):
    for m,expected in prior[tag].items():
        assert np.isclose(overall(p,m,by_category=False),expected)
