"""Rebuild the transfer tables from unrounded task scores."""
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
refs=['PRATIBHA-2','AXON','UBM base','REVE','CBraMod','LUNA']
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
    if k in ext[:3]:lines.append(row(k,'global'))
lines+= [[],*[row(k)for k in ['analytic','riemann','eegnet']]]
# Keep the model label together in the manuscript table.
for entry in lines:
    if entry and entry[0] == 'Flat-Wave M':
        entry[0] = r'\mbox{Flat-Wave M}'
export('bench_main',['Model',*cols,'Overall'],mark(lines))
def validation(k):
    return [names[k]]+[fmt(val(k,[t],cv=True))for t in ['siena','bcic2a','tusl']]+[fmt(val(k)),fmt(val(k,cv=True))]
for tag,ks in [('cv_smalln',[L,M,S,TM,flat,t3,ds,t2,*ext,'analytic','riemann'])]:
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
# NeuralBench. Retain the published normalized scores to avoid reversing rounding.
from design import records
pub=json.loads((base/'inputs/neuralbench_meta.json').read_text())
nb=[r for r in records('neuralbench')if r['axis']=='fixed']
protocols=['lpft_no-agg_attentive','frozen_no-agg_attentive']
nt=['dementia_diagnosis','audiovisual_stimulus','mismatch_negativity','mental_arithmetic','p3','n170','ssvep','lrp','perception_imagination']
captions=['Dementia','Audiovisual','MMN','Arithmetic','P3','N170','SSVEP','LRP','Perception']
ub='Universal Brain Model'
local=list(records('local_comparators'))        # our own runs of two published encoders
models=['Chiku-L','Chiku-M','Chiku-TUH M','Distilled t3','AXON','PRATIBHA-2',*pub['scores'][protocols[0]]]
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
            if m in ids or m in ('AXON','PRATIBHA-2'):
                pick=[r for r in nb if (r['task'],r['run'],r['protocol'])==(t,ids[m],p)] if m in ids else [
                    dict(r,balanced_accuracy=r['score']) for r in local if (r['task'],r['model'],r['protocol'])==(t,m,p)]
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
export('neuralbench_omit',['Model','Frozen','Frozen without ds004306','AP-FT','AP-FT without ds004306'],
       [[m if m!=ub else 'UBM']+[fmt(overall(p,m,o)) for p in protocols[::-1] for o in ((),('perception_imagination',))] for m in models[:models.index(ub)+1]])
rows=[]
for tag,q in (('frozen',protocols[1]),('tuned',protocols[0])):
    if rows:rows.append([])
    rows+=mark([[('UBM$^*$' if m==ub else m)+', '+tag,*[f'{raw[q,m,t]:.1f}'for t in nt],fmt(overall(q,m))] for m in (ub,'NeuroRVQ','AXON','PRATIBHA-2','Chiku-L','Chiku-M')])
export('ubm_main',['Model','Dem.',r'AV$^\ddagger$','MMN','Arith.','P3','N170','SSVEP','LRP','Perc.','Score'],rows)
part=100*(norm[protocols[0],ub,'ssvep']-norm[protocols[0],'Chiku-M','ssvep'])/100/2/6
print('UBM minus Chiku-M',overall(protocols[0],ub)-overall(protocols[0],'Chiku-M'),'of which SSVEP',part)
print('gains',{m:overall(protocols[0],m)-overall(protocols[1],m) for m in (ub,'Chiku-L','Chiku-M','NeuroRVQ')})
print('Chiku-L minus UBM',{t:round(raw[protocols[0],'Chiku-L',t]-raw[protocols[0],ub,t],2) for t in nt},'Chiku-M',{t:round(raw[protocols[0],'Chiku-M',t]-raw[protocols[0],ub,t],2) for t in nt})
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
# Compare every dual-target model and student with grouped predictions.
selected=[L,M,S,TM,ds,t3,t2]
assert {k.rsplit('_r',1)[0] for k,t in CV if k.startswith('v2_') and k.rsplit('_r',1)[0]!=flat}==set(selected)
lines=[]; margins=[]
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
        margins.append((k,fixed.min()-max(val(e,['bcic2a']) for e in ext),grouped.min()-max(val(e,['bcic2a'],cv=True) for e in ext),grouped.min()-max(val(e,['bcic2a'],cv=True) for e in ext if e!='ext_ubm'),grouped.mean()-val('ext_ubm',['bcic2a'],cv=True)))
        assert fixed.min()>max(val(e,['bcic2a']) for e in ext if e!='ext_ubm') and margins[-1][3]>0 and margins[-1][4]>0 and fixed.mean()>val('ext_ubm',['bcic2a'])
    spread=lambda v: f'{v.min():.2f}--{v.max():.2f}' if len(v)>1 else '--'
    lines.append([names[k],f'{sz:,}' if sz else '--',str(len(fixed)),
                  *[fmt(val(k,['bcic2a'],mode)) for mode in modes],spread(fixed),fmt(grouped.mean()),spread(grouped)])
export('bci_detail',['Encoder','Parameters','Runs','Global','Learned','Fixed','Range','Grouped','Range'],lines)
assert sum(len(seeds(k))for k in selected)==27
print('Selected encoders, BCI margins: lowest run fixed, lowest run grouped, the same without UBM base, mean grouped over UBM base');[print('  ',m[0],*[round(x,2)for x in m[1:]])for m in margins]
all_external={k:max(val(k,['bcic2a'],mode) for mode in ['global','global_analytic','peak','peak_analytic'])for k in ext}
assert fmt(max(all_external.values()))=='48.78'
print('Best observed fixed BCI readout per external encoder',all_external)

# Raw balanced accuracy differences in percentage points for each checkpoint.
delta=np.array([[raw[protocols[0],m,t]-raw[protocols[0],ub,t]for m in models[:4]] for t in nt])
assert [int(z)for z in (delta>0).sum(axis=0)]==[2,2,2,2]
assert all(raw[protocols[1],ub,t]>raw[protocols[1],'Chiku-L',t]for t in nt)
print('Chiku minus UBM, fine-tuned',delta)
# Assertions for the headline results, using unrounded source values.
assert round(val(L),2)==68.79 and round(val(ds),2)==68.75
assert round(val(L,['bcic2a'])-max(val(k,['bcic2a'])for k in ext),2)==4.89
assert round(val(L,['bcic2a'],cv=True)-max(val(k,['bcic2a'],cv=True)for k in ext),2)==1.67
assert fmt(overall(protocols[0],ub))=='40.24' and fmt(overall(protocols[0],'Chiku-M'))=='35.09'
assert fmt(overall(protocols[0],'Chiku-L'))=='34.19'
prior=json.loads((base/'inputs/neuralbench_external.json').read_text())
for p,tag in zip(protocols,['apft','frozen']):
    for m,expected in prior[tag].items():
        assert np.isclose(overall(p,m,by_category=False),expected)
