"""Reconstruct the paired comparisons from seed-level summaries. Standard library only."""
import csv
import re
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev
from itertools import product

DATA=Path(__file__).resolve().parent/"inputs"
def read(name):
    with (DATA/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))

RUNS={x["run"]:x for x in read("runs")}
T={(x["run"],x["readout"],x["task"]):float(x["score"]) for x in read("transfer")}
E={(x["run"],x["readout"],x["split"]):x for x in read("eta")}
SIX=("tuab","tusz","siena","sleepedf","bcic2a","physiomi")
ERP=("erpcore_p3","erpcore_lrp","erpcore_n2pc")
TEN=SIX+("tusl",)+ERP
LP="learned_peak"
PLUS="chiku_peak"
def score(run,ro=PLUS,tasks=TEN):
    return mean(T[run,ro,t] for t in tasks)
def eta(run,ro=LP,split="test",key="eta"):
    return float(E[run,ro,split][key])
def group(prefix,fn=score,n=3):
    return [fn(prefix+"_r"+str(i)) for i in range(n)]
def diff(a,b,fn):
    return [x-y for x,y in zip(group(a,fn),group(b,fn))]
def contrasts():
    # Enumerate every available contrast of these two types in the two large transfer series.
    by={(r["corpus"],r["size"],r["loss"],r["optimizer"],int(r["steps"])*128):k[:-3]
        for k,r in RUNS.items() if k.startswith(("v2_ms_","v2_tuh_")) and k.endswith("_r0")}
    for typ in ("Target","Update"):
        for c,s,opt,n in product(["Multi","TUH"],["s","m","l","t3"],["muon","adamw"],[800000,1600000]):
            if typ=="Update" and (opt!="muon" or c!="Multi"): continue
            key=(c,s,"dual_nll",opt,n)
            base=(c,s,"state",opt,n) if typ=="Target" else (c,s,"dual_nll","adamw",n)
            if key not in by or base not in by: continue
            a,b=by[key],by[base]
            label=f"{typ} {c} {s.upper()} {opt} {n//1000}k"
            for i in range(3):
                for field in ("hours","ids","steps","seed","backbone","batch","mask"):
                    assert RUNS[a+f"_r{i}"][field]==RUNS[b+f"_r{i}"][field],(label,field)
            yield label,a,b

def vectors(a,b,ro):
    return [diff(a,b,fn) for fn in (lambda k:eta(k,ro),lambda k:score(k,ro),
        lambda k:score(k,ro,tuple(t for t in TEN if t!="bcic2a")),
        lambda k:score(k,ro,ERP))]
def ranking(tasks):
    """Average trials of a configuration, keeping its readout and data pool fixed."""
    values=defaultdict(list)
    for run,ro,t in T:
        if t!=tasks[0] or not all((run,ro,u) in T for u in tasks):
            continue
        key=re.sub(r"_r[0-9]+$", "", run) if run in RUNS else run
        values[key,ro].append(score(run,ro,tasks))
    return sorted(((mean(v),key,ro,len(v)) for (key,ro),v in values.items()),reverse=True)

def check():
    assert len(RUNS)==427 and sum(int(r["steps"])>0 for r in RUNS.values())==409
    jobs=(DATA/"job_names.txt").read_text().splitlines()
    assert len(jobs)==len(set(jobs)) and set(jobs)==set(RUNS)
    assert sum(r["backbone"]=="cc" and int(r["steps"])>0 for r in RUNS.values())==391
    assert {k for k,ro,s in E if ro==LP and s=="dev"}==set(RUNS)
    assert sum(ro==LP and s=="test" for k,ro,s in E)==164
    for r in E.values():
        assert abs(float(r["eta"])-mean(float(r[f]) for f in ("state","event","location")))<1e-6
    iso=[int(r["flops"])/float(r["target"]) for r in RUNS.values() if float(r["target"])>0 and int(r["cap"])==0]
    assert len(iso)==100 and min(iso)>.977
    print("427 jobs, 409 trained. Fixed budgets:",len(iso),"range",round(min(iso),4),round(max(iso),4))
    def diagnostic(k): return eta(k,LP,"dev")
    for prefix in ("c0.25","c1","c4","c16"):
        keys=sorted(k[:-3] for k in RUNS if k.startswith("v2_msf_state_") and k.endswith("_"+prefix+"_r0"))
        n=2 if prefix=="c16" else 3
        loss={k:mean(group(k,lambda name:float(RUNS[name]["validation"]),n)) for k in keys}
        sens={k:mean(group(k,diagnostic,n)) for k in keys}
        winner=lambda key:key.split("_")[3]
        print(prefix,"minimum loss",winner(min(loss,key=loss.get)),round(min(loss.values()),4),
              "maximum sensitivity",winner(max(sens,key=sens.get)),round(max(sens.values()),4))
    for s in ("t3","s","m","l","xl","xxl"):
        stem="v2_msd_state_m_full" if s=="m" else f"v2_msu_state_{s}_w400k"
        print("3125 steps",s,round(mean(group(stem,diagnostic,2 if s=="xxl" else 3)),4))
    for hours in ("h10","h30","h100","h300","h1000","h3000","full"):
        print("pool",hours,round(mean(group("v2_msd_state_m_"+hours,diagnostic)),4))
    for count in [100,300,1000,3000]:
        print("25h IDs",count,round(mean(diagnostic(f"v2_msp_state_m_h25_p{count}_sub{i}") for i in range(3)),4))
    for target in ("raw","state"):
        a,b=[f"v2_p1_{target}_{loss}_sec_s_w400k" for loss in ("nll","mse")]
        for fam in ("eta","event","location"):
            d=diff(a,b,lambda k:eta(k,LP,"dev",fam))
            h=4.302653*stdev(d)/3**0.5
            print(target,fam,round(mean(d),4),[round(mean(d)+sign*h,4) for sign in (-1,1)],"positive",sum(x>0 for x in d))
    pairs=list(contrasts())
    assert len(pairs)==13
    for ro in (LP,PLUS,"global","global_peak","global_peak_analytic"):
        print(ro,"  eta     Overall  w/o BCI    ERP   seed signs (eta<0, mean>0, both)")
        allv=[vectors(a,b,ro) for name,a,b in pairs]
        signs=(sum(mean(v[1])>0 for v in allv),sum(mean(v[0])<0 for v in allv),
               sum(mean(v[1])>0 and mean(v[0])<0 for v in allv))
        seeds=(sum(t>0 for v in allv for t in v[1]),sum(t<0 for v in allv for t in v[0]),
               sum(t>0 and d<0 for v in allv for d,t in zip(v[0],v[1])))
        print("Higher transfer, lower diagnostic, both:",signs,seeds)
        if ro==LP: assert signs==(13,10,10)
        for name,a,b in pairs:
            vals=vectors(a,b,ro)
            print(f"{name:30}",*(f"{mean(d):+.4f}" for d in vals),
                  sum(x<0 for x in vals[0]),sum(x>0 for x in vals[1]),
                  sum(x<0 and y>0 for x,y in zip(*vals[:2])))
    main="v2_ms_chiku_l_muon_w1600k"
    ref="ext_pratibha2"
    ranked=ranking(TEN)
    assert ranked[0][1]=="ext_axon" and round(ranked[0][0],2)==69.70
    internal=[row for row in ranked if row[2]==PLUS]
    assert len(internal)==87 and internal[0][1]==main and round(internal[0][0],2)==68.79
    print("All tasks, external and in-house",ranked[0],internal[0])
    for s in ("t1","t2","t3","xs","s"):
        print(s,*[round(mean(group(f"v2_msd4_{kind}_{s}_w400k",score,5)),3) for kind in ("direct","distill")])
    m=json.loads((DATA/"v3_mechanisms.json").read_text())
    for arm,d in m["phase_sensitivity"]["arms"].items():
        print(arm,"orig, phase, shift",*[round(mean(r["p3_auc_"+t] for r in d["seeds"]),3) for t in ("orig","phase","shift")])
    for arm,d in m["gradient_dissection"]["arms"].items():
        print(arm,"seizure, high amplitude",*[round(mean(r[t]["g_enc"]/r["clean_bg"]["g_enc"] for r in d["seeds"]),3) for t in ("seizure","high_amp")])
    bs=json.loads((DATA/"bootstrap_stats_v3.json").read_text())
    assert bs["n_boot"]==10000 and sum(map(len,bs["comparisons"].values()))==65
    assert all(x["ci95"][0]<0<x["ci95"][1] for x in bs["comparisons"]["chiku_ms_l_vs_pratibha2_peakA"].values())
    nb=read("neuralbench")
    assert len(nb)==396 and sum(x["axis"]=="fixed" for x in nb)==216
    for key in sorted({(r["run"],r["protocol"]) for r in nb}):
        rows=[r for r in nb if (r["run"],r["protocol"])==key and r["axis"]=="fixed"]
        scores=[]
        categories=defaultdict(list)
        assignments=json.loads((DATA/"neuralbench_meta.json").read_text())["categories"]
        for task in sorted({r["task"] for r in rows}):
            chance={"dementia_diagnosis":.3333,"ssvep":1/40,"audiovisual_stimulus":1/4}.get(task,.5)
            val=mean(float(r["balanced_accuracy"]) for r in rows if r["task"]==task)
            scores.append((val-chance)/(1-chance))
            categories[assignments[task]].append(scores[-1])
        print(*key,len(rows),"category weighted", round(100*mean(mean(v)for v in categories.values()),3), "task weighted",round(100*mean(scores),3))
if __name__=="__main__":
    check()
