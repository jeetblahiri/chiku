"""Launch one named study row from the repository root. No shell expansion."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import csv

ROOT=Path(__file__).resolve().parents[1]

def load():
    jobs={}
    for path in sorted((ROOT/"study").glob("jobs_v2_*.txt")):
        for line in path.read_text().splitlines():
            name,args=line.split("|",1)
            if name in jobs: raise ValueError(f"Duplicate {name}")
            # The original manifests use space-free JSON, not shell-quoted JSON.
            fields=args.split()
            for flag in ("--model_kw","--select"):
                if flag in fields: json.loads(fields[fields.index(flag)+1])
            jobs[name]=fields
    with (ROOT/"analysis/inputs/runs.csv").open() as f:
        meta={r["run"]:r for r in csv.DictReader(f)}
    if jobs.keys()!=meta.keys(): raise ValueError("Manifest IDs differ from run IDs")
    return jobs,meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",nargs="?")
    p.add_argument("--cache",default="work/cache_clean",help="public filtered TUH directory")
    p.add_argument("--index",default="work/multisite/index_private.json",help="authorized multi-site index")
    p.add_argument("--output",default="results/runs_v2")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    jobs,meta=load()
    if a.run is None:
        print("\n".join(jobs))
        return
    if a.run not in jobs: p.error("Unknown job. Omit the run name to list jobs.")
    args=jobs[a.run]
    out=Path(a.output).resolve()/a.run
    multi=meta[a.run]["corpus"]=="Multi"
    path=Path(a.index if multi else a.cache).resolve()
    cache=("multisite:" if multi else "")+str(path)
    if "--teacher" in args:
        i=args.index("--teacher")+1
        teacher=out.parent/"v2_ms_chiku_l_adamw_w1600k_r0"/"embed.pt"
        args[i]=str(teacher)
        if not a.dry_run and not teacher.exists(): p.error(f"Teacher required at {teacher}")
    cmd=[sys.executable,"-m","chiku.train",*args,"--cache",cache,"--out",str(out)]
    if a.dry_run:
        print(json.dumps(cmd,indent=2))
        return
    if out.exists(): p.error("Use a fresh output directory to protect previous runs.")
    if multi and not path.is_file(): p.error("Multi-site runs require the restricted index.")
    if not multi and not all((path/n).is_file() for n in ("pre_index.json","pre.f16","curate.npz","patient_manifest.json")):
        p.error("Prepare and filter the public TUH cache first.")
    if not multi:
        m=json.loads((path/"patient_manifest.json").read_text())
        if any(m.get(k)!=0 for k in ("overlap_tuab_eval","overlap_tusz_deveval","overlap_tusl_all")):
            p.error("Check public exclusion manifest.")
    subprocess.run(cmd,cwd=ROOT,check=True)
if __name__=="__main__":
    main()
