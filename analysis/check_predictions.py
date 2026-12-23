"""Optional check of restricted prediction files against aggregate fixed-split scores."""
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from reproduce import T

def verify(folder):
    refs={}
    errors=[]
    totals={}
    for fp in sorted(folder.glob("*.npz")):
        run,task=fp.stem.split("__")
        with np.load(fp,allow_pickle=False) as z:
            for key in z.files:
                if not key.endswith("__probs"): continue
                ro=key.split("__")[0]
                y,pid,pr=(z[ro+"__"+x] for x in ("y","pid","probs"))
                rec=z[ro+"__rec"] if task=="tuab" else np.zeros(len(y))
                data=(y,pid.astype(str),rec.astype(str))
                if task not in refs: refs[task]=data
                for x,t in zip(data,refs[task]):
                    if not np.array_equal(x,t): raise ValueError((fp.name,"row mismatch"))
                if task=="tuab":
                    _,ix=np.unique(rec,return_inverse=True)
                    cnt=np.bincount(ix)
                    s=roc_auc_score(np.bincount(ix,weights=y)/cnt,np.bincount(ix,weights=pr[:,1])/cnt)
                elif task in ("siena","tusz") or task.startswith("erpcore"):
                    s=roc_auc_score(y,pr[:,1])
                else:
                    s=balanced_accuracy_score(y,pr.argmax(1))
                # The EEGNet aggregate is a mean of seed scores but its file holds a probability ensemble.
                if run=="eegnet": continue
                errors.append(abs(100*s-T[run,ro,task]))
                if errors[-1]>.01: print(run[-2:],task,ro,round(100*s,3),round(T[run,ro,task],3))
                totals[task]=len(np.unique(pid))
    if not errors or max(errors)>.01: raise ValueError((len(errors),max(errors,default=None)))
    print(folder.name,len(errors),"scores, maximum absolute error in points",max(errors),totals)

if __name__=="__main__":
    for folder in sys.argv[1:]: verify(Path(folder))
