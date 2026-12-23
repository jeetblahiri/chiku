"""Compare frozen encoder readouts using identical train-fold PCA and classifiers."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from eval_benchmarks import load_model, load_task

RANKS = (64, 128)
CS = (.001, .01, .1, 1.)


@torch.no_grad()
def features(run, td, args):
    dev = args.device
    if run in ("cbramod","pratibha2","axon"):
        from eval_external_fms import _build_fm_for_task
        from eegness.encoders.fm import apply_scale
        model, spec, duration, _ = _build_fm_for_task(
            run, td["channels"], td["X"].shape[-1] / 200, dev)
        assert spec.fs == 200 and duration * 200 == td["X"].shape[-1]
    else:
        model, _ = load_model(args.runs / run / "embed.pt", torch.device("cpu"))
        net = (model.teacher if model.teacher is not None else model.enc).to(dev).eval()
    blocks = {}
    for i in range(0, len(td["y"]), args.batch):
        sl = slice(i, i + args.batch)
        x = np.array(td["X"][sl], dtype=np.float32)
        if run in ("cbramod","pratibha2","axon"):
            x = apply_scale(x, spec.scale, None, fs=200.)
            h = model(torch.tensor(x, device=dev, dtype=torch.float32), return_features=True)["tokens"]
            assert h.ndim == 4 and 1 < h.shape[1] <= len(td["channels"])
        else:
            m = td["mask"]
            mask = None if m is None or td["op"] is not None else torch.as_tensor(m[sl])
            inp, _, wc = model._prep(torch.from_numpy(x), mask, td["op"])
            h = net(inp.to(dev), None, wc.to(dev) if wc is not None else None)
        assert h.ndim == 4
        for k, v in dict(g=h.mean((1,2)), x=h.amax((1,2)), s=h.mean(2), m=h.amax(2),
                         time=torch.stack([a.mean((1,2)) for a in h.chunk(4,2)],1)).items():
            blocks.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in blocks.items()}


def variants(z):
    g, x, s, m, t = [z[k] for k in ("g","x","s","m","time")]
    n = len(g)
    def cat(*blocks):
        return np.column_stack([a.reshape(n,-1) for a in blocks])
    yield "global_peak", cat(g,x)
    yield "full", cat(g,x,s,m)
    yield "mean_only", cat(g,s)
    yield "max_only", cat(x,m)
    yield "local_only", cat(s,m)
    yield "plus_time", cat(g,x,s,m,t)
    for seed in (1101,1102,1103):
        ix = np.random.default_rng(seed).random(s.shape[:2]).argsort(1)
        idx = np.arange(n)[:,None], ix
        yield f"shuffle{seed}", cat(g,x,s[idx],m[idx])


def score(x, td, rank):
    y, groups = td["y"], td["pid"]
    tr, va, te = [np.flatnonzero(td["split"] == k) for k in ("train","val","test")]
    folds = [(tr,va)] if len(va) else [(tr[i],tr[j]) for i,j in
        GroupKFold(3).split(tr,y[tr],groups[tr])]
    def fit(a,b,cs):
        assert set(groups[a]).isdisjoint(groups[b])
        scale = StandardScaler().fit(x[a])
        pca = PCA(n_components=rank, whiten=True, svd_solver="randomized",
                  iterated_power=3, random_state=0).fit(scale.transform(x[a]))
        A, B = [pca.transform(scale.transform(x[v])).astype(float) for v in (a,b)]
        out = []
        for c in cs:
            lr = LogisticRegression(C=c, class_weight="balanced", max_iter=1500).fit(A,y[a])
            assert max(lr.n_iter_) < 1500
            out.append(100*(roc_auc_score(y[b],lr.predict_proba(B)[:,1]) if td["binary"]
                            else balanced_accuracy_score(y[b],lr.predict(B))))
        return out
    val = np.mean([fit(a,b,CS) for a,b in folds],0)
    c = CS[np.argmax(val)]
    return dict(C=c, validation=max(val), test=fit(np.r_[tr,va],te,[c])[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--task", default="bcic2a", choices=["bcic2a","erpcore_p3","tusl","sleepedf"])
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    td = load_task(args.task, args.cache, args.cache)
    torch.set_num_threads(3)
    print(args.task,td["X"].shape,flush=True)
    for run in args.models:
        path = args.out / f"{run}__{args.task}.json"
        if path.exists():
            continue
        start = time.time()
        z = features(run,td,args)
        print(run, z["s"].shape, z["time"].shape, round(time.time()-start,1),flush=True)
        with threadpool_limits(2):
            result = {rank:{k:score(x,td,rank) for k,x in variants(z)} for rank in RANKS}
        record = dict(run=run,task=args.task,ranks=RANKS,sites=z["s"].shape[1],
                      bins=z["time"].shape[1],scores=result)
        path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        print(run,round(time.time()-start,1),{k:round(v["test"],2) for k,v in result[128].items()},flush=True)


if __name__ == "__main__":
    main()
