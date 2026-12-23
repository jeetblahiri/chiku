"""Frozen-embedding probes on held-out patients.

  tuab   normal vs abnormal. Probe fitted on TUAB-train windows, tested on TUAB-eval patients (never seen in
         pretraining). Window AUROC and recording AUROC (mean probability over 6 windows).
  tusz   ictal vs background windows. Probe fitted on TUSZ-train, tested on TUSZ dev + eval patients
         (never seen in pretraining).

Every readout gets the same probe: standardise, PCA to 256 dimensions when wider than 384 (fitted on the
training windows), logistic regression with C chosen by 3-fold patient-grouped CV on the training patients.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .embed import compose, raw_blocks
from .physics import Background

READOUTS = ("analytic", "global", "learned", "learned_peak", "chiku")


@torch.no_grad()
def embed_array(model, stats, X, M, device, batch=256):
    bg = Background().to(device)
    outs: dict = {}
    for i in range(0, len(X), batch):
        x = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device)
        m = torch.from_numpy(np.asarray(M[i:i + batch])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            c = compose(raw_blocks(model, x, m, bg), stats)
        for k, v in c.items():
            outs.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def probe(Ftr, ytr, gtr, Fte, Cs=(1e-3, 1e-2, 1e-1, 1.0)):
    sc = StandardScaler().fit(Ftr)
    A, B = sc.transform(Ftr), sc.transform(Fte)
    if A.shape[1] > 384:
        p = PCA(min(256, A.shape[0] - 1), random_state=0).fit(A)
        A, B = p.transform(A), p.transform(B)
    best, bestC = -1, Cs[0]
    for C in Cs:
        s = []
        for tr, va in GroupKFold(3).split(A, ytr, gtr):
            lr = LogisticRegression(C=C, max_iter=2000).fit(A[tr], ytr[tr])
            s.append(roc_auc_score(ytr[va], lr.predict_proba(A[va])[:, 1]))
        if np.mean(s) > best:
            best, bestC = np.mean(s), C
    lr = LogisticRegression(C=bestC, max_iter=2000).fit(A, ytr)
    return lr.predict_proba(B)[:, 1], bestC


def few_label(F, y, pid, tr, te, n_pat, draws=5, seed=0):
    """Probe trained on n_pat random training patients (both classes present), tested on all test windows.
    Fixed protocol (no inner CV with so few patients): standardise, PCA to <= 32, logistic C = 0.1."""
    rng = np.random.default_rng(seed)
    pats = np.unique(pid[tr])
    out = []
    for _ in range(draws):
        for _try in range(50):
            sel = rng.choice(pats, size=min(n_pat, len(pats)), replace=False)
            m = tr & np.isin(pid, sel)
            if len(np.unique(y[m])) == 2:
                break
        sc = StandardScaler().fit(F[m])
        A, B = sc.transform(F[m]), sc.transform(F[te])
        k = min(32, A.shape[0] - 1, A.shape[1])
        p = PCA(k, random_state=0).fit(A)
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(p.transform(A), y[m])
        out.append(roc_auc_score(y[te], lr.predict_proba(p.transform(B))[:, 1]))
    return float(np.mean(out)), float(np.std(out))


def run(model, stats, cache, device, tasks=("tuab", "tusz"), readouts=READOUTS, batch=128) -> dict:
    res = {}
    for t in tasks:
        X = np.load(f"{cache}/{t}_X.npy", mmap_mode="r")
        meta = np.load(f"{cache}/{t}_meta.npz")
        y, pid, split, rec, M = meta["label"], meta["pid"], meta["split"], meta["rec"], meta["mask"]
        tr = split == "train"
        te = ~tr
        E = embed_array(model, stats, X, M, device, batch=batch)
        r = {}
        for k in readouts:
            if k not in E:
                continue
            p, C = probe(E[k][tr], y[tr], pid[tr], E[k][te])
            out = {"auroc_window": float(roc_auc_score(y[te], p)), "C": C}
            if t == "tuab":
                rr = rec[te]
                ur = np.unique(rr)
                pr = np.array([p[rr == u].mean() for u in ur])
                yr = np.array([y[te][rr == u][0] for u in ur])
                out["auroc_rec"] = float(roc_auc_score(yr, pr))
                out["bacc_rec"] = float(balanced_accuracy_score(yr, pr > 0.5))
            else:
                out["ap_window"] = float(average_precision_score(y[te], p))
            for n_pat in (16, 64):
                mu, sd = few_label(E[k], y, pid, tr, te, n_pat)
                out[f"auroc_window_{n_pat}pat"], out[f"sd_{n_pat}pat"] = mu, sd
            r[k] = out
        res[t] = r
    return res
