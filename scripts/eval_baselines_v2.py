"""Standard non-FM EEG baselines on the EXACT same 7-benchmark + ERP CORE splits:
  1. Riemannian Tangent-Space Decoder (filter-bank spatial covariance SPD matrices in log-Euclidean
     tangent coordinates + class-balanced logistic regression with inner patient-grouped CV).
  2. Compact Supervised CNN (EEGNet, Lawhern et al. 2018: depthwise-separable temporal + spatial +
     pointwise Conv2D, trained end-to-end across 3 seeds with validation early stopping).

Saves per-window/patient predictions (`.npz`) for exact paired statistical comparison with Chiku and FMs.

Usage:
    python scripts/eval_baselines_v2.py --cache work/cache_clean \
        --bench work/cache_clean/bench --bench_v2 results/bench_cache_v2 \
        --preds_dir results/benchmarks_v2/preds --out results/benchmarks_v2/baselines_v2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from chiku.physics import bandlimit, spd_log  # noqa: E402
from eval_benchmarks import ALL_TASKS, _fit_probe, _score_predictions, load_task  # noqa: E402

RIEM_BANDS = [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0), (0.5, 45.0)]


@torch.no_grad()
def extract_riemann_features(X: np.ndarray, device: torch.device, batch: int = 256) -> np.ndarray:
    """Filter-bank spatial covariance matrices -> log-Euclidean tangent vectors (exact Riemannian baseline)."""
    N, C, T = X.shape
    outs = []
    for i in range(0, N, batch):
        xb = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device)
        feats = []
        for lo, hi in RIEM_BANDS:
            xf = bandlimit(xb, lo=lo, hi=hi, fs=200.0)
            xf = xf - xf.mean(-1, keepdim=True)
            cov = torch.bmm(xf, xf.transpose(1, 2)) / max(1, T - 1)
            # Shrinkage / regularization inside spd_log (eps=1e-2 handles rank-deficient / 64-ch windows cleanly)
            feats.append(spd_log(cov, eps=1e-2))
        outs.append(torch.cat(feats, dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


class EEGNet(nn.Module):
    """Compact EEGNet-8,2 (Lawhern et al., J. Neural Eng. 2018) adapted cleanly for 200 Hz."""

    def __init__(self, n_ch: int, n_times: int, n_classes: int, F1: int = 8, D: int = 2, F2: int = 16,
                 kern: int = 64, drop: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depth = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop)
        self.sep1 = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.sep2 = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(drop)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_ch, n_times)
            feat_dim = self._feats(dummy).shape[1]
        self.head = nn.Linear(feat_dim, n_classes)

    def _feats(self, x):
        x = self.bn1(self.conv1(x))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depth(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep2(self.sep1(x))))))
        return x.flatten(1)

    def forward(self, x):
        return self.head(self._feats(x.unsqueeze(1)))


def train_eegnet_task(td: dict, device: torch.device, seeds=(0, 1, 2), epochs: int = 40, batch: int = 64,
                      lr: float = 2e-3, pred_sink: dict | None = None) -> dict:
    X_raw, y, pid, split = td["X"], td["y"], td["pid"], td["split"]
    # Bandlimit 0.5-45 Hz and per-window/channel standardize cleanly on GPU in chunks
    N, C, T = X_raw.shape
    X_proc = np.empty((N, C, T), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, 256):
            xb = torch.from_numpy(np.asarray(X_raw[i:i + 256], dtype=np.float32)).to(device)
            xb = bandlimit(xb, 0.5, 45.0, 200.0)
            xb = (xb - xb.mean(-1, keepdim=True)) / (xb.std(-1, keepdim=True) + 1e-5)
            X_proc[i:i + 256] = xb.clamp(-15, 15).cpu().numpy()

    tr = np.nonzero(split == "train")[0]
    va = np.nonzero(split == "val")[0]
    te = np.nonzero(split == "test")[0]
    if len(va) == 0:
        pats = np.unique(pid[tr])
        rng = np.random.default_rng(0)
        va_pats = set(rng.choice(pats, size=max(1, int(0.15 * len(pats))), replace=False).tolist())
        is_va = np.array([p in va_pats for p in pid[tr]])
        va, tr = tr[is_va], tr[~is_va]

    counts = np.bincount(y[tr], minlength=td["n_classes"]).astype(np.float32)
    weights = torch.tensor(counts.sum() / (td["n_classes"] * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)

    seed_res = []
    probs_all = []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = EEGNet(C, T, td["n_classes"]).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        steps_ep = max(1, (len(tr) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_ep)
        best_v, best_st = -1.0, None
        rng = np.random.default_rng(sd)

        @torch.no_grad()
        def predict(idxs):
            model.eval()
            ps = []
            for i in range(0, len(idxs), 256):
                xb = torch.from_numpy(X_proc[idxs[i:i + 256]]).to(device)
                ps.append(F.softmax(model(xb), dim=-1).cpu().numpy())
            return np.concatenate(ps, axis=0)

        for _ in range(epochs):
            model.train()
            order = rng.permutation(tr)
            for i in range(0, len(order), batch):
                ii = order[i:i + batch]
                xb = torch.from_numpy(X_proc[ii]).to(device)
                yb = torch.from_numpy(y[ii]).to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, weight=weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            pv = predict(va)
            mv = _score_predictions(y[va], pv, td["binary"])
            sc = mv["auroc"] if td["binary"] else mv["bacc"]
            if sc > best_v:
                best_v = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        pt = predict(te)
        probs_all.append(pt)
        rec_te = td["rec"][te] if td["rec"] is not None else None
        seed_res.append(_score_predictions(y[te], pt, td["binary"], rec=rec_te))

    agg = {k: float(np.mean([r[k] for r in seed_res])) for k in seed_res[0]}
    for k in list(seed_res[0]):
        agg[f"{k}_std"] = float(np.std([r[k] for r in seed_res]))
    agg["seeds"] = seed_res
    agg["n_params"] = int(n_params)
    if pred_sink is not None:
        pred_sink["eegnet__probs"] = np.mean(probs_all, axis=0).astype(np.float32)
        pred_sink["eegnet__y"] = y[te]
        pred_sink["eegnet__pid"] = pid[te]
        if td["rec"] is not None:
            pred_sink["eegnet__rec"] = td["rec"][te]
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="work/cache_clean")
    ap.add_argument("--bench", default="work/cache_clean/bench")
    ap.add_argument("--bench_v2", default="results/bench_cache_v2")
    ap.add_argument("--tasks", nargs="+", default=list(ALL_TASKS) + ["erpcore_p3", "erpcore_lrp", "erpcore_n2pc"])
    ap.add_argument("--preds_dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"riemann": {}, "eegnet": {}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    for t in a.tasks:
        bdir = a.bench_v2 if t.startswith("erpcore_") else a.bench
        try:
            td = load_task(t, a.cache, bdir)
        except FileNotFoundError:
            print(f"  [skip missing] {t}", flush=True)
            continue
        if t.startswith("erpcore_"):
            td["binary"] = True
        y, pid, split, binary, rec = td["y"], td["pid"], td["split"], td["binary"], td["rec"]
        tr, va, te = split == "train", split == "val", split == "test"

        # 1. Riemannian Tangent-Space baseline
        if t not in res["riemann"]:
            t0 = time.time()
            F_r = extract_riemann_features(td["X"], dev)
            probs, C = _fit_probe(F_r[tr], y[tr], pid[tr],
                                  F_r[va] if va.any() else None, y[va] if va.any() else None,
                                  F_r[te], binary, device=dev)
            m = _score_predictions(y[te], probs, binary, rec=rec[te] if rec is not None else None)
            m["C"] = C
            m["feat_dim"] = int(F_r.shape[1])
            if t in ("tusl", "bcic2a", "siena"):
                n_grp = len(np.unique(pid))
                n_folds = n_grp if n_grp <= 15 else 5
                oof = np.zeros((len(y), td["n_classes"]), dtype=np.float64)
                for itr, ite in GroupKFold(n_folds).split(F_r, y, pid):
                    pf, _ = _fit_probe(F_r[itr], y[itr], pid[itr], None, None, F_r[ite], binary, device=dev)
                    oof[ite] = pf
                m["cv"] = _score_predictions(y, oof, binary)
            res["riemann"][t] = m
            if a.preds_dir:
                os.makedirs(a.preds_dir, exist_ok=True)
                ps = {"riemann__probs": probs.astype(np.float32), "riemann__y": y[te], "riemann__pid": pid[te]}
                if rec is not None:
                    ps["riemann__rec"] = rec[te]
                np.savez_compressed(os.path.join(a.preds_dir, f"riemann__{t}.npz"), **ps)
            print(f"  riemann | {t:<13} ({time.time()-t0:.1f}s) -> {m}", flush=True)
            json.dump(res, open(a.out, "w"), indent=2)

        # 2. Compact Supervised EEGNet (3 seeds)
        if t not in res["eegnet"]:
            t0 = time.time()
            psink = {} if a.preds_dir else None
            m = train_eegnet_task(td, dev, seeds=(0, 1, 2), pred_sink=psink)
            res["eegnet"][t] = m
            if psink:
                os.makedirs(a.preds_dir, exist_ok=True)
                np.savez_compressed(os.path.join(a.preds_dir, f"eegnet__{t}.npz"), **psink)
            print(f"  eegnet  | {t:<13} ({time.time()-t0:.1f}s) -> { {k: v for k, v in m.items() if k != 'seeds'} }", flush=True)
            json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
