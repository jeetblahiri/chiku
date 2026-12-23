"""Zero-shot cross-montage & channel-dropout transfer evaluation (Stage S5).

Trains frozen balanced logistic probes on the standard 19-ch 10-20 training split of
TUAB, TUSZ, and Siena, then evaluates ZERO-SHOT on test recordings reduced to:
  - 19ch  (full 10-20, 0% dropped)
  - 12ch  (Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,T7,T8 — 37% dropped)
  -  8ch  (Fp1,Fp2,C3,C4,T7,T8,O1,O2 — 58% dropped, ICU/ambulatory)
  -  4ch  (Fp1,Fp2,T7,T8 — 79% dropped, ultra-minimal wearable)
  - drop25 / drop50 (random channel dropout averaged over 3 seeds)

Compares Chiku's continuous spherical-harmonic FieldOperator projection (op_proj)
against naive zero-filling missing channels (zero_fill) on the exact same checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

import torch.nn as nn
import torch.nn.functional as F

from chiku.physics import CH19, FieldOperator  # noqa: E402
from eval_benchmarks import (extract_embeddings, load_model,  # noqa: E402
                             load_task, _score_predictions)

MONTAGES = {
    "19ch": list(CH19),
    "12ch": ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "T7", "T8"],
    "8ch":  ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"],
    "4ch":  ["Fp1", "Fp2", "T7", "T8"],
}


def make_subset_td(td: dict, keep_names: list[str], mode: str = "field_op") -> dict:
    """Create a test-only task dict with only keep_names present, either projected via
    continuous FieldOperator or naively zero-filled into the 19-ch grid."""
    idx = [list(CH19).index(c) for c in keep_names]
    te = td["split"] == "test"
    X_te = np.asarray(td["X"][te], dtype=np.float32)
    mask_te = td["mask"][te] if td["mask"] is not None else np.ones((len(X_te), 19), dtype=bool)
    if mode == "field_op":
        if len(keep_names) == 19:
            X_out, op = X_te, None
            m_out = mask_te
        else:
            X_out = X_te[:, idx, :]
            op = FieldOperator(keep_names)
            m_out = mask_te[:, idx]
    else:  # true naive zero_fill baseline: feed zeroed dropped channels through the FIXED 19-ch operator!
        X_out = np.zeros_like(X_te)
        X_out[:, idx, :] = X_te[:, idx, :]
        # Keep full 19-channel mask so Field() applies the fixed 19-ch operator to the zero-filled tensor
        # rather than rebuilding the Bayesian inverse for only the kept channels.
        m_out = np.ones_like(mask_te, dtype=bool)
        op = None
    return dict(
        X=X_out, y=td["y"][te], pid=td["pid"][te],
        split=np.full(len(X_out), "test"),
        mask=m_out, rec=td["rec"][te] if td["rec"] is not None else None,
        channels=keep_names if mode == "field_op" else list(CH19),
        op=op, binary=td["binary"], n_classes=td["n_classes"],
    )


def fit_logreg_wb(Xtr: np.ndarray, ytr: np.ndarray, C: float, n_classes: int, device):
    N, D = Xtr.shape
    Xt = torch.from_numpy(Xtr.astype(np.float32, copy=False)).to(device)
    yt = torch.from_numpy(ytr.astype(np.int64, copy=False)).to(device)
    counts = torch.bincount(yt, minlength=n_classes).float().clamp(min=1.0)
    sw = (float(N) / (float(n_classes) * counts))[yt]
    W = nn.Parameter(torch.zeros(D, n_classes, device=device, dtype=torch.float32))
    b = nn.Parameter(torch.zeros(n_classes, device=device, dtype=torch.float32))
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=100, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")
    reg = 0.5 / (float(C) * float(N))

    def closure():
        opt.zero_grad()
        loss = (F.cross_entropy(Xt @ W + b, yt, reduction="none") * sw).mean() + reg * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().clone(), b.detach().clone()


def fit_probe_on_train(E_tr: np.ndarray, y_tr: np.ndarray, E_va: np.ndarray, y_va: np.ndarray, device):
    Xtr, Xva, stats = _pca_and_scale_with_transform(E_tr, E_va, device=device)
    best_auc, best_clf = -1.0, None
    for C in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        W, b = fit_logreg_wb(Xtr, y_tr, C=C, n_classes=2, device=device)
        with torch.no_grad():
            logits = torch.as_tensor(Xva, dtype=torch.float32, device=device) @ W + b
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        m = _score_predictions(y_va, probs, binary=True)
        if m["auroc"] > best_auc:
            best_auc = m["auroc"]
            best_clf = (W, b)
    return stats, best_clf


def _pca_and_scale_with_transform(Xtr, Xva, max_dim=256, device=None):
    mean = Xtr.mean(0, keepdims=True)
    std = Xtr.std(0, keepdims=True) + 1e-6
    Atr = np.nan_to_num((Xtr - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    Ava = np.nan_to_num((Xva - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    V = None
    if Atr.shape[1] > max_dim:
        t = torch.as_tensor(Atr, dtype=torch.float32, device=device)
        q = min(max_dim, min(Atr.shape) - 1)
        _, _, V = torch.pca_lowrank(t, q=q, center=False, niter=3)
        Atr = (t @ V).cpu().numpy()
        Ava = (torch.as_tensor(Ava, dtype=torch.float32, device=device) @ V).cpu().numpy()
        V = V.cpu().numpy()
    return Atr, Ava, (mean, std, V)


def eval_probe_on_test(E_te, y_te, rec_te, stats, clf, device):
    mean, std, V = stats
    Ate = np.nan_to_num((E_te - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    if V is not None:
        Ate = Ate @ V
    W, b = clf
    with torch.no_grad():
        logits = torch.as_tensor(Ate, dtype=torch.float32, device=device) @ W + b
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return _score_predictions(y_te, probs, binary=True, rec=rec_te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--cache", default="work/cache")
    ap.add_argument("--bench", default="work/cache/bench")
    ap.add_argument("--tasks", nargs="+", default=["tuab", "tusz", "siena"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = {t: load_task(t, a.cache, a.bench) for t in a.tasks}
    res = {}

    for ckpt in a.ckpts:
        name = os.path.basename(os.path.dirname(ckpt))
        t0 = time.time()
        model, stats_m = load_model(ckpt, dev)
        model.eval()
        res[name] = {}
        for t, td in tasks.items():
            # Fit 19-ch probe on train/val
            tr_mask = td["split"] == "train"
            va_mask = td["split"] == "val"
            if va_mask.sum() == 0:
                # Carve 15% patient-disjoint val from train
                pids = np.unique(td["pid"][tr_mask])
                rng = np.random.default_rng(0)
                va_pids = set(rng.choice(pids, max(1, int(0.15 * len(pids))), replace=False))
                va_mask = tr_mask & np.isin(td["pid"], list(va_pids))
                tr_mask = tr_mask & ~va_mask
            td_trva = dict(td, X=td["X"][tr_mask | va_mask],
                           mask=td["mask"][tr_mask | va_mask] if td["mask"] is not None else None)
            E_all = extract_embeddings(model, stats_m, td_trva, dev, batch=128)["learned_peak"]
            is_tr = tr_mask[tr_mask | va_mask]
            p_stats, clf = fit_probe_on_train(
                E_all[is_tr], td["y"][tr_mask], E_all[~is_tr], td["y"][va_mask], dev
            )
            res[name][t] = {}
            for mname, chans in MONTAGES.items():
                modes = ["field_op"] if mname == "19ch" else ["field_op", "zero_fill"]
                for mode in modes:
                    sub = make_subset_td(td, chans, mode=mode)
                    E_te = extract_embeddings(model, stats_m, sub, dev, batch=128)["learned_peak"]
                    met = eval_probe_on_test(E_te, sub["y"], sub["rec"], p_stats, clf, dev)
                    key = mname if mname == "19ch" else f"{mname}_{mode}"
                    res[name][t][key] = met
            # Random 25% and 50% channel dropout (3 seeds)
            for frac, tag in ((0.75, "drop25"), (0.50, "drop50")):
                k_keep = int(round(19 * frac))
                for mode in ("field_op", "zero_fill"):
                    aucs = []
                    for seed in (0, 1, 2):
                        rng = np.random.default_rng(100 + seed)
                        chans = [CH19[i] for i in sorted(rng.choice(19, k_keep, replace=False))]
                        sub = make_subset_td(td, chans, mode=mode)
                        E_te = extract_embeddings(model, stats_m, sub, dev, batch=128)["learned_peak"]
                        met = eval_probe_on_test(E_te, sub["y"], sub["rec"], p_stats, clf, dev)
                        aucs.append(met["auroc_rec"] if t == "tuab" and "auroc_rec" in met else met["auroc"])
                    res[name][t][f"{tag}_{mode}"] = {"primary_auc": float(np.mean(aucs)), "std": float(np.std(aucs))}
            k19 = "auroc_rec" if t == "tuab" else "auroc"
            r = res[name][t]
            print(f"  {name:<26} | {t:<5} | 19ch={r['19ch'][k19]:.2f} | "
                  f"12ch op={r['12ch_field_op'][k19]:.2f} zf={r['12ch_zero_fill'][k19]:.2f} | "
                  f"8ch op={r['8ch_field_op'][k19]:.2f} zf={r['8ch_zero_fill'][k19]:.2f} | "
                  f"4ch op={r['4ch_field_op'][k19]:.2f} zf={r['4ch_zero_fill'][k19]:.2f} | "
                  f"d50 op={r['drop50_field_op']['primary_auc']:.2f} zf={r['drop50_zero_fill']['primary_auc']:.2f}",
                  flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[{name}] done in {time.time() - t0:.1f}s", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
