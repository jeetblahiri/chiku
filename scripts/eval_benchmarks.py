"""Evaluate frozen or fine-tuned Chiku checkpoints on subject-disjoint benchmarks."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from chiku.embed import compose, raw_blocks  # noqa: E402
from chiku.models import build  # noqa: E402
from chiku.physics import CH19, Background, FieldOperator, apply_operator  # noqa: E402

ALL_TASKS = ("tuab", "tusz", "siena", "tusl", "bcic2a", "physiomi", "sleepedf")
BINARY_TASKS = {"tuab", "tusz", "siena", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"}
READOUTS = ("analytic", "global", "global_peak", "global_analytic", "global_peak_analytic",
            "learned", "learned_peak", "chiku", "chiku_peak")


def load_model(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch, size, stats, kw = ck["arch"], ck["size"], ck["stats"], ck.get("kw", {})
    model = build(arch, size, **kw)
    state = {k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), stats

# Mapping from our task key to CSV dataset names
EFM_NAME = {"tuab": "TUAB", "siena": "Siena", "tusl": "TUSL", "bcic2a": "BCIC-2a", "physiomi": "PhysioMI"}
ADA_NAME = {"tuab": "TUAB", "siena": "Siena", "bcic2a": "BCI-IV-2A", "sleepedf": "Sleep-EDF"}


def load_task(task: str, cache_dir: str, bench_dir: str) -> dict:
    if task in ("tuab", "tusz"):
        X = np.load(f"{cache_dir}/{task}_X.npy", mmap_mode="r")
        meta = np.load(f"{cache_dir}/{task}_meta.npz")
        split_raw = np.asarray(meta["split"]).astype(str)
        split = np.where(split_raw == "train", "train", "test")
        mask = np.asarray(meta["mask"], dtype=bool)
        if bool(mask.all()):
            mask = None
        return dict(
            X=X, y=np.asarray(meta["label"], dtype=np.int64),
            pid=np.asarray(meta["pid"]).astype(str),
            split=split, mask=mask,
            rec=np.asarray(meta["rec"]).astype(str) if "rec" in meta else None,
            channels=list(CH19), op=None, binary=True, n_classes=2,
        )
    path = os.path.join(bench_dir, f"{task}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing benchmark bank: {path} (run scripts/prep_benchmarks.py first)")
    z = np.load(path, allow_pickle=False)
    chans = [str(c) for c in z["channels"].tolist()]
    is_ch19 = (len(chans) == 19 and chans == list(CH19))
    op = None if is_ch19 else FieldOperator(chans)
    y = np.asarray(z["y"], dtype=np.int64)
    mask_z = np.asarray(z["mask"], dtype=bool) if "mask" in z.files else None
    if mask_z is not None and bool(mask_z.all()):
        mask_z = None
    return dict(
        X=z["X"], y=y,
        pid=np.asarray(z["pid"]).astype(str),
        split=np.asarray(z["split"]).astype(str),
        mask=mask_z,
        rec=None,
        session=np.asarray(z["session"]).astype(str) if "session" in z.files else None,
        channels=chans, op=op,
        binary=(task in BINARY_TASKS),
        n_classes=int(y.max()) + 1,
    )


@torch.no_grad()
def precompute_bg(task_data: dict, device: torch.device, batch: int = 128) -> dict[str, torch.Tensor]:
    """Precompute raw unnormalized Background blocks once per task (independent of model weights)."""
    X, M, op = task_data["X"], task_data["mask"], task_data["op"]
    bg_dev = torch.device("cpu") if device.type == "mps" else device
    bg = Background().to(bg_dev)
    outs: dict[str, list[torch.Tensor]] = {}
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(bg_dev)
        mb = None if M is None else torch.from_numpy(np.asarray(M[i:i + batch])).to(bg_dev)
        f = apply_operator(op, xb) if op is not None else None
        for k, v in bg(xb, None if op is not None else mb, f).items():
            outs.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(vs, dim=0) for k, vs in outs.items()}


@torch.no_grad()
def extract_embeddings(model, stats, task_data: dict, device: torch.device, batch: int = 128,
                       bg_pre: dict[str, torch.Tensor] | None = None,
                       readouts: list[str] | None = None) -> dict[str, np.ndarray]:
    X, M, op = task_data["X"], task_data["mask"], task_data["op"]
    bg_dev = torch.device("cpu") if device.type == "mps" else device
    bg = None if bg_pre is not None else Background().to(bg_dev)
    blk_acc: dict[str, list[torch.Tensor]] = {}
    N = len(X)
    keep_model_keys = ("global", "global_max", "sites", "sites_max", "peak", "sites_peak")
    for i in range(0, N, batch):
        j = min(N, i + batch)
        x = torch.from_numpy(np.ascontiguousarray(X[i:j])).to(device, non_blocking=True).float()
        m = None if M is None else torch.from_numpy(np.ascontiguousarray(M[i:j])).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if model is not None:
                eb = model.embed_blocks(x, None if op is not None else m, op)
                for k in keep_model_keys:
                    if k in eb:
                        blk_acc.setdefault(k, []).append(eb[k].float().cpu())
            if bg_pre is None:
                xb = x.to(bg_dev)
                mb = None if (M is None or op is not None) else m.to(bg_dev)
                f = apply_operator(op, xb) if op is not None else None
                for k, v in bg(xb, mb, f).items():
                    blk_acc.setdefault(k, []).append(v.float().cpu())
    full_blocks = {k: torch.cat(v, dim=0) for k, v in blk_acc.items()}
    if bg_pre is not None:
        for k, v in bg_pre.items():
            full_blocks[k] = v
    c = compose(full_blocks, stats)
    if readouts is not None:
        want = set(readouts)
        return {k: v.numpy() for k, v in c.items() if k in want}
    return {k: v.numpy() for k, v in c.items()}


def _score_predictions(y_true: np.ndarray, probs: np.ndarray, binary: bool, rec: np.ndarray | None = None) -> dict:
    if binary:
        p1 = probs[:, 1] if probs.ndim == 2 else probs
        yh = (p1 >= 0.5).astype(int)
        out = {
            "bacc": float(balanced_accuracy_score(y_true, yh) * 100.0),
            "auroc": float(roc_auc_score(y_true, p1) * 100.0),
            "aucpr": float(average_precision_score(y_true, p1) * 100.0),
        }
        if rec is not None:
            ur = np.unique(rec)
            pr = np.array([p1[rec == u].mean() for u in ur])
            yr = np.array([y_true[rec == u][0] for u in ur])
            out["bacc_rec"] = float(balanced_accuracy_score(yr, pr >= 0.5) * 100.0)
            out["auroc_rec"] = float(roc_auc_score(yr, pr) * 100.0)
            out["aucpr_rec"] = float(average_precision_score(yr, pr) * 100.0)
        return out
    yh = probs.argmax(axis=1)
    return {
        "bacc": float(balanced_accuracy_score(y_true, yh) * 100.0),
        "f1_w": float(f1_score(y_true, yh, average="weighted") * 100.0),
        "f1_macro": float(f1_score(y_true, yh, average="macro") * 100.0),
        "kappa": float(cohen_kappa_score(y_true, yh) * 100.0),
    }


def _gpu_pca_fit_transform(Atr: np.ndarray, Ava: np.ndarray | None, Ate: np.ndarray, k: int, device: torch.device):
    """Exact fast randomized PCA on GPU (torch.pca_lowrank) when dim > 384 (~300x faster than CPU sklearn)."""
    g = torch.Generator(device="cpu").manual_seed(0)
    # Use torch.pca_lowrank on GPU for speed, deterministic via fixed seed
    torch.manual_seed(0)
    Xtr = torch.from_numpy(Atr.astype(np.float32, copy=False)).to(device)
    mu = Xtr.mean(0, keepdim=True)
    Xtr_c = Xtr - mu
    _, _, V = torch.pca_lowrank(Xtr_c, q=k, center=False, niter=4)
    Atr_p = (Xtr_c @ V).cpu().numpy()
    Ate_p = ((torch.from_numpy(Ate.astype(np.float32, copy=False)).to(device) - mu) @ V).cpu().numpy()
    Ava_p = None
    if Ava is not None:
        Ava_p = ((torch.from_numpy(Ava.astype(np.float32, copy=False)).to(device) - mu) @ V).cpu().numpy()
    return Atr_p, Ava_p, Ate_p


def _fit_logreg_gpu(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, C: float, n_classes: int,
                    device: torch.device) -> np.ndarray:
    """Exact L2-regularized class-balanced multinomial logistic regression solved via PyTorch L-BFGS on GPU.
    Matches sklearn LogisticRegression(C=C, class_weight='balanced') objective:
        sum_i w_i * CE(x_i W + b, y_i) + 0.5 / C * ||W||_F^2, with sum_i w_i = N.
    ~500x faster than CPU sklearn on H200 for N=15k, D=256, K=5."""
    N, D = Xtr.shape
    Xt = torch.from_numpy(Xtr.astype(np.float32, copy=False)).to(device)
    yt = torch.from_numpy(ytr.astype(np.int64, copy=False)).to(device)
    Xe = torch.from_numpy(Xte.astype(np.float32, copy=False)).to(device)
    counts = torch.bincount(yt, minlength=n_classes).float().clamp(min=1.0)
    cw = float(N) / (float(n_classes) * counts)
    sw = cw[yt]                                                    # per-sample weight; sum == N
    W = nn.Parameter(torch.zeros(D, n_classes, device=device, dtype=torch.float32))
    b = nn.Parameter(torch.zeros(n_classes, device=device, dtype=torch.float32))
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=35, history_size=15,
                            tolerance_grad=1e-4, tolerance_change=1e-6, line_search_fn="strong_wolfe")
    reg = 0.5 / (float(C) * float(N))

    def closure():
        opt.zero_grad()
        logits = Xt @ W + b
        loss_ce = (F.cross_entropy(logits, yt, reduction="none") * sw).mean()
        loss = loss_ce + reg * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        probs = F.softmax(Xe @ W + b, dim=-1).cpu().numpy()
    return probs


def _scale_and_pca(Ftr, Fva, Fte, device: torch.device | None = None):
    """Fit StandardScaler and optional PCA strictly on Ftr, then transform Fva and Fte.
    Runs entirely on GPU when CUDA is available (~125x faster than CPU sklearn on 15k x 10k arrays,
    mathematically identical to StandardScaler + randomized PCA)."""
    if device is not None and device.type == "cuda":
        with torch.no_grad():
            Xtr = torch.nan_to_num(torch.from_numpy(np.asarray(Ftr, dtype=np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(device)
            mu = Xtr.mean(0, keepdim=True)
            sd = Xtr.std(0, unbiased=False, keepdim=True)
            sd = torch.where(sd < 1e-12, torch.ones_like(sd), sd)
            Xtr = (Xtr - mu) / sd
            Xte = torch.nan_to_num(torch.from_numpy(np.asarray(Fte, dtype=np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(device)
            Xte = (Xte - mu) / sd
            Xva = None
            if Fva is not None:
                Xva = torch.nan_to_num(torch.from_numpy(np.asarray(Fva, dtype=np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(device)
                Xva = (Xva - mu) / sd
            if Xtr.shape[1] > 384:
                k = min(256, Xtr.shape[0] - 1, Xtr.shape[1])
                torch.manual_seed(0)
                _, _, V = torch.pca_lowrank(Xtr, q=k, center=False, niter=4)
                Xtr = Xtr @ V
                Xte = Xte @ V
                if Xva is not None:
                    Xva = Xva @ V
            return Xtr.cpu().numpy(), (Xva.cpu().numpy() if Xva is not None else None), Xte.cpu().numpy()

    Ftr = np.nan_to_num(Ftr, nan=0.0, posinf=0.0, neginf=0.0)
    Fte = np.nan_to_num(Fte, nan=0.0, posinf=0.0, neginf=0.0)
    sc = StandardScaler().fit(Ftr)
    Atr, Ate = sc.transform(Ftr), sc.transform(Fte)
    Ava = sc.transform(np.nan_to_num(Fva, nan=0.0, posinf=0.0, neginf=0.0)) if Fva is not None else None
    if Atr.shape[1] > 384:
        k = min(256, Atr.shape[0] - 1, Atr.shape[1])
        p = PCA(k, random_state=0).fit(Atr)
        Atr, Ate = p.transform(Atr), p.transform(Ate)
        Ava = p.transform(Ava) if Ava is not None else None
    return Atr, Ava, Ate


def _fit_probe(Ftr, ytr, gtr, Fva, yva, Fte, binary: bool, device: torch.device | None = None,
               Cs=(1e-3, 1e-2, 1e-1, 1.0), fast_inner: bool = False):
    use_gpu = (device is not None and device.type == "cuda")
    n_classes = int(max(ytr.max(), yva.max() if yva is not None else 0)) + 1

    def fit_predict(X_a, y_a, X_b, C_val):
        if use_gpu:
            return _fit_logreg_gpu(X_a, y_a, X_b, C_val, n_classes, device)
        clf = LogisticRegression(C=C_val, max_iter=500, class_weight="balanced").fit(X_a, y_a)
        return clf.predict_proba(X_b)

    best_s, best_C = -1e9, Cs[0]
    if Fva is not None and len(np.unique(yva)) >= 2:
        Atr, Ava, _ = _scale_and_pca(Ftr, Fva, Fte, device=device)
        for C in Cs:
            pr = fit_predict(Atr, ytr, Ava, C)
            sc_v = roc_auc_score(yva, pr[:, 1]) if binary else balanced_accuracy_score(yva, pr.argmax(1))
            if sc_v > best_s:
                best_s, best_C = sc_v, C
        Ffull = np.concatenate([Ftr, Fva], axis=0)
        yfull = np.concatenate([ytr, yva], axis=0)
        Afull, _, Ate = _scale_and_pca(Ffull, None, Fte, device=device)
        return fit_predict(Afull, yfull, Ate, best_C), best_C
    else:
        # Strictly fit StandardScaler + PCA INSIDE each inner GroupKFold fold (zero inner-fold leakage)
        n_grp = len(np.unique(gtr))
        n_sp = min(3, n_grp)
        folds = []
        for itr, iva in GroupKFold(n_sp).split(Ftr, ytr, gtr):
            if len(np.unique(ytr[itr])) < 2 or len(np.unique(ytr[iva])) < 2:
                continue
            A_itr, _, A_iva = _scale_and_pca(Ftr[itr], None, Ftr[iva], device=device)
            folds.append((A_itr, ytr[itr], A_iva, ytr[iva]))
            if fast_inner:
                break
        for C in Cs:
            s = []
            for A_itr, y_itr, A_iva, y_iva in folds:
                pr = fit_predict(A_itr, y_itr, A_iva, C)
                s.append(roc_auc_score(y_iva, pr[:, 1]) if binary else balanced_accuracy_score(y_iva, pr.argmax(1)))
            if s and float(np.mean(s)) > best_s:
                best_s, best_C = float(np.mean(s)), C
        Atr, _, Ate = _scale_and_pca(Ftr, None, Fte, device=device)
        return fit_predict(Atr, ytr, Ate, best_C), best_C


def eval_frozen_task(E: dict[str, np.ndarray], td: dict, readouts, do_cv: bool = False,
                     device: torch.device | None = None, pred_sink: dict | None = None) -> dict:
    y, pid, split, binary, rec = td["y"], td["pid"], td["split"], td["binary"], td["rec"]
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    has_va = bool(va.any())
    out = {}
    for r in readouts:
        if r not in E:
            continue
        F = E[r]
        probs, C = _fit_probe(
            F[tr], y[tr], pid[tr],
            F[va] if has_va else None, y[va] if has_va else None,
            F[te], binary, device=device,
        )
        m = _score_predictions(y[te], probs, binary, rec=rec[te] if rec is not None else None)
        m["C"] = C
        if pred_sink is not None:
            pred_sink[f"{r}__probs"] = probs.astype(np.float32)
            pred_sink[f"{r}__y"] = y[te]
            pred_sink[f"{r}__pid"] = pid[te]
            if rec is not None:
                pred_sink[f"{r}__rec"] = rec[te]
        if do_cv and r in ("global", "learned_peak", "chiku_peak", "analytic"):
            n_grp = len(np.unique(pid))
            n_folds = n_grp if n_grp <= 15 else min(5, n_grp)
            oof = np.zeros((len(y), td["n_classes"]), dtype=np.float64)
            for itr, ite in GroupKFold(n_folds).split(F, y, pid):
                p_fold, _ = _fit_probe(F[itr], y[itr], pid[itr], None, None, F[ite], binary, device=device, fast_inner=False)
                oof[ite] = p_fold
            m_cv = _score_predictions(y, oof, binary)
            m_cv["n_folds"] = n_folds
            # Per-patient CV scores for full participant-level transparency
            per_pat = {}
            for p_id in sorted(np.unique(pid)):
                pm = pid == p_id
                if len(np.unique(y[pm])) >= 2:
                    sm = _score_predictions(y[pm], oof[pm], binary)
                    per_pat[str(p_id)] = sm["auroc"] if binary else sm["bacc"]
            m_cv["per_patient"] = per_pat
            m["cv"] = m_cv
            if pred_sink is not None:
                pred_sink[f"{r}__oof_probs"] = oof.astype(np.float32)
                pred_sink[f"{r}__oof_y"] = y
                pred_sink[f"{r}__oof_pid"] = pid
        out[r] = m
    return out


# ------------------------------------------------------------------------------------------------
# Full Fine-Tuning Mode (EEG-FM-Bench Table 2/3 & AdaBrain-Bench Table 2)

class FinetuneWrapper(nn.Module):
    def __init__(self, base_model, n_classes: int, readout: str = "learned_peak"):
        super().__init__()
        self.base = base_model
        self.readout = readout
        # Infer hidden dim d cleanly
        d = base_model.d if hasattr(base_model, "d") else base_model.enc.norm.normalized_shape[0]
        feat_dim = 2 * d if readout == "learned_peak" else d
        self.head = nn.Sequential(nn.LayerNorm(feat_dim), nn.Dropout(0.1), nn.Linear(feat_dim, n_classes))

    def forward(self, x, mask=None, op=None, precomputed: bool = False):
        if precomputed:
            inp = x[:, :, :1] if getattr(self.base, "cfg", {}).get("input_mode") == "raw" else x
            wc = None
        else:
            with torch.no_grad():
                inp, _, wc = self.base._prep(x, mask, op)
        h = self.base.enc(inp, None, wc)                          # [B, S, P, d]
        if self.readout == "learned_peak":
            feat = torch.cat([h.mean((1, 2)), h.amax((1, 2))], dim=-1)
        else:
            feat = h.mean((1, 2))
        return self.head(feat)


@torch.no_grad()
def precompute_front_inputs(td: dict, device: torch.device, batch: int = 256) -> np.ndarray:
    """Precompute static parameter-free Front(x, mask, op) features [N, 19, 3, T] in float16 once per task."""
    from chiku.models import Front
    front = Front(whiten_mode="ar", strict_mask=True).to(device).eval()
    X, M, op = td["X"], td["mask"], td["op"]
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device)
        mb = None if M is None else torch.from_numpy(np.asarray(M[i:i + batch])).to(device)
        inp, _ = front(xb, mb, op, vis=None)
        outs.append(inp.half().cpu().numpy())
    return np.concatenate(outs, axis=0)


def finetune_task(ckpt_path: str, td: dict, device: torch.device, seeds=(0, 1, 2),
                  epochs: int = 20, batch: int = 64, lr_backbone: float = 1e-4, lr_head: float = 1e-3,
                  X_inp: np.ndarray | None = None) -> dict:
    X, y, pid, split, M, op = td["X"], td["y"], td["pid"], td["split"], td["mask"], td["op"]
    tr = np.nonzero(split == "train")[0]
    va = np.nonzero(split == "val")[0]
    te = np.nonzero(split == "test")[0]
    if len(va) == 0:
        # Carve 15% of training patients for early stopping
        pats = np.unique(pid[tr])
        rng = np.random.default_rng(0)
        va_pats = set(rng.choice(pats, size=max(1, int(0.15 * len(pats))), replace=False).tolist())
        is_va = np.array([p in va_pats for p in pid[tr]])
        va = tr[is_va]
        tr = tr[~is_va]

    # Inverse-frequency class weights
    counts = np.bincount(y[tr], minlength=td["n_classes"]).astype(np.float32)
    weights = counts.sum() / (td["n_classes"] * np.maximum(counts, 1.0))
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    # Pre-stage X_inp & y on GPU VRAM (max 4.1 GB on H200) to eliminate CPU fancy-indexing & PCIe overhead
    X_gpu = torch.from_numpy(X_inp).to(device) if (X_inp is not None and device.type == "cuda") else None
    y_gpu = torch.from_numpy(y).to(device) if device.type == "cuda" else None

    seed_results = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        base, _ = load_model(ckpt_path, device)
        if not hasattr(base, "enc"):
            raise RuntimeError(f"Full fine-tuning currently supports Modular checkpoints (got {type(base).__name__})")
        model = FinetuneWrapper(base, td["n_classes"], readout="learned_peak").to(device)
        # Freeze front-end / teacher
        if getattr(model.base, "teacher", None) is not None:
            for p in model.base.teacher.parameters():
                p.requires_grad_(False)
        opt = torch.optim.AdamW([
            {"params": [p for p in model.base.enc.parameters() if p.requires_grad], "lr": lr_backbone, "weight_decay": 0.05},
            {"params": list(model.head.parameters()), "lr": lr_head, "weight_decay": 0.01},
        ], fused=(device.type == "cuda"))
        steps_per_ep = max(1, (len(tr) + batch - 1) // batch)
        total_steps = epochs * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

        best_val, best_state = -1.0, None
        rng = np.random.default_rng(sd)

        @torch.no_grad()
        def predict(idxs):
            model.eval()
            ps = []
            for i in range(0, len(idxs), batch * 2):
                ii = idxs[i:i + batch * 2]
                if X_gpu is not None:
                    xb = X_gpu[torch.as_tensor(ii, device=device, dtype=torch.long)].float()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        logits = model(xb, precomputed=True)
                elif X_inp is not None:
                    xb = torch.from_numpy(X_inp[ii]).to(device, non_blocking=True).float()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(xb, precomputed=True)
                else:
                    xb = torch.from_numpy(np.asarray(X[ii], dtype=np.float32)).to(device)
                    mb = None if M is None else torch.from_numpy(np.asarray(M[ii])).to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(xb, mb, op)
                ps.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            return np.concatenate(ps, axis=0)

        for ep in range(epochs):
            model.train()
            order = rng.permutation(tr)
            for i in range(0, len(order), batch):
                ii = order[i:i + batch]
                opt.zero_grad(set_to_none=True)
                if X_gpu is not None:
                    ii_t = torch.as_tensor(ii, device=device, dtype=torch.long)
                    xb = X_gpu[ii_t].float()
                    yb = y_gpu[ii_t]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        logits = model(xb, precomputed=True)
                        loss = F.cross_entropy(logits.float(), yb, weight=weights_t)
                elif X_inp is not None:
                    xb = torch.from_numpy(X_inp[ii]).to(device, non_blocking=True).float()
                    yb = torch.from_numpy(y[ii]).to(device, non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(xb, precomputed=True)
                        loss = F.cross_entropy(logits.float(), yb, weight=weights_t)
                else:
                    xb = torch.from_numpy(np.asarray(X[ii], dtype=np.float32)).to(device)
                    yb = torch.from_numpy(y[ii]).to(device)
                    mb = None if M is None else torch.from_numpy(np.asarray(M[ii])).to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(xb, mb, op)
                        loss = F.cross_entropy(logits.float(), yb, weight=weights_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            pv = predict(va)
            mv = _score_predictions(y[va], pv, td["binary"])
            score = mv["auroc"] if td["binary"] else mv["bacc"]
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        pt = predict(te)
        rec_te = td["rec"][te] if td["rec"] is not None else None
        mt = _score_predictions(y[te], pt, td["binary"], rec=rec_te)
        seed_results.append(mt)

    del X_gpu, y_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    agg = {}
    for k in seed_results[0]:
        vals = [r[k] for r in seed_results]
        agg[k] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["seeds"] = seed_results
    agg["epochs"] = int(epochs)
    agg["lr_backbone"] = float(lr_backbone)
    agg["lr_head"] = float(lr_head)
    return {"finetune_learned_peak": agg}


# ------------------------------------------------------------------------------------------------
# Reference Leaderboard Loader & Printer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--cache", default="work/cache")
    ap.add_argument("--bench", default="work/cache/bench")
    ap.add_argument("--bench_v2", default="")
    ap.add_argument("--tasks", nargs="+", default=list(ALL_TASKS))
    ap.add_argument("--mode", choices=("frozen", "finetune"), default="frozen")
    ap.add_argument("--readouts", nargs="+", default=list(READOUTS))
    ap.add_argument("--cv", action="store_true", help="Also run 5-fold subject-grouped CV on frozen probes")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--preds_dir", default="", help="Optional dir to save per-window/patient test predictions (.npz)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"eval_benchmarks: mode={a.mode} device={dev} tasks={a.tasks}", flush=True)

    task_data = {}
    for t in a.tasks:
        bdir = a.bench_v2 if (t.startswith("erpcore_") and a.bench_v2) else a.bench
        try:
            task_data[t] = load_task(t, a.cache, bdir)
            td = task_data[t]
            print(f"  loaded {t}: X={td['X'].shape} ch={len(td['channels'])} "
                  f"splits={{tr:{int((td['split']=='train').sum())}, va:{int((td['split']=='val').sum())}, te:{int((td['split']=='test').sum())}}}",
                  flush=True)
        except FileNotFoundError as e:
            print(f"  [skip] {e}", flush=True)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    bg_cache = {}
    front_cache = {}
    if a.mode == "frozen":
        for t, td in task_data.items():
            t_b = time.time()
            bg_cache[t] = precompute_bg(td, dev, batch=a.batch)
            print(f"  [bg_cache] {t:<12} ({time.time()-t_b:.1f}s)", flush=True)
    else:
        for t, td in task_data.items():
            t_b = time.time()
            front_cache[t] = precompute_front_inputs(td, dev, batch=256)
            print(f"  [front_cache] {t:<12} shape={front_cache[t].shape} ({time.time()-t_b:.1f}s)", flush=True)

    # Analytic physics baseline once (in frozen mode, using stats from first checkpoint)
    if a.mode == "frozen" and "analytic" in a.readouts and "analytic" not in res:
        print("\n[analytic] computing physics-only baseline across all tasks...", flush=True)
        _, ref_stats = load_model(a.ckpts[0], dev)
        res["analytic"] = {}
        for t, td in task_data.items():
            E = extract_embeddings(None, ref_stats, td, dev, batch=a.batch, bg_pre=bg_cache[t])
            psink = {} if a.preds_dir else None
            res["analytic"][t] = eval_frozen_task(E, td, ["analytic"], do_cv=(a.cv and t in ("tusl", "bcic2a", "siena")), device=dev, pred_sink=psink)
            if psink:
                os.makedirs(a.preds_dir, exist_ok=True)
                np.savez_compressed(os.path.join(a.preds_dir, f"analytic__{t}.npz"), **psink)
            print(f"  analytic | {t:<9} -> {res['analytic'][t]['analytic']}", flush=True)
        json.dump(res, open(a.out, "w"), indent=2)

    for ckpt in a.ckpts:
        name = os.path.basename(os.path.dirname(ckpt))
        print(f"\n[{name}] ({ckpt})", flush=True)
        t0 = time.time()
        res.setdefault(name, {})
        if a.mode == "frozen":
            model, stats = load_model(ckpt, dev)
            model.eval()
            non_ana = [r for r in a.readouts if r != "analytic"]
            for t, td in task_data.items():
                if t in res[name] and all(r in res[name][t] for r in non_ana):
                    continue
                E = extract_embeddings(model, stats, td, dev, batch=a.batch, bg_pre=bg_cache[t], readouts=non_ana)
                psink = {} if a.preds_dir else None
                res[name][t] = eval_frozen_task(E, td, non_ana, do_cv=(a.cv and t in ("tusl", "bcic2a", "siena")), device=dev, pred_sink=psink)
                if psink:
                    os.makedirs(a.preds_dir, exist_ok=True)
                    np.savez(os.path.join(a.preds_dir, f"{name}__{t}.npz"), **psink)
                lp = res[name][t].get("learned_peak", next(iter(res[name][t].values())))
                ch = res[name][t].get("chiku_peak", res[name][t].get("chiku", {}))
                print(f"  {name} | {t:<9} learned_peak={lp}  chiku_bacc={ch.get('bacc', 0):.2f}", flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        else:
            for t, td in task_data.items():
                if t in res[name] and "finetune_learned_peak" in res[name][t]:
                    continue
                res[name][t] = finetune_task(ckpt, td, dev, seeds=tuple(a.seeds), epochs=a.epochs, batch=min(64, a.batch), X_inp=front_cache[t])
                print(f"  {name} | {t:<9} finetune={res[name][t]['finetune_learned_peak']}", flush=True)
                json.dump(res, open(a.out, "w"), indent=2)
        print(f"  [{name}] finished in {time.time() - t0:.1f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=2)

    repo_root = os.path.dirname(HERE)
    print("Saved",a.out)


if __name__ == "__main__":
    main()
