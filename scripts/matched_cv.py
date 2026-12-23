"""Build standalone analytic scores and matched inner-fold cross-validation."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chiku.embed import compose
from chiku.physics import Background, apply_operator
from eval_benchmarks import _score_predictions, load_model, load_task

CACHE_DIR = str(ROOT / "work/cache")
BENCH_V1 = str(ROOT / "work/cache/bench")
BENCH_V2 = str(ROOT / "results/bench_cache_v2")
PREDS_DIR = ROOT / "results/benchmarks_v2/preds"


def load_any_task(task: str) -> dict:
    if task.startswith("erpcore_"):
        td = load_task(task, CACHE_DIR, BENCH_V2)
        td["binary"] = True
        return td
    return load_task(task, CACHE_DIR, BENCH_V1)


@torch.no_grad()
def precompute_analytic_raw(td: dict, batch: int = 256) -> dict[str, torch.Tensor]:
    X, mask, op = td["X"], td["mask"], td["op"]
    bg_cpu = Background().cpu()
    acc: dict[str, list[torch.Tensor]] = {}
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i : i + batch], dtype=np.float32))
        mb = torch.from_numpy(mask[i : i + batch]) if mask is not None else None
        f = apply_operator(op, xb) if op is not None else None
        for k, v in bg_cpu(xb, mb, f).items():
            acc.setdefault(k, []).append(v.float())
    return {k: torch.cat(vs, dim=0) for k, vs in acc.items()}


@torch.no_grad()
def extract_all_readouts(model, stats, td: dict, device: torch.device,
                         ab_raw: dict[str, torch.Tensor], batch: int = 64) -> dict[str, np.ndarray]:
    X, mask, op = td["X"], td["mask"], td["op"]
    # Flat transformers have 760-token quadratic attention: keep batch small on Apple unified memory!
    is_flat = getattr(model, "cfg", {}).get("arch", "") == "tf" or "W_" in str(type(model))
    bs = 16 if is_flat else batch
    acc: dict[str, list[torch.Tensor]] = {}
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.asarray(X[i : i + bs], dtype=np.float32)).to(device)
        mb = torch.from_numpy(mask[i : i + bs]).to(device) if mask is not None else None
        for k, v in model.embed_blocks(xb, mb, op).items():
            acc.setdefault(k, []).append(v.float().cpu())
    nb = {k: torch.cat(vs, dim=0) for k, vs in acc.items()}
    comp = compose({**nb, **ab_raw}, stats)
    return {k: v.cpu().numpy() for k, v in comp.items()}


@torch.no_grad()
def _project_mps(X_dev: torch.Tensor, itr_t: torch.Tensor, ite_t: torch.Tensor,
                 iva_t: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Standardize + low-rank PCA strictly on itr_t, using a single pre-uploaded tensor on MPS."""
    Xtr = X_dev.index_select(0, itr_t)
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, unbiased=False, keepdim=True)
    sd = torch.where(sd < 1e-12, torch.ones_like(sd), sd)
    Xtr = (Xtr - mu) / sd
    Xte = (X_dev.index_select(0, ite_t) - mu) / sd
    Xva = (X_dev.index_select(0, iva_t) - mu) / sd if iva_t is not None else None
    if Xtr.shape[1] > 384:
        k = min(256, Xtr.shape[0] - 1, Xtr.shape[1])
        torch.manual_seed(0)
        _, _, V = torch.pca_lowrank(Xtr, q=k, center=False, niter=2)
        Xtr = Xtr @ V
        Xte = Xte @ V
        if Xva is not None:
            Xva = Xva @ V
    return Xtr.cpu().numpy(), (Xva.cpu().numpy() if Xva is not None else None), Xte.cpu().numpy()


def _fit_fixed_probe(F: np.ndarray, y: np.ndarray, pid: np.ndarray, split: np.ndarray,
                     binary: bool, device: torch.device, Cs=(1e-3, 1e-2, 1e-1, 1.0)) -> tuple[np.ndarray, float]:
    tr_i = np.nonzero(split == "train")[0]
    va_i = np.nonzero(split == "val")[0]
    te_i = np.nonzero(split == "test")[0]
    X_dev = torch.nan_to_num(torch.from_numpy(np.asarray(F, dtype=np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(device)
    t_tr = torch.from_numpy(tr_i).to(device)
    t_te = torch.from_numpy(te_i).to(device)

    best_s, best_C = -1e9, Cs[0]
    if len(va_i) > 0 and len(np.unique(y[va_i])) >= 2:
        t_va = torch.from_numpy(va_i).to(device)
        Atr, Ava, _ = _project_mps(X_dev, t_tr, t_te, t_va)
        for C in Cs:
            pr = LogisticRegression(C=C, max_iter=300, tol=1e-3, class_weight="balanced").fit(Atr, y[tr_i]).predict_proba(Ava)
            sc = roc_auc_score(y[va_i], pr[:, 1]) if binary else balanced_accuracy_score(y[va_i], pr.argmax(1))
            if sc > best_s:
                best_s, best_C = sc, C
        full_i = np.concatenate([tr_i, va_i])
        Afull, _, Ate = _project_mps(X_dev, torch.from_numpy(full_i).to(device), t_te)
        probs = LogisticRegression(C=best_C, max_iter=300, tol=1e-3, class_weight="balanced").fit(Afull, y[full_i]).predict_proba(Ate)
    else:
        n_sp = min(3, len(np.unique(pid[tr_i])))
        folds = []
        for jtr, jva in GroupKFold(n_sp).split(tr_i, y[tr_i], pid[tr_i]):
            if len(np.unique(y[tr_i[jtr]])) < 2 or len(np.unique(y[tr_i[jva]])) < 2:
                continue
            A_jtr, _, A_jva = _project_mps(X_dev, torch.from_numpy(tr_i[jtr]).to(device), torch.from_numpy(tr_i[jva]).to(device))
            folds.append((A_jtr, y[tr_i[jtr]], A_jva, y[tr_i[jva]]))
        for C in Cs:
            sc = []
            for A_jtr, y_jtr, A_jva, y_jva in folds:
                pr = LogisticRegression(C=C, max_iter=300, tol=1e-3, class_weight="balanced").fit(A_jtr, y_jtr).predict_proba(A_jva)
                sc.append(roc_auc_score(y_jva, pr[:, 1]) if binary else balanced_accuracy_score(y_jva, pr.argmax(1)))
            if sc and float(np.mean(sc)) > best_s:
                best_s, best_C = float(np.mean(sc)), C
        Atr, _, Ate = _project_mps(X_dev, t_tr, t_te)
        probs = LogisticRegression(C=best_C, max_iter=300, tol=1e-3, class_weight="balanced").fit(Atr, y[tr_i]).predict_proba(Ate)
    del X_dev
    return probs, best_C


def eval_cv_matched_mps(F: np.ndarray, td: dict, binary: bool, device: torch.device) -> dict:
    y, pid = td["y"], td["pid"]
    n_grp = len(np.unique(pid))
    n_folds = n_grp if n_grp <= 15 else min(5, n_grp)
    oof = np.zeros((len(y), td["n_classes"]), dtype=np.float64)
    splits = list(GroupKFold(n_folds).split(F, y, pid))
    Cs = (1e-3, 1e-2, 1e-1, 1.0)

    # Single upload to MPS for ALL outer & inner folds!
    X_dev = torch.nan_to_num(torch.from_numpy(np.asarray(F, dtype=np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(device)
    fold_jobs = []
    for itr, ite in splits:
        n_sp = min(3, len(np.unique(pid[itr])))
        inner_data = []
        for jtr, jva in GroupKFold(n_sp).split(itr, y[itr], pid[itr]):
            if len(np.unique(y[itr[jtr]])) < 2 or len(np.unique(y[itr[jva]])) < 2:
                continue
            A_jtr, _, A_jva = _project_mps(X_dev, torch.from_numpy(itr[jtr]).to(device), torch.from_numpy(itr[jva]).to(device))
            inner_data.append((A_jtr, y[itr[jtr]], A_jva, y[itr[jva]]))
        A_otr, _, A_ote = _project_mps(X_dev, torch.from_numpy(itr).to(device), torch.from_numpy(ite).to(device))
        fold_jobs.append((ite, inner_data, A_otr, y[itr], A_ote))
    del X_dev
    if device.type == "mps":
        torch.mps.empty_cache()

    def _solve(job):
        ite, inner_data, A_otr, y_otr, A_ote = job
        best_s, best_C = -1e9, Cs[0]
        for C in Cs:
            sc = []
            for A_jtr, y_jtr, A_jva, y_jva in inner_data:
                pr = LogisticRegression(C=C, max_iter=200, tol=1e-3, class_weight="balanced").fit(A_jtr, y_jtr).predict_proba(A_jva)
                sc.append(roc_auc_score(y_jva, pr[:, 1]) if binary else balanced_accuracy_score(y_jva, pr.argmax(1)))
            if sc and float(np.mean(sc)) > best_s:
                best_s, best_C = float(np.mean(sc)), C
        pf = LogisticRegression(C=best_C, max_iter=200, tol=1e-3, class_weight="balanced").fit(A_otr, y_otr).predict_proba(A_ote)
        return ite, pf

    with ThreadPoolExecutor(max_workers=min(6, len(fold_jobs))) as ex:
        for ite, pf in ex.map(_solve, fold_jobs):
            oof[ite] = pf

    m = _score_predictions(y, oof, binary)
    m["n_folds"] = int(n_folds)
    m["n_participants"] = int(n_grp)
    per_pat = {}
    for p_id in sorted(np.unique(pid)):
        pm = pid == p_id
        if len(np.unique(y[pm])) >= 2:
            sm = _score_predictions(y[pm], oof[pm], binary)
            per_pat[str(p_id)] = sm["auroc"] if binary else sm["bacc"]
    m["per_patient"] = per_pat
    if per_pat:
        vals = list(per_pat.values())
        m["macro_mean"] = float(np.mean(vals))
        m["macro_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return m


def score_analytic(device: torch.device, tds: dict, bg_raw: dict):
    print("\n=== [1/3] Computing calibrated analytic_v3.json ===", flush=True)
    tasks10 = list(tds.keys())
    PREDS_DIR.mkdir(parents=True,exist_ok=True)
    # Run fast models first; skip re-running analytic_v3.json if already saved
    if not (ROOT / "results/benchmarks_v2/analytic_v3.json").exists():
        _, ref_stats = load_model(str(ROOT / "results/runs_v2/v2_ms_chiku_l_muon_w1600k_r0/embed.pt"), torch.device("cpu"))
        ana_res = {}
        for t in tasks10:
            td = tds[t]
            F_a = compose(bg_raw[t], ref_stats)["analytic"].numpy()
            y, pid, split, binary, rec = td["y"], td["pid"], td["split"], td["binary"], td["rec"]
            te = split == "test"
            probs, C = _fit_fixed_probe(F_a, y, pid, split, binary, device)
            m = _score_predictions(y[te], probs, binary, rec=rec[te] if rec is not None else None)
            m["C"] = C
            ana_res[t] = m
            psink = {"analytic__probs": probs.astype(np.float32), "analytic__y": y[te], "analytic__pid": pid[te]}
            if rec is not None:
                psink["analytic__rec"] = rec[te]
            np.savez_compressed(PREDS_DIR / f"analytic__{t}.npz", **psink)
        (ROOT / "results/benchmarks_v2/analytic_v3.json").write_text(json.dumps(ana_res, indent=2))
        print(f"  Calibrated analytic_v3.json: TUAB={ana_res['tuab']['auroc_rec']:.2f}, TUSZ={ana_res['tusz']['auroc']:.2f}, Sleep={ana_res['sleepedf']['bacc']:.2f}", flush=True)
    else:
        print("  analytic_v3.json already present, skipping.", flush=True)



def run_matched_smalln_cv(device: torch.device, tds: dict, bg_raw: dict):
    print("\n=== [3/3] Running matched fast_inner=False small-N CV (6 cohorts, single-upload MPS) ===", flush=True)
    small_tasks = ["siena", "tusl", "bcic2a", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]
    families = [
        ("Chiku-Multi L (Dual, Muon, 1.6M)", [f"v2_ms_chiku_l_muon_w1600k_r{s}" for s in (0, 1, 2)]),
        ("Chiku-Multi M (Dual, Muon, 1.6M)", [f"v2_ms_chiku_m_muon_w1600k_r{s}" for s in (0, 1, 2)]),
        ("Chiku-Multi S (Dual, Muon, 1.6M)", [f"v2_ms_chiku_s_muon_w1600k_r{s}" for s in (0, 1, 2)]),
        ("Chiku-TUH M (Dual, Muon, 800k)", [f"v2_tuh_dual_m_muon_w800k_r{s}" for s in (0, 1, 2)]),
        ("Chiku-Distill S (5 sd)", [f"v2_msd4_distill_s_w400k_r{s}" for s in range(5)]),
        ("Chiku-Distill t3 (5 sd)", [f"v2_msd4_distill_t3_w400k_r{s}" for s in range(5)]),
        ("Chiku-Distill t2 (5 sd)", [f"v2_msd4_distill_t2_w400k_r{s}" for s in range(5)]),
        ("Flat-Wave M (Rand-MSE, Muon, 1.6M)", [f"v2_ms_W_m_muon_w1600k_r{s}" for s in (0, 1, 2)]),
    ]
    out_path = ROOT / "results/benchmarks_v2/cv_smalln_matched_v3.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}, "families": {}}

    for flbl, runs in families:
        for rname in runs:
            if rname in res["runs"] and all(t in res["runs"][rname] and "chiku_peak" in res["runs"][rname][t] for t in small_tasks):
                continue
            t0 = time.time()
            model, stats = load_model(str(ROOT / "results/runs_v2" / rname / "embed.pt"), device)
            res["runs"].setdefault(rname, {})
            for t in small_tasks:
                if t in res["runs"][rname] and "chiku_peak" in res["runs"][rname][t]:
                    continue
                td = tds[t]
                bs_use = 16 if "_W_" in rname else 64
                E = extract_all_readouts(model, stats, td, device, bg_raw[t], batch=bs_use)
                res["runs"][rname][t] = {"chiku_peak": eval_cv_matched_mps(E["chiku_peak"], td, td["binary"], device)}
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
            print(
                f"  {rname:34s} | Siena={res['runs'][rname]['siena']['chiku_peak']['auroc']:.2f} "
                f"TUSL={res['runs'][rname]['tusl']['chiku_peak']['bacc']:.2f} "
                f"BCI={res['runs'][rname]['bcic2a']['chiku_peak']['bacc']:.2f} "
                f"P3={res['runs'][rname]['erpcore_p3']['chiku_peak']['auroc']:.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            out_path.write_text(json.dumps(res, indent=2))

        fam_agg = {}
        for t in small_tasks:
            mk = "auroc" if tds[t]["binary"] else "bacc"
            vals = [res["runs"][r][t]["chiku_peak"][mk] for r in runs]
            macs = [res["runs"][r][t]["chiku_peak"]["macro_mean"] for r in runs if "macro_mean" in res["runs"][r][t]["chiku_peak"]]
            fam_agg[t] = {
                "pooled_mean": float(np.mean(vals)),
                "pooled_se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                "macro_mean": float(np.mean(macs)) if macs else None,
                "n_participants": res["runs"][runs[0]][t]["chiku_peak"]["n_participants"],
            }
        res["families"][flbl] = fam_agg
        out_path.write_text(json.dumps(res, indent=2))
    print("Saved -> cv_smalln_matched_v3.json", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running matched CV on {device}...", flush=True)
    tasks10 = ["tuab", "tusz", "siena", "tusl", "bcic2a", "physiomi", "sleepedf",
               "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]
    t0 = time.time()
    tds = {t: load_any_task(t) for t in tasks10}
    bg_raw = {t: precompute_analytic_raw(tds[t]) for t in tasks10}
    print(f"Precomputed Background analytic blocks for all 10 tasks in {time.time()-t0:.1f}s", flush=True)
    score_analytic(device, tds, bg_raw)
    run_matched_smalln_cv(device, tds, bg_raw)
    print(f"\nMatched CV complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
