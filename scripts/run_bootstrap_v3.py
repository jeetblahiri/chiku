#!/usr/bin/env python3
"""Harmonized 10,000-resample patient-cluster paired bootstrap (v3).

Method
  - Uses exact verified participant denominators from actual evaluated prediction arrays
    (TUAB n=253, pooled TUSZ n=95, official TUSZ eval n=43, Sleep-EDF n=15, PhysioMI n=21).
  - Resamples patients jointly across model A and model B with patient multiplicities
    (retaining all windows per drawn patient and distinguishing duplicate TUAB recordings).
  - Uses 10,000 resamples and exact add-one two-sided p-value:
      p = min(1, 2 * (min(k<=0, k>=0) + 1) / (B_valid + 1)), minimum resolvable p = 0.0002.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
PREDS_DIR = ROOT / "results/benchmarks_v2/preds"
OUT_PATH = ROOT / "results/benchmarks_v2/bootstrap_stats_v3.json"


def _fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s.astype(np.float64, copy=False), method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0) * 100.0)


def _fast_bacc(y: np.ndarray, yhat: np.ndarray, n_cls: int) -> float:
    total = 0.0
    n_present = 0
    for c in range(n_cls):
        m = (y == c)
        cnt = int(m.sum())
        if cnt > 0:
            total += float((yhat[m] == c).sum()) / cnt
            n_present += 1
    return (total / n_present * 100.0) if n_present else float("nan")


def _load_pred(prefix: str, ro: str, task: str, subset_mask: np.ndarray | None):
    p = PREDS_DIR / f"{prefix}__{task}.npz"
    z = np.load(p, allow_pickle=False)
    y = z[f"{ro}__y"]
    pid = z[f"{ro}__pid"].astype(str)
    rec = z[f"{ro}__rec"].astype(str) if f"{ro}__rec" in z.files else None
    pr = z[f"{ro}__probs"]
    if subset_mask is not None:
        y = y[subset_mask]
        pid = pid[subset_mask]
        pr = pr[subset_mask]
        if rec is not None:
            rec = rec[subset_mask]
    return y, pid, rec, pr


def _precompute_tuab_records(y: np.ndarray, pid: np.ndarray, rec: np.ndarray, pr_list: list[np.ndarray]):
    """Aggregate window probabilities to recording level once; each patient maps to recording indices."""
    urec, inv = np.unique(rec, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    yr = (np.bincount(inv, weights=y.astype(np.float64)) / cnt >= 0.5).astype(np.int64)
    # Map each unique recording to its patient ID (each recording belongs to exactly one patient)
    first_idx = np.zeros(len(urec), dtype=np.int64)
    for i in range(len(inv) - 1, -1, -1):
        first_idx[inv[i]] = i
    rec_pid = pid[first_idx]
    prs_r = [np.bincount(inv, weights=p[:, 1].astype(np.float64)) / cnt for p in pr_list]
    return yr, rec_pid, prs_r


def boot_pair(prefixes_a, ro_a, prefixes_b, ro_b, task, subset_mask=None, n_boot=10000, seed=42):
    pr_as, pr_bs = [], []
    y = pid = rec = None
    for pb in prefixes_b:
        y0, p0, r0, pr = _load_pred(pb, ro_b, task, subset_mask)
        if y is None:
            y, pid, rec = y0, p0, r0
        pr_bs.append(pr)
    for pa in prefixes_a:
        ya, pida, reca, pr = _load_pred(pa, ro_a, task, subset_mask)
        if not (np.array_equal(y,ya) and np.array_equal(pid,pida) and np.array_equal(rec,reca)):
            raise ValueError(f"Prediction alignment failed for {pa}, {task}")
        pr_as.append(pr)

    n_windows = int(len(y))
    is_tuab = (task == "tuab" and rec is not None)
    is_binary = (task in ("tuab", "tusz"))

    if is_tuab:
        # Exact recording-level AUROC: drawing patient p with multiplicity m adds m independent copies
        # of p's recordings, identical to prefixing recording IDs by draw index k!
        yr, rec_pid, all_r = _precompute_tuab_records(y, pid, rec, pr_as + pr_bs)
        sa_list = all_r[: len(pr_as)]
        sb_list = all_r[len(pr_as) :]
        sa = float(np.mean([_fast_auroc(yr, s) for s in sa_list]))
        sb = float(np.mean([_fast_auroc(yr, s) for s in sb_list]))
        pats = np.unique(rec_pid)
        pat_idx = [np.nonzero(rec_pid == p)[0] for p in pats]
        n_pats = len(pats)
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_boot, dtype=np.float64)
        valid = 0
        for _ in range(n_boot):
            draw = rng.integers(0, n_pats, size=n_pats)
            idx = np.concatenate([pat_idx[j] for j in draw])
            yb = yr[idx]
            ma = sum(_fast_auroc(yb, s[idx]) for s in sa_list) / len(sa_list)
            mb = sum(_fast_auroc(yb, s[idx]) for s in sb_list) / len(sb_list)
            if np.isfinite(ma) and np.isfinite(mb):
                diffs[valid] = ma - mb
                valid += 1
    elif is_binary:
        sa_list = [p[:, 1].astype(np.float64) for p in pr_as]
        sb_list = [p[:, 1].astype(np.float64) for p in pr_bs]
        y_int = y.astype(np.int64)
        sa = float(np.mean([_fast_auroc(y_int, s) for s in sa_list]))
        sb = float(np.mean([_fast_auroc(y_int, s) for s in sb_list]))
        pats = np.unique(pid)
        pat_idx = [np.nonzero(pid == p)[0] for p in pats]
        n_pats = len(pats)
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_boot, dtype=np.float64)
        valid = 0
        for _ in range(n_boot):
            draw = rng.integers(0, n_pats, size=n_pats)
            idx = np.concatenate([pat_idx[j] for j in draw])
            yb = y_int[idx]
            ma = sum(_fast_auroc(yb, s[idx]) for s in sa_list) / len(sa_list)
            mb = sum(_fast_auroc(yb, s[idx]) for s in sb_list) / len(sb_list)
            if np.isfinite(ma) and np.isfinite(mb):
                diffs[valid] = ma - mb
                valid += 1
    else:
        n_cls = pr_as[0].shape[1]
        ya_list = [p.argmax(1).astype(np.int64) for p in pr_as]
        yb_list = [p.argmax(1).astype(np.int64) for p in pr_bs]
        y_int = y.astype(np.int64)
        sa = float(np.mean([_fast_bacc(y_int, yh, n_cls) for yh in ya_list]))
        sb = float(np.mean([_fast_bacc(y_int, yh, n_cls) for yh in yb_list]))
        pats = np.unique(pid)
        n_pats = len(pats)
        # Precompute per-patient class totals and correct counts -> O(n_pats * n_cls) per resample!
        pat_tot = np.zeros((n_pats, n_cls), dtype=np.int64)
        pat_hit_a = np.zeros((len(ya_list), n_pats, n_cls), dtype=np.int64)
        pat_hit_b = np.zeros((len(yb_list), n_pats, n_cls), dtype=np.int64)
        for j, p in enumerate(pats):
            idx = np.nonzero(pid == p)[0]
            yj = y_int[idx]
            for c in range(n_cls):
                m = (yj == c)
                pat_tot[j, c] = int(m.sum())
                if pat_tot[j, c] > 0:
                    for k, yh in enumerate(ya_list):
                        pat_hit_a[k, j, c] = int((yh[idx][m] == c).sum())
                    for k, yh in enumerate(yb_list):
                        pat_hit_b[k, j, c] = int((yh[idx][m] == c).sum())
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_pats, size=(n_boot, n_pats))
        # Count patient multiplicities per bootstrap draw: shape (n_boot, n_pats)
        mult = np.zeros((n_boot, n_pats), dtype=np.float64)
        np.add.at(mult, (np.arange(n_boot)[:, None], draws), 1.0)
        tot_b = mult @ pat_tot.astype(np.float64)  # (n_boot, n_cls)
        present = tot_b > 0
        denom = np.where(present, tot_b, 1.0)
        n_pres = present.sum(axis=1)
        ma_sum = np.zeros(n_boot, dtype=np.float64)
        for k in range(len(ya_list)):
            hit = mult @ pat_hit_a[k].astype(np.float64)
            ma_sum += (np.where(present, hit / denom, 0.0).sum(axis=1) / np.maximum(n_pres, 1)) * 100.0
        mb_sum = np.zeros(n_boot, dtype=np.float64)
        for k in range(len(yb_list)):
            hit = mult @ pat_hit_b[k].astype(np.float64)
            mb_sum += (np.where(present, hit / denom, 0.0).sum(axis=1) / np.maximum(n_pres, 1)) * 100.0
        diffs = (ma_sum / len(ya_list)) - (mb_sum / len(yb_list))
        valid = int(np.isfinite(diffs).sum())
        diffs = diffs[np.isfinite(diffs)]

    diffs = diffs[:valid]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_add1 = min(1.0, 2.0 * (min(int(np.sum(diffs <= 0.0)), int(np.sum(diffs >= 0.0))) + 1.0) / (valid + 1.0))
    return {
        "n_seeds_a": len(prefixes_a),
        "n_seeds_b": len(prefixes_b),
        "n_test_patients": int(n_pats),
        "n_test_windows": n_windows,
        "n_boot_valid": int(valid),
        "score_a": round(sa, 3),
        "score_b": round(sb, 3),
        "diff": round(sa - sb, 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "boot_se": round(float(diffs.std(ddof=1)), 3),
        "p_add1_two_sided": round(float(p_add1), 5),
    }


def _run_one(item):
    cname, pa, roa, pb, rob, tusz_eval_mask = item
    res = {}
    bits = []
    for tkey, smask in [
        ("tuab", None),
        ("tusz", None),
        ("tusz_eval", tusz_eval_mask),
        ("sleepedf", None),
        ("physiomi", None),
    ]:
        tname = "tusz" if tkey == "tusz_eval" else tkey
        r = boot_pair(pa, roa, pb, rob, tname, subset_mask=smask, n_boot=10000, seed=42)
        res[tkey] = r
        bits.append(f"{tkey}(n={r['n_test_patients']}):{r['diff']:+.2f}[{r['ci95'][0]:+.1f},{r['ci95'][1]:+.1f}]p={r['p_add1_two_sided']:.4f}")
    return cname, res, bits


def main():
    t0 = time.time()
    tusz_meta = np.load(ROOT / "work/cache/tusz_meta.npz")
    tusz_split_raw = np.asarray(tusz_meta["split"]).astype(str)
    tusz_eval_mask = tusz_split_raw[tusz_split_raw != "train"] == "eval"

    chiku_l = [f"v2_ms_chiku_l_muon_w1600k_r{s}" for s in (0, 1, 2)]
    chiku_m = [f"v2_ms_chiku_m_muon_w1600k_r{s}" for s in (0, 1, 2)]
    tuh_m = [f"v2_tuh_dual_m_muon_w800k_r{s}" for s in (0, 1, 2)]

    comparisons = [
        ("chiku_ms_l_vs_pratibha2_peakA", chiku_l, "chiku_peak", ["ext_pratibha2"], "peak_analytic"),
        ("chiku_ms_l_vs_pratibha2_global_peakA", chiku_l, "global_peak_analytic", ["ext_pratibha2"], "peak_analytic"),
        ("chiku_ms_l_vs_pratibha2_neural_peak", chiku_l, "learned_peak", ["ext_pratibha2"], "peak"),
        ("chiku_ms_l_vs_pratibha2_global", chiku_l, "global", ["ext_pratibha2"], "global"),
        ("chiku_ms_l_vs_axon_peakA", chiku_l, "chiku_peak", ["ext_axon"], "peak_analytic"),
        ("chiku_ms_l_vs_ubm_peakA", chiku_l, "chiku_peak", ["ext_ubm"], "peak_analytic"),
        ("chiku_ms_l_vs_reve_peakA", chiku_l, "chiku_peak", ["ext_reve"], "peak_analytic"),
        ("chiku_ms_l_vs_cbramod_peakA", chiku_l, "chiku_peak", ["ext_cbramod"], "peak_analytic"),
        ("chiku_ms_l_vs_luna_peakA", chiku_l, "chiku_peak", ["ext_luna"], "peak_analytic"),
        ("chiku_ms_l_vs_analytic", chiku_l, "chiku_peak", ["analytic"], "analytic"),
        ("chiku_ms_l_vs_riemann", chiku_l, "chiku_peak", ["riemann"], "riemann"),
        ("chiku_ms_l_vs_eegnet_ens", chiku_l, "chiku_peak", ["eegnet"], "eegnet"),
        ("chiku_tuh_dual_m_vs_pratibha2_peakA", tuh_m, "chiku_peak", ["ext_pratibha2"], "peak_analytic"),
        ("chiku_ms_m_vs_W_m_muon_s0", chiku_m, "chiku_peak", ["v2_ms_W_m_muon_w1600k_r0"], "chiku_peak"),
    ]

    out = {
        "n_boot": 10000,
        "p_method": "add-one two-sided 2*(min(k<=0,k>=0)+1)/(B_valid+1); floor=0.0002",
        "comparisons": {},
    }
    work = [(c, pa, roa, pb, rob, tusz_eval_mask) for (c, pa, roa, pb, rob) in comparisons]
    n_workers = min(4, len(work), max(1, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for cname, res, bits in ex.map(_run_one, work):
            out["comparisons"][cname] = res
            print(f"  {cname:40s} | " + " | ".join(bits), flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
