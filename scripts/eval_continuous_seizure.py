"""Retrospective out-of-fold seizure scoring on continuous Siena recordings."""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import sys
import time
from math import gcd

import mne
import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

mne.set_log_level("ERROR")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from chiku.physics import CH19, FieldOperator, canonical  # noqa: E402
from eval_benchmarks import _fit_probe, extract_embeddings, load_model, precompute_bg  # noqa: E402
from prep_benchmarks import _parse_siena_seizures  # noqa: E402

SIENA_ROOT = "inputs/siena"


def _cond200(x: np.ndarray, fs: float, notch: float = 50.0) -> np.ndarray:
    sos = butter(4, [0.5, 45.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if fs > 125.0:
        b, a = iirnotch(notch, 30.0, fs)
        x = filtfilt(b, a, x, axis=-1)
    fs_i = int(round(fs))
    if fs_i != 200:
        g = gcd(200, fs_i)
        x = resample_poly(x, 200 // g, fs_i // g, axis=-1)
    return x.astype(np.float32, copy=False)


def build_continuous_bank(dataset: str, cache_path: str) -> dict:
    """Keep all available Siena recordings."""
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        return {k: z[k] for k in z.files}

    X, y, pid, rec_id, win_t0 = [], [], [], [], []
    events_meta = []  # (rec_key, pid, start_s, end_s)
    rec_durs = {}     # rec_key -> (pid, dur_s)

    if dataset == "siena":
        chans = list(CH19)
        for pdir in sorted(glob.glob(os.path.join(SIENA_ROOT, "PN*"))):
            pat = os.path.basename(pdir)
            txts = glob.glob(os.path.join(pdir, "Seizures-list-*.txt"))
            smap = _parse_siena_seizures(txts[0], pdir) if txts else {}
            for edf in sorted(glob.glob(os.path.join(pdir, "*.edf"))):
                bn = os.path.basename(edf)
                spans = smap.get(bn, [])
                raw = mne.io.read_raw_edf(edf, preload=True)
                fs = float(raw.info["sfreq"])
                cmap = {}
                for i, nm in enumerate(raw.ch_names):
                    c = canonical(nm)
                    if c in CH19 and c not in cmap:
                        cmap[c] = i
                if len(cmap) < 16:
                    raw.close()
                    continue
                data = raw.get_data() * 1e6
                raw.close()
                arr = np.zeros((19, data.shape[1]), dtype=np.float32)
                for k, c in enumerate(CH19):
                    if c in cmap:
                        arr[k] = data[cmap[c]]
                sig = _cond200(arr, fs, notch=50.0)
                n_w = sig.shape[1] // 2000
                rkey = f"{pat}/{bn}"
                rec_durs[rkey] = (pat, n_w * 10.0)
                for s0, s1 in spans:
                    events_meta.append((rkey, pat, float(s0), float(s1)))
                for w in range(n_w):
                    t0 = w * 10.0
                    t1 = t0 + 10.0
                    is_sz = int(any(max(t0, s0) < min(t1, s1) for s0, s1 in spans))
                    X.append(np.clip(sig[:, w * 2000:(w + 1) * 2000], -3000, 3000).astype(np.float16))
                    y.append(is_sz); pid.append(pat); rec_id.append(rkey); win_t0.append(t0)
            print(f"  [siena-cont] {pat}: total windows={len(X)}", flush=True)
    else:
        raise ValueError(dataset)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    payload = dict(
        X=np.stack(X), y=np.asarray(y, dtype=np.int64), pid=np.asarray(pid),
        rec_id=np.asarray(rec_id), win_t0=np.asarray(win_t0, dtype=np.float32),
        channels=np.asarray(chans),
        events_json=np.asarray(json.dumps(events_meta)),
        rec_durs_json=np.asarray(json.dumps(rec_durs)),
    )
    np.savez(cache_path, **payload)
    print(f"Saved continuous bank {cache_path}: X={payload['X'].shape} ({len(X)*10/3600:.1f} h), seizures={len(events_meta)}", flush=True)
    return payload


def score_continuous_events(probs: np.ndarray, y: np.ndarray, pid: np.ndarray, rec_id: np.ndarray,
                            win_t0: np.ndarray, events_meta: list, rec_durs: dict,
                            smooth_w: int = 3, refract_s: float = 60.0, tol_s: float = 30.0,
                            max_alarm_s: float = 180.0) -> dict:
    """Compute window AUROC/AUCPR and continuous event-level sensitivity vs FA/h curve."""
    p1 = probs[:, 1] if probs.ndim == 2 else probs
    win_auroc = float(roc_auc_score(y, p1) * 100.0)
    win_aucpr = float(average_precision_score(y, p1) * 100.0)

    # Group window probabilities by recording and apply 3-window (30 s) moving average
    by_rec = {}
    for rk in np.unique(rec_id):
        idx = np.nonzero(rec_id == rk)[0]
        order = np.argsort(win_t0[idx])
        idx = idx[order]
        p_rec = p1[idx]
        if smooth_w > 1 and len(p_rec) >= smooth_w:
            ker = np.ones(smooth_w) / smooth_w
            p_sm = np.convolve(p_rec, ker, mode="same")
        else:
            p_sm = p_rec
        by_rec[str(rk)] = (win_t0[idx], p_sm)

    ev_by_rec = {}
    for rk, p_id, s0, s1 in events_meta:
        ev_by_rec.setdefault(str(rk), []).append((float(s0), float(s1)))

    total_hours = sum(dur for _, dur in rec_durs.values()) / 3600.0
    total_events = len(events_meta)

    def _merge_alarms(above: np.ndarray) -> list[list[float]]:
        # Merge nearby detections within refract_s, capping single alarm spans at max_alarm_s
        # so an always-on low threshold cannot merge an entire multi-hour recording into 0 FA/h.
        alarms = []
        for t in above:
            t_f = float(t)
            if not alarms or (t_f - alarms[-1][1] > refract_s) or ((t_f + 10.0) - alarms[-1][0] > max_alarm_s):
                alarms.append([t_f, t_f + 10.0])
            else:
                alarms[-1][1] = t_f + 10.0
        return alarms

    # Sweep thresholds across observed probability quantiles (fine tail resolution for low FA/h)
    thrs = np.unique(np.concatenate([
        np.linspace(0.05, 0.99, 60),
        np.quantile(p1, np.linspace(0.50, 0.9999, 80)),
    ]))
    curve = []
    for thr in sorted(thrs):
        tp_ev = 0
        fa_cnt = 0
        n_fired = 0
        for rk, (ts, ps) in by_rec.items():
            spans = ev_by_rec.get(rk, [])
            above = ts[ps >= thr]
            n_fired += len(above)
            alarms = _merge_alarms(above)
            # Count detected seizure events
            for s0, s1 in spans:
                if any(max(a0, s0 - tol_s) <= min(a1, s1 + tol_s) for a0, a1 in alarms):
                    tp_ev += 1
            # Count false alarms (outside +/- 60s of any seizure)
            for a0, a1 in alarms:
                if not any(max(a0, s0 - 60.0) <= min(a1, s1 + 60.0) for s0, s1 in spans):
                    fa_cnt += 1
        sens = 100.0 * tp_ev / max(1, total_events)
        fah = fa_cnt / max(1e-6, total_hours)
        duty = n_fired / max(1, len(y))
        if duty <= 0.20:
            curve.append((float(thr), float(sens), float(fah)))
    if not curve:
        curve.append((1.0, 0.0, 0.0))

    def sens_at_fah(cap):
        ok = [s for _, s, f in curve if f <= cap]
        return max(ok) if ok else 0.0

    def fah_at_sens(target):
        ok = [f for _, s, f in curve if s >= target]
        return min(ok) if ok else float("inf")

    # Per-patient breakdown at the operating threshold achieving best sensitivity with <= 1.0 FA/h
    ok_1 = [(thr, s, f) for thr, s, f in curve if f <= 1.0]
    thr_1 = max(ok_1, key=lambda t: (t[1], -t[2]))[0] if ok_1 else float(curve[-1][0])
    per_pat = {}
    for p_u in sorted(set(pid.tolist())):
        p_hrs = sum(dur for _, (pp, dur) in rec_durs.items() if pp == p_u) / 3600.0
        p_ev, p_tp, p_fa = 0, 0, 0
        for rk, (ts, ps) in by_rec.items():
            if rec_durs[rk][0] != p_u:
                continue
            spans = ev_by_rec.get(rk, [])
            p_ev += len(spans)
            above = ts[ps >= thr_1]
            alarms = _merge_alarms(above)
            for s0, s1 in spans:
                if any(max(a0, s0 - tol_s) <= min(a1, s1 + tol_s) for a0, a1 in alarms):
                    p_tp += 1
            for a0, a1 in alarms:
                if not any(max(a0, s0 - 60.0) <= min(a1, s1 + 60.0) for s0, s1 in spans):
                    p_fa += 1
        per_pat[str(p_u)] = {
            "hours": round(p_hrs, 2),
            "events": int(p_ev),
            "tp": int(p_tp),
            "sens_pct": round(100.0 * p_tp / p_ev, 1) if p_ev > 0 else None,
            "fah": round(p_fa / max(1e-6, p_hrs), 2),
        }

    return {
        "total_hours": round(total_hours, 2),
        "total_events": int(total_events),
        "n_windows": int(len(y)),
        "n_pos_windows": int(y.sum()),
        "window_auroc": round(win_auroc, 3),
        "window_aucpr": round(win_aucpr, 3),
        "sens_at_0.5_fah": round(sens_at_fah(0.5), 2),
        "sens_at_1.0_fah": round(sens_at_fah(1.0), 2),
        "sens_at_2.0_fah": round(sens_at_fah(2.0), 2),
        "fah_at_80_sens": round(fah_at_sens(80.0), 3),
        "thr_at_1.0_fah": round(float(thr_1), 4),
        "per_patient_at_1.0_fah": per_pat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["siena"], required=True)
    ap.add_argument("--bank_cache", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--readouts", nargs="+", default=["global", "learned_peak", "chiku_peak", "global_peak_analytic"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = build_continuous_bank(a.dataset, a.bank_cache)
    X, y, pid = bank["X"], bank["y"], bank["pid"].astype(str)
    rec_id, win_t0 = bank["rec_id"].astype(str), bank["win_t0"]
    chans = [str(c) for c in bank["channels"].tolist()]
    events_meta = json.loads(str(bank["events_json"]))
    rec_durs = json.loads(str(bank["rec_durs_json"]))
    op = None if (len(chans) == 19 and chans == list(CH19)) else FieldOperator(chans)
    td = dict(X=X, y=y, pid=pid, mask=None, channels=chans, op=op, binary=True, n_classes=2)

    n_pats = len(np.unique(pid))
    n_folds = n_pats
    folds = list(GroupKFold(n_folds).split(np.zeros(len(y)), y, pid))

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t_bg = time.time()
    bg_pre = precompute_bg(td, dev, batch=256)
    print(f"  [bg_cache] {a.dataset} ({len(y)} windows) done in {time.time()-t_bg:.1f}s", flush=True)

    # Analytic baseline once
    if "analytic" not in res:
        _, ref_stats = load_model(a.ckpts[0], dev)
        E_a = extract_embeddings(None, ref_stats, td, dev, batch=256, bg_pre=bg_pre)["analytic"]
        oof = np.zeros((len(y), 2), dtype=np.float32)
        for itr, ite in folds:
            # Cap training negatives per fold for fast probe fitting while evaluating ALL continuous test windows
            pos_tr = itr[y[itr] == 1]
            neg_tr = itr[y[itr] == 0]
            rng = np.random.default_rng(0)
            if len(neg_tr) > max(4000, len(pos_tr) * 15):
                neg_tr = rng.choice(neg_tr, size=max(4000, len(pos_tr) * 15), replace=False)
            sub_tr = np.concatenate([pos_tr, neg_tr])
            p, _ = _fit_probe(E_a[sub_tr], y[sub_tr], pid[sub_tr], None, None, E_a[ite], True, device=dev)
            oof[ite] = p
        res["analytic"] = {"analytic": score_continuous_events(oof, y, pid, rec_id, win_t0, events_meta, rec_durs)}
        print(f"  analytic | {res['analytic']['analytic']}", flush=True)
        json.dump(res, open(a.out, "w"), indent=2)

    for ckpt in a.ckpts:
        name = os.path.basename(os.path.dirname(ckpt))
        if name in res and all(ro in res[name] for ro in a.readouts):
            print(f"  [skip done] {name}", flush=True)
            continue
        t0 = time.time()
        model, stats = load_model(ckpt, dev)
        E = extract_embeddings(model, stats, td, dev, batch=256, bg_pre=bg_pre, readouts=a.readouts)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res.setdefault(name, {})
        for ro in a.readouts:
            if ro not in E:
                continue
            F = E[ro]
            oof = np.zeros((len(y), 2), dtype=np.float32)
            for itr, ite in folds:
                pos_tr = itr[y[itr] == 1]
                neg_tr = itr[y[itr] == 0]
                rng = np.random.default_rng(0)
                if len(neg_tr) > max(4000, len(pos_tr) * 15):
                    neg_tr = rng.choice(neg_tr, size=max(4000, len(pos_tr) * 15), replace=False)
                sub_tr = np.concatenate([pos_tr, neg_tr])
                p, _ = _fit_probe(F[sub_tr], y[sub_tr], pid[sub_tr], None, None, F[ite], True, device=dev)
                oof[ite] = p
            res[name][ro] = score_continuous_events(oof, y, pid, rec_id, win_t0, events_meta, rec_durs)
            print(f"  {name:<30} {ro:<13} | {res[name][ro]}", flush=True)
        del E
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{name}] done in {time.time()-t0:.1f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
