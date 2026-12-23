"""Describe and label every 10-s block of the pretraining cache (chiku.curate), and check the labels against the
annotations that ship with the TUH sub-corpora. Runs where the cache lives.

    python scripts/curate_cache.py CACHE [--workers 20] [--validate] [--out results/curation]

Writes CACHE/curate.npz (read by chiku.data for curated arms) and a copy plus a summary under --out:
  per block   every descriptor of chiku.curate.describe, vig (index into curate.VIG), art, p_ec
  per record  path, first (index of its first block), nb
--validate adds, for recordings that carry annotations:
  TUAR   artefact flags against annotated muscle, electrode, chewing and shivering artefact; the EO label and blink
         count against annotated eye movement
  TUSZ   event rate in seizure against seizure-free blocks of the same recordings
  TUEP   per-patient event rate, epilepsy against no-epilepsy patients (AUROC)
Nothing here uses the held-out evaluation patients, which the cache already excludes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from chiku import curate  # noqa: E402

WIN = 2000
_X = None


def _init(cache):
    global _X
    _X = np.memmap(f"{cache}/pre.f16", dtype=np.float16, mode="r").reshape(19, -1)


def _describe(job):
    off, nb, mask = job
    x = np.asarray(_X[:, off:off + nb * WIN], np.float32).reshape(19, nb, WIN).transpose(1, 0, 2)
    m = np.repeat(np.asarray(mask, bool)[None], nb, 0)
    return curate.describe(x, m)


def build(cache, workers):
    meta = json.load(open(f"{cache}/pre_index.json"))
    recs = meta["recs"]
    jobs = [(r["off"], len(r["good"]), r["mask"]) for r in recs]
    with Pool(workers, initializer=_init, initargs=(cache,)) as p:
        parts = []
        for i, d in enumerate(p.imap(_describe, jobs, chunksize=4)):
            parts.append(d)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    D = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    lab = curate.label(D)
    nb = np.array([len(r["good"]) for r in recs])
    first = np.concatenate([[0], np.cumsum(nb)[:-1]])
    out = dict(D, **lab, nb=nb, first=first, good=np.concatenate([np.asarray(r["good"], bool) for r in recs]),
               paths=np.array([r["path"] for r in recs]), thresh=json.dumps(curate.THRESH))
    np.savez_compressed(f"{cache}/curate.npz", **out)
    return out, recs


def summary(C):
    g = C["good"]
    s = {"blocks": int(len(g)), "good_blocks": int(g.sum()), "good_hours": float(g.sum() * 10 / 3600)}
    for i, v in enumerate(curate.VIG):
        sel = g & (C["vig"] == i)
        s[f"hours_{v}"] = float(sel.sum() * 10 / 3600)
        s[f"hours_{v}_clean"] = float((sel & ~C["art"]).sum() * 10 / 3600)
    s["hours_artefact"] = float((g & C["art"]).sum() * 10 / 3600)
    s["frac_good_with_event"] = float((C["ev_n"][g] > 0).mean())
    s["events_per_10s_good"] = float(C["ev_n"][g].mean())
    s["pdr_hz_EC_median"] = float(np.median(C["pdr_hz"][g & (C["vig"] == 1)])) if (g & (C["vig"] == 1)).any() else None
    return s


# ------------------------------------------------------------------------------------------------
def _read_csv(path):
    rows = []
    try:
        lines = [l for l in open(path) if l.strip() and not l.startswith("#")]
    except OSError:
        return rows
    for r in csv.DictReader(lines):
        try:
            rows.append((float(r["start_time"]), float(r["stop_time"]), r["label"].strip().lower()))
        except (KeyError, ValueError):
            continue
    return rows


def _block_hits(rows, start_s, nb, keys, min_s=2.0):
    """bool [nb]: the block overlaps an annotation whose label contains any of keys by at least min_s."""
    hit = np.zeros(nb, bool)
    for a, b, lab in rows:
        if not any(k in lab for k in keys):
            continue
        for k in range(nb):
            lo, hi = start_s + 10 * k, start_s + 10 * (k + 1)
            if min(hi, b) - max(lo, a) >= min_s:
                hit[k] = True
    return hit


def _rate(flag, truth):
    return {"n_annotated": int(truth.sum()), "n_clean": int((~truth).sum()),
            "flag_rate_annotated": float(flag[truth].mean()) if truth.any() else None,
            "flag_rate_unannotated": float(flag[~truth].mean()) if (~truth).any() else None}


def validate(C, recs):
    from sklearn.metrics import roc_auc_score
    res = {}
    first, nbs = C["first"], C["nb"]
    sl = lambda i: slice(first[i], first[i] + nbs[i])

    # TUAR
    acc = {k: ([], []) for k in ("musc", "elec", "chew", "shiv", "eyem")}
    for i, r in enumerate(recs):
        if r["src"] != "tuar":
            continue
        rows = _read_csv(r["path"][:-4] + ".csv")
        if not rows:
            continue
        g = C["good"][sl(i)]
        for k in acc:
            keys = (k, "elpp") if k == "elec" else (k,)
            t = _block_hits(rows, r["start_s"], nbs[i], keys)[g]
            if k == "eyem":
                f = (C["blink_n"][sl(i)][g] > 0) | (C["vig"][sl(i)][g] == curate.VIG.index("EO"))
            else:
                f = C["art"][sl(i)][g]
            acc[k][0].append(f)
            acc[k][1].append(t)
    res["tuar"] = {k: _rate(np.concatenate(f), np.concatenate(t)) for k, (f, t) in acc.items() if f}

    # TUSZ: seizure blocks
    ev, sz = [], []
    for i, r in enumerate(recs):
        if r["src"] != "tusz":
            continue
        p = r["path"][:-4] + ".csv_bi"
        if not os.path.exists(p):
            continue
        rows = _read_csv(p)
        g = C["good"][sl(i)]
        sz.append(_block_hits(rows, r["start_s"], nbs[i], ("seiz",), 5.0)[g])
        ev.append(C["ev_n"][sl(i)][g])
    if sz:
        ev, sz = np.concatenate(ev), np.concatenate(sz)
        res["tusz"] = {"n_seizure_blocks": int(sz.sum()), "events_seizure": float(ev[sz].mean()) if sz.any() else None,
                       "events_background": float(ev[~sz].mean()),
                       "auroc_ev_n": float(roc_auc_score(sz, ev)) if 0 < sz.sum() < len(sz) else None}

    # TUEP: per-patient event rate
    pat = {}
    for i, r in enumerate(recs):
        if r["src"] != "tuep":
            continue
        y = 1 if "/00_epilepsy/" in r["path"] else 0 if "/01_no_epilepsy/" in r["path"] else None
        if y is None:
            continue
        g = C["good"][sl(i)] & ~C["art"][sl(i)]
        if g.any():
            pat.setdefault(r["pid"], [y, []])[1].append(C["ev_n"][sl(i)][g])
    if pat:
        y = np.array([v[0] for v in pat.values()])
        m = np.array([np.concatenate(v[1]).mean() for v in pat.values()])
        res["tuep"] = {"n_patients": int(len(y)), "n_epilepsy": int(y.sum()),
                       "events_epilepsy": float(m[y == 1].mean()), "events_no_epilepsy": float(m[y == 0].mean()),
                       "auroc_patient_event_rate": float(roc_auc_score(y, m)) if 0 < y.sum() < len(y) else None}

    # TUEV: direct focal transient validation (spsw / gped / pled vs bckg / artf) when present in cache
    tuev_ev, tuev_lab, tuev_art = [], [], []
    for i, r in enumerate(recs):
        if r["src"] != "tuev":
            continue
        p = r["path"][:-4] + ".rec"
        if not os.path.exists(p):
            continue
        rows = []
        for line in open(p):
            parts = line.strip().split(",")
            if len(parts) >= 4:
                try:
                    rows.append((float(parts[1]), float(parts[2]), parts[3].strip().lower()))
                except ValueError:
                    continue
        if not rows:
            continue
        g = C["good"][sl(i)]
        tuev_lab.append(_block_hits(rows, r["start_s"], nbs[i], ("1", "2", "3", "spsw", "gped", "pled"), 0.2)[g])
        tuev_art.append(_block_hits(rows, r["start_s"], nbs[i], ("4", "5", "eyem", "artf"), 0.5)[g])
        tuev_ev.append(C["ev_n"][sl(i)][g])
    if tuev_lab:
        ev, lab, ar = map(np.concatenate, (tuev_ev, tuev_lab, tuev_art))
        res["tuev"] = {"n_event_blocks": int(lab.sum()), "n_art_blocks": int(ar.sum()),
                       "events_discharges": float(ev[lab].mean()) if lab.any() else None,
                       "events_artefact": float(ev[ar].mean()) if ar.any() else None,
                       "events_background": float(ev[~lab & ~ar].mean()) if (~lab & ~ar).any() else None,
                       "auroc_ev_vs_bg": float(roc_auc_score(lab[~ar], ev[~ar])) if 0 < lab[~ar].sum() < (~ar).sum() else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    C, recs = build(a.cache, a.workers)
    res = {"summary": summary(C), "thresh": curate.THRESH}
    print(json.dumps(res["summary"], indent=1), flush=True)
    if a.validate:
        res["validation"] = validate(C, recs)
        print(json.dumps(res["validation"], indent=1), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "curation_summary.json"), "w"), indent=1)
        import shutil
        shutil.copyfile(os.path.join(a.cache,"curate.npz"),os.path.join(a.out,"curate.npz"))
    print("CURATE_DONE", flush=True)


if __name__ == "__main__":
    main()
