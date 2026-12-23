"""Natural-window criteria: how a frozen embedding organises real,
unmanipulated EEG by the same three meanings, on patients that eta was NOT computed on.

Geometry (primary; same distance as eta: Euclidean in the model's own space, no training):
    R_vig     vepiset: within patient, same-state vs other-state IED-free windows (wake/sleep)
    R_rea     EEGMMIDB: within subject, same-condition vs other-condition windows (eyes open/closed)
    R_state   mean of R_vig and R_rea
    R_IED     vepiset: within patient and state, the patient's other IED windows vs its IED-free ones
    R_region  vepiset: IED windows of OTHER patients with the same expert region label
              (generalised / frontal / temporal / centro-parietal / occipital) vs a different one
Each R is P(a same-meaning window is nearer than a different-meaning one), averaged over anchors
within a patient, then over patients. Information (secondary): D_* = patient-grouped 5-fold
linear-probe AUROC of the same labels.
"""
from __future__ import annotations

import numpy as np

from . import abxbanks
from . import metrics as M


def _euc(a, B):
    return np.linalg.norm(B - a, axis=1)


def _cos(a, B):
    return 1.0 - B @ a / (np.linalg.norm(B, axis=1) * np.linalg.norm(a) + 1e-12)


def _prep(X, metric):
    X = np.asarray(X, np.float64)
    if metric == "euclid":
        return X, _euc
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8 * (X.std(0).max() + 1e-12))
    return Xs, (_cos if metric == "std_cosine" else _euc)


def _mw(dpos, dneg) -> float:
    d = dneg[None, :] - dpos[:, None]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def _mean(d: dict) -> float:
    return float(np.mean(list(d.values()))) if d else float("nan")


def half_patients(half: str) -> set[int]:
    A, B = abxbanks.halves()
    pids = {"A": A, "B": B, "AB": A + B}[half]
    return {abxbanks.patient_index(p) for p in pids}


def vepiset_criteria(X, meta, half: str, metric: str = "euclid", info: bool = True) -> dict:
    E, dist = _prep(X, metric)
    pat, lab, st, reg = (np.asarray(meta[k]) for k in ("subject", "label", "state", "region"))
    keep = np.isin(pat, list(half_patients(half)))
    vig, ied, region = {}, {}, {}
    for p in np.unique(pat[keep]):
        neg = np.nonzero((pat == p) & (lab == 0) & (st >= 0))[0]
        if min(np.sum(st[neg] == 0), np.sum(st[neg] == 1)) >= 2:
            vig[int(p)] = float(np.mean([_mw(dist(E[i], E[neg[(st[neg] == st[i]) & (neg != i)]]),
                                             dist(E[i], E[neg[st[neg] != st[i]]])) for i in neg]))
        vals = []
        for s in np.unique(st[(pat == p) & (st >= 0)]):
            cell = np.nonzero((pat == p) & (st == s))[0]
            pos, ng = cell[lab[cell] == 1], cell[lab[cell] == 0]
            if len(pos) >= 2 and len(ng) >= 2:
                vals += [_mw(dist(E[i], E[pos[pos != i]]), dist(E[i], E[ng])) for i in pos]
        if vals:
            ied[int(p)] = float(np.mean(vals))
    iw = np.nonzero(keep & (lab == 1) & (reg > 0))[0]
    for p in np.unique(pat[iw]):
        vals = []
        for i in iw[pat[iw] == p]:
            other = iw[pat[iw] != p]
            pos, ng = other[reg[other] == reg[i]], other[reg[other] != reg[i]]
            if len(pos) and len(ng):
                vals.append(_mw(dist(E[i], E[pos]), dist(E[i], E[ng])))
        if vals:
            region[int(p)] = float(np.mean(vals))
    out = {"R_vig": _mean(vig), "R_IED": _mean(ied), "R_region": _mean(region),
           "n_vig": len(vig), "n_IED": len(ied), "n_region": len(region),
           "per_patient": {"R_vig": vig, "R_IED": ied, "R_region": region}}
    if info:
        m = keep & (lab == 0) & (st >= 0)
        out["D_vig"] = M.probe_auroc(E[m], st[m], groups=pat[m])
        m = keep & (st >= 0)
        out["D_IED"] = M.probe_auroc(E[m], lab[m], groups=pat[m])
        m = keep & (lab == 1) & (reg > 0)
        out["D_region"] = M.probe_auroc(E[m], reg[m], groups=pat[m]) if len(np.unique(reg[m])) > 1 else float("nan")
    return out


def mmi_criteria(X, meta, half: str, metric: str = "euclid", info: bool = True) -> dict:
    E, dist = _prep(X, metric)
    sub, st = np.asarray(meta["subject"]), np.asarray(meta["state"])
    A, B = abxbanks.mmi_halves()
    keep_s = {"A": set(A), "B": set(B), "AB": set(A) | set(B)}[half]
    rea = {}
    for s in sorted(keep_s):
        idx = np.nonzero(sub == s)[0]
        if min(np.sum(st[idx] == 0), np.sum(st[idx] == 1)) < 2:
            continue
        rea[int(s)] = float(np.mean([_mw(dist(E[i], E[idx[(st[idx] == st[i]) & (idx != i)]]),
                                         dist(E[i], E[idx[st[idx] != st[i]]])) for i in idx]))
    out = {"R_rea": _mean(rea), "n_rea": len(rea), "per_subject": rea}
    if info:
        m = np.isin(sub, list(keep_s))
        out["D_rea"] = M.probe_auroc(E[m], st[m], groups=sub[m])
    return out


def criteria(enc: str, half: str, metric: str = "euclid", info: bool = True) -> dict | None:
    from . import embeddings
    nat, nm = embeddings.natural(enc) or (None, None), embeddings.natural_mmi(enc)
    if nat[0] is None or nm is None:
        return None
    out = vepiset_criteria(nat[0], nat[1], half, metric, info)
    out.update(mmi_criteria(nm[0], nm[1], half, metric, info))
    out["R_state"] = float(np.nanmean([out["R_vig"], out["R_rea"]]))
    if info:
        out["D_state"] = float(np.nanmean([out["D_vig"], out["D_rea"]]))
    return out
