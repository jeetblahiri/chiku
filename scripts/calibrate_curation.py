"""Fit the eyes-closed / eyes-open model of chiku.curate once, on labelled resting EEG, and test it at a second site.

  fit   LEMON, the first half of its subjects in sorted order: 10-s blocks from the eyes-closed and eyes-open
        recordings (blocks that straddle a 60-s block edge are skipped)
  test  LEMON, the second half of its subjects; EEGMMIDB runs 1 (eyes open) and 2 (eyes closed), 20 subjects
        (a different amplifier, montage and population)

Both are filtered 0.5-45 Hz like the TUH cache. Writes chiku/curate_calib.json and results/curation/calibration.json.

    python scripts/calibrate_curation.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from chiku import curate  # noqa: E402

DATA = os.path.expanduser("~/eeg_data")
WIN = 2000


def filt(x):
    return sosfiltfilt(butter(4, [0.5, 45.0], btype="band", fs=200, output="sos"), x, axis=-1).astype(np.float32)


def blocks(x, edges=None):
    x = filt(x)
    n = x.shape[1] // WIN
    out = []
    cuts = [] if edges is None else (np.asarray(edges) * 200).astype(int)
    for b in range(n):
        a, e = b * WIN, (b + 1) * WIN
        if any(a < c < e for c in cuts):
            continue
        out.append(x[:, a:e])
    return np.stack(out) if out else np.zeros((0, 19, WIN), np.float32)


def lemon():
    z = np.load(f"{DATA}/study2/lemon_200hz.npz", allow_pickle=True)
    subs = sorted({k.split("|")[0] for k in z.files if k.startswith("sub")})
    out = {}
    for s in subs:
        if f"{s}|EC" not in z.files or f"{s}|EO" not in z.files:
            continue
        out[s] = {c: blocks(z[f"{s}|{c}"], z[f"{s}|{c}|edges"] if f"{s}|{c}|edges" in z.files else None)
                  for c in ("EC", "EO")}
    return out


def mmi():
    z = np.load(f"{DATA}/eegmmidb_eoec_200hz.npz")
    return {k: {"EO": blocks(z[k][0]), "EC": blocks(z[k][1])} for k in z.files}


def table(subjects):
    D, y, g = [], [], []
    for s, v in subjects.items():
        for c, lab in (("EC", 1), ("EO", 0)):
            if len(v[c]):
                d = curate.describe(v[c])
                D.append(d)
                y += [lab] * len(v[c])
                g += [s] * len(v[c])
    keys = D[0].keys()
    return {k: np.concatenate([d[k] for d in D]) for k in keys}, np.asarray(y), np.asarray(g)


def auc(p, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def report(name, d, y, calib):
    p = curate.p_eyes_closed(d, calib)
    lab = curate.label(d, calib)
    vig = np.asarray(curate.VIG)[lab["vig"]]
    out = {"n_blocks": int(len(y)), "auc": auc(p, y), "acc_0.5": float(((p > 0.5) == y).mean())}
    for cond, yy in (("EC", 1), ("EO", 0)):
        sel = y == yy
        out[f"true_{cond}"] = {v: float((vig[sel] == v).mean()) for v in curate.VIG}
        out[f"true_{cond}"]["artefact"] = float(lab["art"][sel].mean())
    called = vig == "EC"
    out["EC_precision"] = float(y[called].mean()) if called.any() else float("nan")
    called = vig == "EO"
    out["EO_precision"] = float(1 - y[called].mean()) if called.any() else float("nan")
    print(f"{name:12s} blocks {len(y):5d}  AUC {out['auc']:.3f}  acc {out['acc_0.5']:.3f}  "
          f"EC called {out['true_EC']['EC']:.2f} of true EC (precision {out['EC_precision']:.3f}); "
          f"EO called {out['true_EO']['EO']:.2f} of true EO (precision {out['EO_precision']:.3f})")
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    L = lemon()
    subs = sorted(L)
    fit_s, test_s = subs[: len(subs) // 2], subs[len(subs) // 2:]
    dF, yF, _ = table({s: L[s] for s in fit_s})
    F = curate.feature_matrix(dF)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((F - mu) / sd, yF)
    calib = {"features": list(curate.FEATURES), "mu": mu.tolist(), "sd": sd.tolist(),
             "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
             "fit": f"LEMON, {len(fit_s)} subjects ({fit_s[0]}..{fit_s[-1]}), {len(yF)} blocks"}
    json.dump(calib, open(os.path.join(HERE, "chiku", "curate_calib.json"), "w"), indent=1)
    res = {"calib": calib, "coef_by_feature": dict(zip(curate.FEATURES, np.round(clf.coef_[0], 3).tolist()))}
    res["lemon_fit"] = report("LEMON fit", dF, yF, calib)
    dT, yT, _ = table({s: L[s] for s in test_s})
    res["lemon_test"] = report("LEMON test", dT, yT, calib)
    dM, yM, _ = table(mmi())
    res["eegmmidb"] = report("EEGMMIDB", dM, yM, calib)
    for name, d, y in (("lemon_test", dT, yT), ("eegmmidb", dM, yM)):
        res[name]["descriptor_medians"] = {c: {k: float(np.median(v[y == lab])) for k, v in d.items()}
                                           for c, lab in (("EC", 1), ("EO", 0))}
    os.makedirs(os.path.join(HERE, "results", "curation"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "curation", "calibration.json"), "w"), indent=1)
    print("coefficients:", res["coef_by_feature"])


if __name__ == "__main__":
    main()
