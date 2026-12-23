"""Prepare ERP CORE benchmark banks (40 UC Davis subjects, 30 scalp EEG ch).

Builds three canonical natural-event tasks in `--out` (0.5-45 Hz bandpass + 60 Hz notch on continuous EEG,
resampled to 200 Hz, 2.0 s = 400 samples per trial, EOG channels excluded, participant-disjoint splits after available-trial filtering):
  1. erpcore_p3.npz    Active visual oddball (target vs standard; natural P300 transient presence)
  2. erpcore_lrp.npz   Flanker response-locked (left vs right hand response; natural motor lateralization)
  3. erpcore_n2pc.npz  Visual search target side (left vs right hemifield; natural posterior lateralization)

Usage:
    python scripts/prep_biomed_v2.py --out results/bench_cache_v2 --workers 12
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import mne
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

mne.set_log_level("ERROR")

ERPCORE_ROOT = "inputs/erpcore/osfstorage/ERP_CORE_BIDS_Raw_Files"
FS_OUT = 200
WIN = 400  # 2.0 s @ 200 Hz (compatible with FieldTokens patch=50 and Background seg=400)

EEG30 = [
    "Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
    "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2",
]


def _condition_200(x: np.ndarray, fs: float) -> np.ndarray:
    """0.5-45 Hz zero-phase Butterworth bandpass + 60 Hz notch on continuous signal, then resample to 200 Hz."""
    sos = butter(4, [0.5, 45.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if fs > 125.0:
        b, a = iirnotch(60.0, 30.0, fs)
        x = filtfilt(b, a, x, axis=-1)
    fs_i = int(round(fs))
    if fs_i != FS_OUT:
        g = gcd(FS_OUT, fs_i)
        x = resample_poly(x, FS_OUT // g, fs_i // g, axis=-1)
    return x.astype(np.float32, copy=False)


def _load_erp_subject(args):
    sub_dir, task, t_pre, label_fn, max_per_cls = args
    sid = os.path.basename(sub_dir)
    eeg_dir = os.path.join(sub_dir, f"ses-{task}", "eeg")
    sets = glob.glob(os.path.join(eeg_dir, f"*task-{task}_eeg.set"))
    evts = glob.glob(os.path.join(eeg_dir, f"*task-{task}_events.tsv"))
    if not sets or not evts:
        return [], [], []
    try:
        raw = mne.io.read_raw_eeglab(sets[0], preload=True)
    except Exception:
        return [], [], []
    fs = float(raw.info["sfreq"])
    cmap = {n.upper(): i for i, n in enumerate(raw.ch_names)}
    idx = [cmap.get(c.upper(), -1) for c in EEG30]
    if any(i < 0 for i in idx):
        return [], [], []
    # MNE EEGLAB loads in Volts -> convert to uV
    sig = raw.get_data(picks=idx) * 1e6
    sig = _condition_200(sig, fs)
    T_tot = sig.shape[1]

    # Parse BIDS events.tsv
    by_cls = {0: [], 1: []}
    with open(evts[0]) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for row in rd:
            val = str(row.get("value", "")).strip()
            lab = label_fn(val)
            if lab is None:
                continue
            onset_s = float(row["onset"])
            a = int(round((onset_s + t_pre) * FS_OUT))
            if a >= 0 and a + WIN <= T_tot:
                by_cls[lab].append(a)

    # Balance classes per subject up to max_per_cls
    rng = np.random.default_rng(int(sid.split("-")[1]) * 100 + len(task))
    n_take = min(len(by_cls[0]), len(by_cls[1]), max_per_cls)
    if n_take < 10:
        return [], [], []
    X, y, pid = [], [], []
    for c in (0, 1):
        chosen = rng.choice(by_cls[c], size=n_take, replace=False)
        for a in sorted(chosen):
            seg = sig[:, a:a + WIN]
            # Basic quality guard: skip gross saturation
            if np.isfinite(seg).all() and np.sqrt((seg ** 2).mean()) < 500.0:
                X.append(seg)
                y.append(c)
                pid.append(sid)
    return X, y, pid


def _label_p3(val: str):
    if not val.isdigit():
        return None
    v = int(val)
    if v in (11, 22, 33, 44, 55):
        return 1  # rare oddball target (P300)
    if 11 <= v <= 55 and (v // 10) in (1, 2, 3, 4, 5) and (v % 10) in (1, 2, 3, 4, 5):
        return 0  # frequent standard
    return None


def _label_lrp(val: str):
    if not val.isdigit():
        return None
    v = int(val)
    if v in (111, 112, 121, 122):
        return 0  # left-hand response
    if v in (211, 212, 221, 222):
        return 1  # right-hand response
    return None


def _label_n2pc(val: str):
    if not val.isdigit():
        return None
    v = int(val)
    if v in (111, 112, 211, 212):
        return 0  # target left hemifield
    if v in (121, 122, 221, 222):
        return 1  # target right hemifield
    return None


def build_erp_task(root: str, out_dir: str, task: str, t_pre: float, label_fn, max_per_cls: int, workers: int):
    subs = sorted(glob.glob(os.path.join(root, "sub-*")))
    X, y, pid = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for xs, ys, ps in ex.map(_load_erp_subject, [(s, task, t_pre, label_fn, max_per_cls) for s in subs]):
            X.extend(xs)
            y.extend(ys)
            pid.extend(ps)
    uniq = sorted(set(pid))
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    n_tr = int(round(0.6 * len(perm)))
    n_va = int(round(0.2 * len(perm)))
    sp_map = {s: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test")) for i, s in enumerate(perm)}
    split = np.array([sp_map[p] for p in pid])
    X16 = np.clip(np.stack(X), -65000.0, 65000.0).astype(np.float16)
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, f"erpcore_{task.lower()}.npz")
    np.savez(out_p, X=X16, y=np.asarray(y, dtype=np.int64), pid=np.asarray(pid),
             split=split, channels=np.asarray(EEG30))
    sp = {s: int((split == s).sum()) for s in ("train", "val", "test")}
    print(f"  saved {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB): X={X16.shape} subs={len(uniq)} splits={sp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ERPCORE_ROOT)
    ap.add_argument("--out", default="results/bench_cache_v2")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    print("[ERP CORE] Building 3 natural-event banks (P3, LRP, N2pc)...", flush=True)
    build_erp_task(a.root, a.out, "P3", -0.5, _label_p3, max_per_cls=40, workers=a.workers)
    build_erp_task(a.root, a.out, "LRP", -1.0, _label_lrp, max_per_cls=60, workers=a.workers)
    build_erp_task(a.root, a.out, "N2pc", -0.5, _label_n2pc, max_per_cls=60, workers=a.workers)
    print(f"ERP CORE prep finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
