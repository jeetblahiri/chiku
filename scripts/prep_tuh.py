"""Prepare public TUH data for pretraining and benchmarking."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from fractions import Fraction
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, filtfilt

ROOT = "inputs/tuh"
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
      "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
FS = 200
WIN = 2000


def canon(label: str) -> str:
    n = label.strip()
    if n.upper().startswith("EEG "):
        n = n[4:]
    n = n.split("-")[0].strip().upper()
    n = ALIAS.get(n, n)
    for c in CH:
        if c.upper() == n:
            return c
    return ""


def pid_of(path: str) -> str:
    return os.path.basename(path)[:8]


def list_files():
    tuab = {s: sorted(glob.glob(f"{ROOT}/tuh_eeg_abnormal/v3.0.1/edf/{s}/*/01_tcp_ar/*.edf")) for s in ("train", "eval")}
    tusz = {s: sorted(glob.glob(f"{ROOT}/tuh_eeg_seizure/v2.0.3/edf/{s}/*/*/*/*.edf")) for s in ("train", "dev", "eval")}
    tusl = sorted(glob.glob(f"{ROOT}/tuh_eeg_slowing/v2.0.1/**/*.edf", recursive=True))
    # TUSL is an evaluation benchmark and is NEVER included in pretraining
    other = {k: sorted(glob.glob(f"{ROOT}/{d}/**/*.edf", recursive=True))
             for k, d in (("tuep", "tuh_eeg_epilepsy/v3.0.0"),
                          ("tuar", "tuh_eeg_artifact/v3.0.1"))}
    return tuab, tusz, other, tusl


def heldout_pids(tuab, tusz, tusl=()) -> set:
    return {pid_of(f) for f in tuab["eval"] + tusz["dev"] + tusz["eval"] + list(tusl)}


def read_19(path: str):
    """-> x [19, T] float64 uV at native fs, fs, channel mask [19] bool, duration s."""
    import pyedflib
    r = pyedflib.EdfReader(path)
    try:
        labels = r.getSignalLabels()
        fss = r.getSampleFrequencies()
        idx = {}
        for i, lab in enumerate(labels):
            c = canon(lab)
            if c and c not in idx:
                idx[c] = i
        present = [c for c in CH if c in idx]
        if len(present) < 16:
            return None
        fs = float(fss[idx[present[0]]])
        n = min(r.getNSamples()[idx[c]] for c in present)
        x = np.zeros((19, n))
        mask = np.zeros(19, bool)
        for j, c in enumerate(CH):
            if c in idx and float(fss[idx[c]]) == fs:
                s = r.readSignal(idx[c])[:n]
                dim = r.getPhysicalDimension(idx[c]).strip().lower()
                scale = {"mv": 1e3, "v": 1e6}.get(dim, 1.0)
                x[j] = s * scale
                mask[j] = True
        return x, fs, mask, n / fs
    finally:
        r.close()


def condition(x: np.ndarray, fs: float) -> np.ndarray:
    """0.5-45 Hz band-pass and 60 Hz notch on the continuous signal, then resample to 200 Hz."""
    sos = butter(4, [0.5, 45.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if fs > 125:
        b, a = iirnotch(60.0, 30.0, fs)
        x = filtfilt(b, a, x, axis=-1)
    fr = Fraction(FS, int(round(fs))).limit_denominator(1000)
    if fr != 1:
        x = resample_poly(x, fr.numerator, fr.denominator, axis=-1)
    return x


# ------------------------------------------------------------------------------------------------
# pretraining cache

def _header(path):
    import pyedflib
    try:
        r = pyedflib.EdfReader(path)
        labels, dur = r.getSignalLabels(), r.file_duration
        r.close()
        n = len({canon(l) for l in labels} - {""})
        return path, float(dur), n
    except Exception:
        return path, 0.0, 0


def _write(job):
    path, off, start_s, length, out = job
    try:
        got = read_19(path)
        if got is None:
            return path, None
        x, fs, mask, _ = got
        a = int(start_s * fs)
        b = min(x.shape[1], a + int((length / FS) * fs) + int(4 * fs))
        pad = int(2 * fs)
        a0 = max(0, a - pad)
        y = condition(x[:, a0:b], fs)[:, int((a - a0) * FS / fs):]
        y = y[:, :length]
        if y.shape[1] < length:
            y = np.pad(y, ((0, 0), (0, length - y.shape[1])))
        y = np.clip(y, -3000, 3000)
        mm = np.memmap(out, dtype=np.float16, mode="r+")
        mm = mm.reshape(19, -1)
        mm[:, off:off + length] = y.astype(np.float16)
        mm.flush()
        # 10-s block quality: every present channel's RMS within [0.5, 250] uV and no flat line
        nb = length // WIN
        blk = y[:, :nb * WIN].reshape(19, nb, WIN)
        rms = np.sqrt((blk ** 2).mean(-1))
        good = ((rms[mask] > 0.5) & (rms[mask] < 250)).all(0)
        return path, (mask.tolist(), good.tolist(), float(np.median(rms[mask])))
    except Exception as e:  # noqa: BLE001
        return path, f"ERR {type(e).__name__}: {e}"


def build_pretrain(out_dir, cap, skip, workers):
    os.makedirs(out_dir, exist_ok=True)
    tuab, tusz, other, tusl = list_files()
    held = heldout_pids(tuab, tusz, tusl)
    cands = [("tuab", f) for f in tuab["train"]] + [("tusz", f) for f in tusz["train"]]
    for k, v in other.items():
        cands += [(k, f) for f in v]
    seen, pool = set(), []
    for src, f in cands:
        key = os.path.basename(f)[:-4]
        if pid_of(f) in held or key in seen:
            continue
        seen.add(key)
        pool.append((src, f))
    print(f"candidates {len(cands)}  unique non-held-out {len(pool)}  held-out patients {len(held)}", flush=True)
    with Pool(workers) as p:
        heads = dict((h[0], h[1:]) for h in p.map(_header, [f for _, f in pool], chunksize=8))
    jobs, recs, off = [], [], 0
    cap_n = int(cap * FS)
    for src, f in pool:
        dur, nch = heads[f]
        if nch < 16 or dur < 90:
            continue
        start = skip if dur - skip >= 60 else 0.0
        length = min(int((dur - start - 3) * FS), cap_n)
        length -= length % WIN
        if length < 3 * WIN:
            continue
        recs.append(dict(path=f, src=src, pid=pid_of(f), off=off, len=length, start_s=start))
        off += length
    out = os.path.join(out_dir, "pre.f16")
    np.memmap(out, dtype=np.float16, mode="w+", shape=(19, off)).flush()
    print(f"recordings {len(recs)}  hours {off / FS / 3600:.1f}  GB {19 * off * 2 / 1e9:.1f}", flush=True)
    jobs = [(r["path"], r["off"], r["start_s"], r["len"], out) for r in recs]
    res = {}
    with Pool(workers) as p:
        for i, (path, info) in enumerate(p.imap_unordered(_write, jobs, chunksize=4)):
            res[path] = info
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    keep = []
    for r in recs:
        info = res.get(r["path"])
        if not isinstance(info, tuple):
            continue
        r["mask"], r["good"], r["rms_med"] = info
        keep.append(r)
    bad = [p for p, i in res.items() if not isinstance(i, tuple)]
    meta = dict(fs=FS, win=WIN, ch=CH, total=off, cap_s=cap, skip_s=skip, heldout_pids=sorted(held),
                n_failed=len(bad), failed=bad[:50], recs=keep)
    with open(os.path.join(out_dir, "pre_index.json"), "w") as fh:
        json.dump(meta, fh)
    ng = sum(sum(r["good"]) for r in keep)
    print(f"done: {len(keep)} recordings, {len({r['pid'] for r in keep})} patients, "
          f"{ng} good 10-s blocks ({ng * 10 / 3600:.1f} h); failed {len(bad)}", flush=True)


# ------------------------------------------------------------------------------------------------
# downstream caches

def _windows(job):
    path, starts = job
    try:
        got = read_19(path)
        if got is None:
            return path, None
        x, fs, mask, dur = got
        y = condition(x, fs)
        out = []
        for s in starts:
            a = int(s * FS)
            if a + WIN <= y.shape[1]:
                out.append(y[:, a:a + WIN])
        if not out:
            return path, None
        return path, (np.clip(np.stack(out), -3000, 3000).astype(np.float16), mask, len(out))
    except Exception as e:  # noqa: BLE001
        return path, f"ERR {e}"


def seiz_intervals(edf):
    f = edf[:-4] + ".csv_bi"
    iv = []
    if not os.path.exists(f):
        return None
    for line in open(f):
        p = line.strip().split(",")
        if len(p) >= 4 and p[3] == "seiz":
            iv.append((float(p[1]), float(p[2])))
    return iv


def build_downstream(out_dir, workers):
    tuab, tusz, _, _ = list_files()
    rng = np.random.default_rng(0)
    # TUAB: 6 windows from 60 s, every 60 s
    jobs, meta = [], []
    for split in ("train", "eval"):
        for f in tuab[split]:
            starts = [60.0 + 60.0 * k for k in range(6)]
            jobs.append((f, starts))
            meta.append(dict(path=f, split=split, label=int("/abnormal/" in f), pid=pid_of(f)))
    _collect(out_dir, "tuab", jobs, meta, workers)
    # TUSZ: ictal windows inside seizures (<= 6 per seizure, <= 30 per patient);
    # background windows only from seizure-free recordings (<= 3 per recording, <= 30 per patient)
    import pyedflib
    jobs, meta = [], []
    for split in ("train", "dev", "eval"):
        per_p_ict, per_p_bg = {}, {}
        for f in tusz[split]:
            iv = seiz_intervals(f)
            if iv is None:
                continue
            p = pid_of(f)
            try:
                r = pyedflib.EdfReader(f)
                dur = r.file_duration
                r.close()
            except Exception:
                continue
            if iv:
                st = []
                for a, b in iv:
                    k = 0
                    t = a + 1.0
                    while t + 10 <= b - 0.5 and k < 6:
                        st.append(t)
                        t += 10
                        k += 1
                n_left = 30 - per_p_ict.get(p, 0)
                st = st[:max(0, n_left)]
                if st:
                    per_p_ict[p] = per_p_ict.get(p, 0) + len(st)
                    jobs.append((f, st))
                    meta.append(dict(path=f, split=split, label=1, pid=p))
            else:
                if dur < 80:
                    continue
                n_left = 30 - per_p_bg.get(p, 0)
                k = min(3, n_left)
                if k <= 0:
                    continue
                st = sorted(rng.uniform(30, dur - 15, size=k).tolist())
                per_p_bg[p] = per_p_bg.get(p, 0) + k
                jobs.append((f, st))
                meta.append(dict(path=f, split=split, label=0, pid=p))
    _collect(out_dir, "tusz", jobs, meta, workers)


def _collect(out_dir, name, jobs, meta, workers):
    with Pool(workers) as p:
        res = dict(p.imap_unordered(_windows, jobs, chunksize=4))
    X, lab, pid, split, rec, masks = [], [], [], [], [], []
    for r_i, (j, m) in enumerate(zip(jobs, meta)):
        got = res.get(j[0])
        if not isinstance(got, tuple):
            continue
        w, mask, n = got
        X.append(w)
        lab += [m["label"]] * n
        pid += [m["pid"]] * n
        split += [m["split"]] * n
        rec += [r_i] * n
        masks.append(np.repeat(mask[None], n, 0))
    X = np.concatenate(X)
    np.save(os.path.join(out_dir, f"{name}_X.npy"), X)
    np.savez(os.path.join(out_dir, f"{name}_meta.npz"), label=np.array(lab), pid=np.array(pid),
             split=np.array(split), rec=np.array(rec), mask=np.concatenate(masks))
    print(f"{name}: {X.shape}, positives {int(np.sum(lab))}, patients {len(set(pid))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pretrain", "downstream"])
    ap.add_argument("out")
    ap.add_argument("--cap", type=float, default=720)
    ap.add_argument("--skip", type=float, default=60)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    if a.mode == "pretrain":
        build_pretrain(a.out, a.cap, a.skip, a.workers)
    else:
        build_downstream(a.out, a.workers)
    sys.exit(0)
