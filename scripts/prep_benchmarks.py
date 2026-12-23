"""Prepare standardized EEG-FM-Bench / AdaBrain-Bench / EEG-Bench dataset banks at 200 Hz.

Builds compact, ready-to-evaluate `.npz` banks in `--out` (default `work/cache/bench`):
  bcic2a     BCI Competition IV-2a (9 subj, 22 motor-strip ch, 4s, 4-class MI)
  tusl       TUH EEG Slowing Corpus (38 pats, 19 ch, 10s, 3-class: bckg/seiz/slow)
  siena      Siena Scalp EEG (14 pats, 19 ch, 10s, 2-class: interictal/ictal)
  physiomi   PhysioNet EEGMMIDB (109 subj, 64 ch, 4s, 4-class MI: L/R/fists/feet)
  sleepedf   Sleep-EDF Cassette (78 subj / 153 PSGs, 2 bipolar ch, 10s center, 5-stage sleep)

Together with the existing TUAB and TUSZ caches in `work/cache`, this covers 7 standard
benchmark datasets across clinical diagnostics, epilepsy, sleep staging, and motor imagery, spanning
2-ch bipolar to 64-ch 10-10 montages.

Usage:
    python scripts/prep_benchmarks.py --out work/cache/bench --tasks bcic2a tusl siena physiomi sleepedf
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import mne
import numpy as np
import scipy.io
from scipy.signal import resample_poly

mne.set_log_level("ERROR")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from chiku.physics import CH19, FS, canonical  # noqa: E402

DEFAULT_PATHS = {
    "bcic2a": "inputs/bcic2a",
    "tusl": "inputs/tuh/tuh_eeg_slowing/v2.0.1/edf",
    "siena": "inputs/siena",
    "physiomi": "inputs/eegmmidb",
    "sleepedf": "inputs/sleep_edf/sleep-cassette",
}

BCI2A_CH22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

SLEEP_STAGE = {
    "Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
    "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
}


def _resample_to_200(x: np.ndarray, fs: float) -> np.ndarray:
    fs_i = int(round(fs))
    if fs_i == 200:
        return x.astype(np.float32, copy=False)
    from math import gcd
    g = gcd(200, fs_i)
    return resample_poly(x, 200 // g, fs_i // g, axis=-1).astype(np.float32)


def _map_ch19(raw) -> tuple[np.ndarray, np.ndarray]:
    """Map an MNE Raw recording to CH19 order in uV [19, T] and binary mask [19]."""
    ch_map = {}
    for i, name in enumerate(raw.ch_names):
        c = canonical(name)
        if c in CH19 and c not in ch_map:
            ch_map[c] = i
    data = raw.get_data() * 1e6
    T = data.shape[1]
    out = np.zeros((19, T), dtype=np.float32)
    mask = np.zeros(19, dtype=bool)
    for k, c in enumerate(CH19):
        if c in ch_map:
            out[k] = data[ch_map[c]]
            mask[k] = True
    return out, mask


def _save_bank(path: str, X, y, pid, split, channels, mask=None, extra: dict | None = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Clip extreme outliers before float16 storage (prevents inf/overflow)
    X16 = np.clip(X, -65000.0, 65000.0).astype(np.float16)
    payload = dict(
        X=X16,
        y=np.asarray(y, dtype=np.int64),
        pid=np.asarray(pid),
        split=np.asarray(split),
        channels=np.asarray(channels),
    )
    if mask is not None:
        payload["mask"] = np.asarray(mask, dtype=bool)
    if extra:
        payload.update(extra)
    np.savez(path, **payload)
    mb = os.path.getsize(path) / 1e6
    sp = {s: int(np.sum(payload["split"] == s)) for s in ("train", "val", "test")}
    cls = {int(c): int(np.sum(payload["y"] == c)) for c in np.unique(payload["y"])}
    print(f"  saved {path} ({mb:.1f} MB): X={X16.shape}, splits={sp}, classes={cls}", flush=True)


# ------------------------------------------------------------------------------------------------
# 1. BCI-IV-2a (EEG-FM-Bench + AdaBrain-Bench + EEG-Bench)

def prep_bcic2a(root: str, out_dir: str):
    print("[bcic2a] loading 9 subjects x 2 sessions (22 ch, 4s @ 200 Hz)...", flush=True)
    X, y, pid, split, sess = [], [], [], [], []
    for subj in range(1, 10):
        sid = f"A0{subj}"
        sp = "train" if subj <= 5 else ("val" if subj <= 7 else "test")
        for sname in ("T", "E"):
            gdf = os.path.join(root, f"{sid}{sname}.gdf")
            raw = mne.io.read_raw_gdf(gdf, preload=True)
            fs = float(raw.info["sfreq"])
            sig = raw.get_data()[:22] * 1e6
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            ev, ev_id = mne.events_from_annotations(raw)
            if sname == "T":
                code_to_cls = {ev_id[str(769 + c)]: c for c in range(4) if str(769 + c) in ev_id}
                trials = [(int(row[0]), code_to_cls[int(row[2])]) for row in ev if int(row[2]) in code_to_cls]
            else:
                mat = scipy.io.loadmat(os.path.join(root, f"{sid}E.mat"))
                labels = mat["classlabel"].ravel().astype(int) - 1
                cue_code = ev_id["783"]
                cues = [int(row[0]) for row in ev if int(row[2]) == cue_code]
                assert len(cues) == len(labels), f"{sid}E cue/label mismatch: {len(cues)} vs {len(labels)}"
                trials = list(zip(cues, labels.tolist()))
            n_src = int(round(4.0 * fs))
            for pos, lab in trials:
                if pos + n_src > sig.shape[1]:
                    continue
                seg = _resample_to_200(sig[:, pos:pos + n_src], fs)[:, :800]
                if seg.shape[1] < 800:
                    seg = np.pad(seg, ((0, 0), (0, 800 - seg.shape[1])))
                X.append(seg)
                y.append(lab)
                pid.append(sid)
                split.append(sp)
                sess.append(sname)
    _save_bank(os.path.join(out_dir, "bcic2a.npz"), np.stack(X), y, pid, split, BCI2A_CH22,
               extra={"session": np.asarray(sess)})


# ------------------------------------------------------------------------------------------------
# 2. TUSL (EEG-FM-Bench: 3-class slowing, 10s @ 200 Hz)

def prep_tusl(root: str, out_dir: str):
    print("[tusl] loading 112 recordings (19 ch, 10s, 3-class bckg/seiz/slow)...", flush=True)
    LAB = {"bckg": 0, "seiz": 1, "slow": 2}
    csvs = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    # First collect unique (edf, start, stop, label, pat)
    items = []
    for cf in csvs:
        edf = cf[:-4] + ".edf"
        if not os.path.exists(edf):
            continue
        pat = os.path.basename(edf).split("_")[0]
        seen = set()
        with open(cf) as fh:
            for line in fh:
                if line.startswith("#") or line.startswith("channel,"):
                    continue
                p = line.strip().split(",")
                if len(p) >= 4 and p[3] in LAB:
                    k = (float(p[1]), float(p[2]), LAB[p[3]])
                    if k not in seen:
                        seen.add(k)
                        items.append((edf, pat, k[0], k[1], k[2]))
    # Patient-disjoint stratified split (60/20/20 across patients)
    pats = sorted({it[1] for it in items})
    rng = np.random.default_rng(42)
    # Sort patients by dominant class to ensure every split has all 3 classes
    pat_cls = {}
    for _, pat, _, _, lab in items:
        pat_cls.setdefault(pat, []).append(lab)
    pat_split = {}
    for c in range(3):
        cp = [p for p in pats if np.bincount(pat_cls[p]).argmax() == c]
        rng.shuffle(cp)
        n = len(cp)
        n_tr = max(1, int(round(0.6 * n)))
        n_va = max(1, int(round(0.2 * n)))
        for i, p in enumerate(cp):
            pat_split[p] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")

    X, M, y, pid, split = [], [], [], [], []
    by_edf = {}
    for edf, pat, st, en, lab in items:
        by_edf.setdefault(edf, []).append((pat, st, en, lab))
    for edf, spans in sorted(by_edf.items()):
        raw = mne.io.read_raw_edf(edf, preload=True)
        fs = float(raw.info["sfreq"])
        sig, mask = _map_ch19(raw)
        n_src = int(round(10.0 * fs))
        for pat, st, en, lab in spans:
            a = int(round(st * fs))
            if a < 0 or a + n_src > sig.shape[1]:
                continue
            seg = _resample_to_200(sig[:, a:a + n_src], fs)[:, :2000]
            if seg.shape[1] < 2000:
                seg = np.pad(seg, ((0, 0), (0, 2000 - seg.shape[1])))
            X.append(seg)
            M.append(mask)
            y.append(lab)
            pid.append(pat)
            split.append(pat_split[pat])
    _save_bank(os.path.join(out_dir, "tusl.npz"), np.stack(X), y, pid, split, CH19, mask=np.stack(M))


# ------------------------------------------------------------------------------------------------
# 3. Siena Scalp EEG (EEG-FM-Bench + AdaBrain-Bench + EEG-Bench: 2-class seizure, 10s @ 200 Hz)

def _hms_to_sec(s: str) -> int:
    s = re.sub(r"\s+", "", s)
    parts = [int(x) for x in re.split(r"[:.]", s) if x.isdigit()]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _parse_siena_seizures(txt_path: str, pdir: str) -> dict[str, list[tuple[float, float]]]:
    """Return {edf_basename: [(seiz_start_sec, seiz_end_sec), ...]} relative to registration start.
    Handles all known PhysioNet Siena annotation quirks (PNO6 typo, PN11-.edf, multi-seizure files
    without repeated Registration start time, PN00-3 1-hour typo, PN10 '1 6.49.25' stray space)."""
    edfs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(pdir, "*.edf")))
    text = open(txt_path, errors="ignore").read()
    reg_start: dict[str, int] = {}
    out: dict[str, list[tuple[float, float]]] = {}
    cur_file: str | None = None
    cur_s: int | None = None
    ts_re = r"([0-9][0-9\s]*[:.][0-9\s]+[:.][0-9\s]+)"

    def resolve_fname(raw_name: str) -> str:
        fn = os.path.basename(raw_name).strip().replace("PNO", "PN0")
        if fn in edfs:
            return fn
        if len(edfs) == 1:
            return edfs[0]
        stem = fn.replace(".edf", "").rstrip("-")
        for e in edfs:
            if e.startswith(stem):
                return e
        return fn

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fm = re.search(r"(?i)^File\s+name\s*:\s*(\S+\.edf)", line)
        if fm:
            cur_file = resolve_fname(fm.group(1))
            cur_s = None
            continue
        rm = re.search(r"(?i)^Registration\s+start\s+time\s*:\s*" + ts_re, line)
        if rm and cur_file:
            reg_start[cur_file] = _hms_to_sec(rm.group(1))
            continue
        if re.search(r"(?i)^Registration\s+end\s+time", line):
            continue
        sm = re.search(r"(?i)^(?:Seizure\s+)?start\s+time\s*:\s*" + ts_re, line)
        if sm and cur_file:
            cur_s = _hms_to_sec(sm.group(1))
            continue
        em = re.search(r"(?i)^(?:Seizure\s+)?end\s+time\s*:\s*" + ts_re, line)
        if em and cur_file and cur_s is not None and cur_file in reg_start:
            t0 = reg_start[cur_file]
            te = _hms_to_sec(em.group(1))
            rel_s = (cur_s - t0) % 86400
            rel_e = (te - t0) % 86400
            if rel_e < rel_s:
                rel_e += 86400
            # Guard known PN00-3 typo (18.28.29 -> 19.29.29 = 3660s instead of 60s)
            if rel_e - rel_s > 1800 and (rel_e - 3600) > rel_s:
                rel_e -= 3600
            if 1 <= (rel_e - rel_s) <= 1800:
                out.setdefault(cur_file, []).append((float(rel_s), float(rel_e)))
            cur_s = None
    return out


def _slice_ch19(raw, ch_idx: list[int | None], mask: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Read only [start, stop) from an unpreloaded MNE Raw object into CH19 order in uV."""
    picks = [i for i in ch_idx if i is not None]
    data = raw.get_data(picks=picks, start=start, stop=stop) * 1e6
    out = np.zeros((19, data.shape[1]), dtype=np.float32)
    j = 0
    for k, ci in enumerate(ch_idx):
        if ci is not None:
            out[k] = data[j]
            j += 1
    return out


def _proc_siena_patient(args):
    pdir, neg_per_pos, max_neg = args
    pat = os.path.basename(pdir)
    pnum = int(pat[2:])
    sp = "train" if pnum <= 7 else ("val" if pnum <= 13 else "test")
    txts = glob.glob(os.path.join(pdir, "Seizures-list-*.txt"))
    seiz_map = _parse_siena_seizures(txts[0], pdir) if txts else {}
    rng = np.random.default_rng(1000 + pnum)
    pos_segs, neg_cands = [], []
    edf_info = {}
    for edf in sorted(glob.glob(os.path.join(pdir, "*.edf"))):
        bname = os.path.basename(edf)
        spans = seiz_map.get(bname, [])
        raw = mne.io.read_raw_edf(edf, preload=False)
        fs = float(raw.info["sfreq"])
        n_times = raw.n_times
        dur = n_times / fs
        ch_map = {}
        for i, name in enumerate(raw.ch_names):
            c = canonical(name)
            if c in CH19 and c not in ch_map:
                ch_map[c] = i
        ch_idx = [ch_map.get(c, None) for c in CH19]
        mask = np.array([ci is not None for ci in ch_idx], dtype=bool)
        edf_info[edf] = (fs, n_times, ch_idx, mask)
        n_src = int(round(10.0 * fs))
        # Ictal windows: 5-s stride across each seizure (shifted slightly if seizure < 10s)
        for s0, s1 in spans:
            if s1 - s0 < 10.0:
                mid = 0.5 * (s0 + s1)
                starts = [max(0.0, min(dur - 10.0, mid - 5.0))]
            else:
                starts = np.arange(s0, max(s0 + 0.1, s1 - 5.0), 5.0).tolist()
            for t in starts:
                a = int(round(t * fs))
                if a >= 0 and a + n_src <= n_times:
                    seg = _resample_to_200(_slice_ch19(raw, ch_idx, mask, a, a + n_src), fs)[:, :2000]
                    if seg.shape[1] == 2000:
                        pos_segs.append((seg, mask))
        raw.close()
        # Candidate interictal windows every 10s at least 30s away from any seizure
        for t in range(10, int(dur) - 10, 10):
            if any(not (t + 10 <= s0 - 30 or t >= s1 + 30) for s0, s1 in spans):
                continue
            neg_cands.append((edf, t))
    n_neg = min(len(neg_cands), max(40, min(max_neg, len(pos_segs) * neg_per_pos)))
    chosen = rng.choice(len(neg_cands), size=n_neg, replace=False) if n_neg > 0 else []
    by_edf = {}
    for idx in chosen:
        edf, t = neg_cands[int(idx)]
        by_edf.setdefault(edf, []).append(t)
    neg_segs = []
    for edf, ts in sorted(by_edf.items()):
        fs, n_times, ch_idx, mask = edf_info[edf]
        raw = mne.io.read_raw_edf(edf, preload=False)
        n_src = int(round(10.0 * fs))
        for t in sorted(ts):
            a = int(round(t * fs))
            if a >= 0 and a + n_src <= n_times:
                seg = _resample_to_200(_slice_ch19(raw, ch_idx, mask, a, a + n_src), fs)[:, :2000]
                if seg.shape[1] == 2000:
                    neg_segs.append((seg, mask))
        raw.close()
    X, M, y, pid, split = [], [], [], [], []
    for seg, m in pos_segs:
        X.append(seg); M.append(m); y.append(1); pid.append(pat); split.append(sp)
    for seg, m in neg_segs:
        X.append(seg); M.append(m); y.append(0); pid.append(pat); split.append(sp)
    print(f"  [siena] {pat} ({sp}): {len(pos_segs)} ictal, {len(neg_segs)} interictal", flush=True)
    return X, M, y, pid, split


def prep_siena(root: str, out_dir: str, workers: int = 8):
    print("[siena] loading 14 patients (19 ch, 10s, 2-class ictal/interictal)...", flush=True)
    pdirs = sorted(glob.glob(os.path.join(root, "PN*")))
    X, M, y, pid, split = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=min(workers, len(pdirs))) as ex:
        for res in ex.map(_proc_siena_patient, [(d, 10, 400) for d in pdirs]):
            X.extend(res[0]); M.extend(res[1]); y.extend(res[2]); pid.extend(res[3]); split.extend(res[4])
    _save_bank(os.path.join(out_dir, "siena.npz"), np.stack(X), y, pid, split, CH19, mask=np.stack(M))


# ------------------------------------------------------------------------------------------------
# 4. PhysioMI / EEGMMIDB (EEG-FM-Bench + EEG-Bench: 64 ch, 4s, 4-class MI)

def _proc_physiomi_subject(args):
    sdir, ch_order = args
    sid = os.path.basename(sdir)
    snum = int(sid[1:])
    sp = "train" if snum <= 69 else ("val" if snum <= 88 else "test")
    # Imagery runs: (04,08,12) -> L/R fist (0/1); (06,10,14) -> both fists/feet (2/3)
    run_map = {"04": (0, 1), "08": (0, 1), "12": (0, 1), "06": (2, 3), "10": (2, 3), "14": (2, 3)}
    X, y, pid, split = [], [], [], []
    for rnum, (c1, c2) in run_map.items():
        edf = os.path.join(sdir, f"{sid}R{rnum}.edf")
        if not os.path.exists(edf):
            continue
        try:
            raw = mne.io.read_raw_edf(edf, preload=True)
        except Exception:
            continue
        fs = float(raw.info["sfreq"])
        if fs not in (160.0, 128.0) or len(raw.ch_names) < 64:
            continue
        cmap = {canonical(n).upper(): i for i, n in enumerate(raw.ch_names)}
        idx = [cmap.get(c.upper(), -1) for c in ch_order]
        if any(i < 0 for i in idx):
            continue
        sig = raw.get_data()[idx] * 1e6
        ev, ev_id = mne.events_from_annotations(raw)
        n_src = int(round(4.0 * fs))
        t1, t2 = ev_id.get("T1"), ev_id.get("T2")
        for row in ev:
            pos, code = int(row[0]), int(row[2])
            if code == t1:
                lab = c1
            elif code == t2:
                lab = c2
            else:
                continue
            if pos + n_src > sig.shape[1]:
                continue
            seg = _resample_to_200(sig[:, pos:pos + n_src], fs)[:, :800]
            if seg.shape[1] == 800:
                X.append(seg); y.append(lab); pid.append(sid); split.append(sp)
    return X, y, pid, split


def prep_physiomi(root: str, out_dir: str, workers: int = 16):
    print("[physiomi] loading 109 subjects (64 ch, 4s, 4-class MI)...", flush=True)
    ref = mne.io.read_raw_edf(os.path.join(root, "S001", "S001R04.edf"), preload=False)
    ch_order = [canonical(n) for n in ref.ch_names[:64]]
    sdirs = sorted(glob.glob(os.path.join(root, "S[0-9][0-9][0-9]")))
    X, y, pid, split = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_proc_physiomi_subject, [(d, ch_order) for d in sdirs]):
            X.extend(res[0]); y.extend(res[1]); pid.extend(res[2]); split.extend(res[3])
    _save_bank(os.path.join(out_dir, "physiomi.npz"), np.stack(X), y, pid, split, ch_order)


# ------------------------------------------------------------------------------------------------
# 5. Sleep-EDF Cassette (AdaBrain-Bench + EEG-Bench: 2 bipolar ch, 10s center, 5-stage sleep)

def _proc_sleepedf_psg(args):
    psg, per_class, seed = args
    base = os.path.basename(psg)
    subj = int(base[3:5])
    hyp = glob.glob(psg[:-9][:-1] + "*Hypnogram.edf")
    if not hyp:
        return [], [], [], []
    raw = mne.io.read_raw_edf(psg, include=["EEG Fpz-Cz", "EEG Pz-Oz"], preload=True)
    sig = raw.get_data() * 1e6
    fs = float(raw.info["sfreq"])
    ann = mne.read_annotations(hyp[0])
    ep = []
    for on, du, de in zip(ann.onset, ann.duration, ann.description):
        if de in SLEEP_STAGE:
            for k in range(int(du // 30)):
                ep.append((on + 30 * k, SLEEP_STAGE[de]))
    if not ep:
        return [], [], [], []
    ep = np.array(ep)
    sleep_t = ep[ep[:, 1] > 0, 0]
    if len(sleep_t) == 0:
        return [], [], [], []
    keep = (ep[:, 1] > 0) | ((ep[:, 0] > sleep_t.min() - 1800) & (ep[:, 0] < sleep_t.max() + 1800))
    ep = ep[keep]
    rng = np.random.default_rng(seed + subj * 10 + int(base[5]))
    X, y, pid = [], [], []
    n_src = int(round(10.0 * fs))
    for c in range(5):
        idx = np.nonzero(ep[:, 1] == c)[0]
        for i in rng.permutation(idx)[:per_class]:
            a = int(round((ep[i, 0] + 10.0) * fs))
            if a < 0 or a + n_src > sig.shape[1]:
                continue
            seg = _resample_to_200(sig[:, a:a + n_src], fs)[:, :2000]
            if seg.shape[1] == 2000:
                X.append(seg); y.append(c); pid.append(f"SC{subj:02d}")
    return X, y, pid, [subj] * len(X)


def prep_sleepedf(root: str, out_dir: str, workers: int = 12):
    print("[sleepedf] loading 153 cassette PSGs (2 bipolar ch Fpz-Cz/Pz-Oz, 10s, 5-stage)...", flush=True)
    psgs = sorted(glob.glob(os.path.join(root, "*PSG.edf")))
    X, y, pid, subjs = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_proc_sleepedf_psg, [(p, 25, 42) for p in psgs]):
            X.extend(res[0]); y.extend(res[1]); pid.extend(res[2]); subjs.extend(res[3])
    uniq = sorted(set(subjs))
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    n_tr = int(round(0.6 * len(perm)))
    n_va = int(round(0.2 * len(perm)))
    sp_map = {int(s): ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test"))
              for i, s in enumerate(perm)}
    split = [sp_map[s] for s in subjs]
    _save_bank(os.path.join(out_dir, "sleepedf.npz"), np.stack(X), y, pid, split, ["Fpz-Cz", "Pz-Oz"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/cache/bench")
    ap.add_argument("--tasks", nargs="+", default=["bcic2a", "tusl", "siena", "physiomi", "sleepedf"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    fn = {
        "bcic2a": lambda: prep_bcic2a(DEFAULT_PATHS["bcic2a"], a.out),
        "tusl": lambda: prep_tusl(DEFAULT_PATHS["tusl"], a.out),
        "siena": lambda: prep_siena(DEFAULT_PATHS["siena"], a.out, workers=a.workers),
        "physiomi": lambda: prep_physiomi(DEFAULT_PATHS["physiomi"], a.out, workers=a.workers),
        "sleepedf": lambda: prep_sleepedf(DEFAULT_PATHS["sleepedf"], a.out, workers=a.workers),
    }
    for t in a.tasks:
        t1 = time.time()
        fn[t]()
        print(f"[{t}] done in {time.time() - t1:.1f}s", flush=True)
    print(f"All benchmark banks prepared in {time.time() - t0:.1f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
