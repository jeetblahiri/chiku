"""Stream EDF or EEGLAB recordings through a shared buffer.

Identifier sampling precedes online filtering. File lengths, worker timing and
rejection rates can change the frequencies of accepted windows.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import threading
import time
from fractions import Fraction

import mne
import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from .curate import THRESH, car, welch, band, TEMP
from .physics import field_ops

mne.set_log_level("ERROR")

FS = 200
WIN = 2000


def _condition_recording(x: np.ndarray, fs: float, notch: float) -> np.ndarray:
    sos = butter(4, [0.5, 45.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if fs > 2.0 * notch + 5.0:
        b, a = iirnotch(notch, 30.0, fs)
        x = filtfilt(b, a, x, axis=-1)
    fr = Fraction(FS, int(round(fs))).limit_denominator(1000)
    if fr != 1:
        x = resample_poly(x, fr.numerator, fr.denominator, axis=-1)
    return np.clip(x, -3000.0, 3000.0).astype(np.float32, copy=False)


def _fast_artefact_flags(blk: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fast vectorized artefact gate matching chiku.curate.label() (emg, dominance, step_z, amp).
    blk: [n, 19, 2000] float32, mask: [19] bool -> art [n] bool."""
    n = blk.shape[0]
    m_b = np.repeat(mask[None, :], n, axis=0)
    xc, m_b = car(blk, m_b)
    f, P = welch(xc)
    eps = 1e-6
    hf = band(P[:, TEMP], f, 30, 45) / (band(P[:, TEMP], f, 1, 45) + eps)
    emg = np.log10(hf.max(1) + eps)
    rms = np.sqrt((xc ** 2).mean(-1))
    rms_p = np.where(m_b, rms, np.nan)
    med = np.nanmedian(rms_p, 1)
    dom = np.nanmax(rms_p, 1) / (med + eps)
    dx = np.diff(xc, axis=-1)
    mad = 1.4826 * np.median(np.abs(dx - np.median(dx, -1, keepdims=True)), -1) + 1e-3
    step_z = np.where(m_b, np.abs(dx).max(-1) / mad, 0).max(1)
    t = THRESH
    return (emg > t["emg"]) | (dom > t["dominance"]) | (step_z > t["step_z"]) | (med > t["amp_uv"])


def _read_blocks_from_rec(rec: dict, rng: np.random.Generator, max_blocks: int = 24,
                          art_mode: str = "any") -> tuple[np.ndarray, np.ndarray] | None:
    """Read up to `max_blocks` random clean 10-s windows from a single recording on disk."""
    path = rec["path"]
    reader = rec["reader"]
    ch_idx = rec["ch_idx"]
    mask = np.asarray(rec["mask"], dtype=bool)
    fs = float(rec["fs"])
    n_blk_avail = int(rec.get("block_cap", rec["n_blocks"]))
    start_s = float(rec["start_s"])
    if n_blk_avail <= 0:
        return None

    # For very long recordings (> 30 min), read a random 6-min slice instead of loading the entire file
    max_slice_blk = min(n_blk_avail, 36)
    blk_offset = int(rng.integers(0, n_blk_avail - max_slice_blk + 1)) if n_blk_avail > max_slice_blk else 0
    slice_start_s = start_s + blk_offset * 10.0
    slice_dur_s = max_slice_blk * 10.0

    try:
        if reader == "pyedflib":
            import pyedflib
            r = pyedflib.EdfReader(path)
            try:
                pad_s = 2.0
                a0 = max(0, int((slice_start_s - pad_s) * fs))
                a1 = int((slice_start_s + slice_dur_s + pad_s) * fs)
                ns = r.getNSamples()
                pres = [i for i in ch_idx if i >= 0]
                n_min = min(ns[i] for i in pres)
                a1 = min(a1, n_min)
                n_read = a1 - a0
                if n_read < int(10.0 * fs):
                    return None
                raw_arr = np.zeros((19, n_read), dtype=np.float32)
                for j, ci in enumerate(ch_idx):
                    if ci >= 0:
                        s = r.readSignal(ci, start=a0, n=n_read)
                        dim = r.getPhysicalDimension(ci).strip().lower()
                        scale = {"mv": 1e3, "v": 1e6}.get(dim, 1.0)
                        raw_arr[j] = s * scale
            finally:
                r.close()
            trim_s = slice_start_s - (a0 / fs)
        else:
            raw = mne.io.read_raw_eeglab(path, preload=False) if reader == "mne_set" else mne.io.read_raw_edf(path, preload=False)
            try:
                pad_s = 2.0
                a0 = max(0, int((slice_start_s - pad_s) * fs))
                a1 = min(raw.n_times, int((slice_start_s + slice_dur_s + pad_s) * fs))
                if a1 - a0 < int(10.0 * fs):
                    return None
                picks = [i for i in ch_idx if i >= 0]
                data = raw.get_data(picks=picks, start=a0, stop=a1) * 1e6
                raw_arr = np.zeros((19, data.shape[1]), dtype=np.float32)
                k = 0
                for j, ci in enumerate(ch_idx):
                    if ci >= 0:
                        raw_arr[j] = data[k]
                        k += 1
            finally:
                raw.close()
            trim_s = slice_start_s - (a0 / fs)

        if not np.isfinite(raw_arr).all():
            raw_arr = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0)
        y = _condition_recording(raw_arr, fs, float(rec["notch"]))
        t_off = int(round(trim_s * FS))
        y = y[:, t_off:]
        nb = y.shape[1] // WIN
        if nb <= 0:
            return None
        blk = y[:, :nb * WIN].reshape(19, nb, WIN).transpose(1, 0, 2)  # [nb, 19, 2000]
        # Basic amplitude QC matching prep_tuh.py
        rms = np.sqrt((blk ** 2).mean(-1))
        good = ((rms[:, mask] > 0.5) & (rms[:, mask] < 250.0)).all(1)
        blk = blk[good]
        if len(blk) == 0:
            return None
        if art_mode == "exclude":
            art = _fast_artefact_flags(blk, mask)
            blk = blk[~art]
        elif art_mode == "only":
            art = _fast_artefact_flags(blk, mask)
            blk = blk[art]
        if len(blk) == 0:
            return None
        if len(blk) > max_blocks:
            idx = rng.choice(len(blk), size=max_blocks, replace=False)
            blk = blk[idx]
        return np.ascontiguousarray(blk, dtype=np.float16), mask
    except Exception:
        return None


def _worker_loop(recs_by_pid, pids, art_mode, seed, out_q, stop_ev):
    rng = np.random.default_rng(seed)
    n_p = len(pids)
    while not stop_ev.is_set():
        pid = pids[int(rng.integers(n_p))]
        rlist = recs_by_pid[pid]
        rec = rlist[int(rng.integers(len(rlist)))]
        got = _read_blocks_from_rec(rec, rng, max_blocks=20, art_mode=art_mode)
        if got is None:
            continue
        while not stop_ev.is_set():
            try:
                out_q.put(got, timeout=0.5)
                break
            except queue.Full:
                continue


class StreamingMultiCorpus:
    """Drop-in replacement for chiku.data.Corpus backed by multi-site raw EDF/.set streaming."""

    def __init__(self, index_path: str, select: dict | None = None, seed: int = 0,
                 n_workers: int = 6, pool_windows: int = 16000):
        meta = json.load(open(index_path))
        recs_all = meta["recs"]
        sel = select or {}
        self.select = sel
        self.art_mode = sel.get("art", "any")
        self.L = WIN
        self.n_workers = n_workers
        self.pool_windows = pool_windows
        self.seed = seed

        # Site / subsite filtering
        sites = sel.get("site")
        subsites = sel.get("subsite")
        if isinstance(sites, str):
            sites = [sites]
        if isinstance(subsites, str):
            subsites = [subsites]

        def _ok_site(r):
            if sites and r["site"] not in sites:
                return False
            if subsites and r["subsite"] not in subsites:
                return False
            return True

        tr_recs = [dict(r) for r in recs_all if r["split"] == "train" and _ok_site(r)]
        va_recs = [dict(r) for r in recs_all if r["split"] == "val" and _ok_site(r)]

        # Patient-count subsetting (with optional independent patient_subset_seed)
        tr_pids = sorted({r["pid"] for r in tr_recs})
        pseed = int(sel.get("patient_subset_seed", 20261216))
        perm_p = np.random.default_rng(pseed).permutation(tr_pids).tolist()
        if sel.get("patients"):
            k_pat = min(int(sel["patients"]), len(perm_p))
            keep_pids = set(perm_p[:k_pat])
            tr_recs = [r for r in tr_recs if r["pid"] in keep_pids]

        # Fixed distinct-hours water-filling quota per patient (matching chiku.data.Corpus!)
        self.hours_saturated = False
        if sel.get("hours"):
            budget_blk = int(round(float(sel["hours"]) * 360))
            rng_h = np.random.default_rng(int(sel.get("seed", 20261212)))
            by_pid: dict = {}
            for r in tr_recs:
                by_pid.setdefault(r["pid"], []).append(r)
            plist = sorted(by_pid)
            for p in plist:
                rng_h.shuffle(by_pid[p])
            ptot = {p: sum(r["n_blocks"] for r in by_pid[p]) for p in plist}
            tot_avail = sum(ptot.values())
            if tot_avail < int(round(budget_blk * 0.95)):
                self.hours_saturated = True
            quota = {p: 0 for p in plist}
            rem = min(budget_blk, tot_avail)
            active = list(plist)
            rng_h.shuffle(active)
            while rem > 0 and active:
                share = max(1, rem // len(active))
                nxt = []
                for p in active:
                    if rem <= 0:
                        break
                    take = min(share, ptot[p] - quota[p], rem)
                    quota[p] += take
                    rem -= take
                    if quota[p] < ptot[p]:
                        nxt.append(p)
                active = nxt
            capped = []
            for p in plist:
                need = quota[p]
                for r in by_pid[p]:
                    if need <= 0:
                        break
                    take = min(r["n_blocks"], need)
                    if take > 0:
                        rc = dict(r)
                        rc["block_cap"] = take
                        capped.append(rc)
                        need -= take
            tr_recs = capped

        self.index_path = index_path
        self.sites_filter = set(sites) if sites else None
        self.by_pid = {"train": {}, "val": {}}
        for r in tr_recs:
            self.by_pid["train"].setdefault(r["pid"], []).append(r)
        for r in va_recs:
            self.by_pid["val"].setdefault(r["pid"], []).append(r)

        self.n_patients = len(self.by_pid["train"])
        self.n_windows = int(sum(r.get("block_cap", r["n_blocks"]) for r in tr_recs))
        self.hours = float(self.n_windows * 10.0 / 3600.0)
        self._val_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._pool_X: np.ndarray | None = None
        self._pool_M: np.ndarray | None = None
        self._pool_n = 0
        self._pool_pos = 0
        self._lock = threading.Lock()
        self._workers = []
        self._stop = None
        self._q = None
        self._started = False

    def start_workers(self, seed: int | None = None):
        if self._started:
            return
        sd = self.seed if seed is None else seed
        pids = sorted(self.by_pid["train"])
        # For small datasets (<= 50 h), cache directly in RAM with fewer workers so startup is instant
        cap = min(self.pool_windows, max(4096, self.n_windows))
        self._pool_X = np.empty((cap, 19, WIN), dtype=np.float16)
        self._pool_M = np.empty((cap, 19), dtype=bool)
        self._pool_cap = cap
        self._stop = mp.Event()
        self._q = mp.Queue(maxsize=96)
        nw = min(self.n_workers, max(2, len(pids)))
        for w in range(nw):
            p = mp.Process(target=_worker_loop,
                           args=(self.by_pid["train"], pids, self.art_mode, sd * 97 + w + 1, self._q, self._stop),
                           daemon=True)
            p.start()
            self._workers.append(p)
        # Warm-up reservoir to at least min(2048, cap//2) windows before training begins
        warm = min(2048, max(512, cap // 4))
        while self._pool_n < warm:
            blk, mask = self._q.get()
            self._insert(blk, mask)
        self._refill_t = threading.Thread(target=self._refill_loop, daemon=True)
        self._refill_t.start()
        self._started = True

    def _insert(self, blk: np.ndarray, mask: np.ndarray):
        n = len(blk)
        with self._lock:
            for i in range(n):
                idx = self._pool_pos % self._pool_cap
                self._pool_X[idx] = blk[i]
                self._pool_M[idx] = mask
                self._pool_pos += 1
                if self._pool_n < self._pool_cap:
                    self._pool_n += 1

    def _refill_loop(self):
        while not self._stop.is_set():
            try:
                blk, mask = self._q.get(timeout=0.5)
                self._insert(blk, mask)
            except queue.Empty:
                continue

    def _ensure_val(self, target_n: int = 2048):
        if self._val_cache is not None:
            return
        # Fast path: load pre-cached fixed multi-site validation bank if present (~0.05 s)
        vb_path = os.path.join(os.path.dirname(os.path.abspath(self.index_path)), f"val_bank_{self.art_mode}.npz")
        if os.path.exists(vb_path):
            z = np.load(vb_path, allow_pickle=False)
            vx, vm, vs = z["X"], z["mask"], z["site"].astype(str)
            if self.sites_filter is not None:
                keep = np.isin(vs, list(self.sites_filter))
                if keep.sum() >= 64:
                    vx, vm = vx[keep], vm[keep]
            self._val_cache = (vx, vm)
            return
        rng = np.random.default_rng(777)
        vpids = sorted(self.by_pid["val"])
        xs, ms = [], []
        tot = 0
        tries = 0
        while tot < target_n and tries < target_n * 2:
            tries += 1
            pid = vpids[int(rng.integers(len(vpids)))]
            rlist = self.by_pid["val"][pid]
            rec = rlist[int(rng.integers(len(rlist)))]
            got = _read_blocks_from_rec(rec, rng, max_blocks=16, art_mode=self.art_mode)
            if got is None:
                continue
            blk, mask = got
            xs.append(blk)
            ms.append(np.repeat(mask[None, :], len(blk), axis=0))
            tot += len(blk)
        self._val_cache = (np.concatenate(xs, axis=0), np.concatenate(ms, axis=0))

    def sample(self, n: int, rng: np.random.Generator, split: str = "train"):
        if split == "val":
            self._ensure_val()
            vx, vm = self._val_cache
            idx = rng.integers(len(vx), size=n)
            return np.ascontiguousarray(vx[idx]), vm[idx]
        if not self._started:
            self.start_workers()
        with self._lock:
            hi = self._pool_n
            idx = rng.integers(hi, size=n)
            x = np.ascontiguousarray(self._pool_X[idx])
            m = self._pool_M[idx].copy()
        return x, m

    def close(self):
        if self._stop is not None:
            self._stop.set()
        for p in self._workers:
            p.terminate()
        self._workers = []
        self._started = False
