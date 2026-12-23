"""Pretraining corpus: one float16 memmap [19, total] of continuous recordings plus an index of 10-s blocks
that pass quality control. Sampling is patient -> window, so long recordings do not dominate. Validation
patients are a fixed 3% (independent of seed, data fraction and selection); data-scaling subsets are nested
prefixes of one fixed patient order, so a smaller corpus is always a true subset of a larger one.

Curated arms (the data axis of the study) pass `select`, a dict read against CACHE/curate.npz
(scripts/curate_cache.py):

  vig         list of vigilance labels to keep, e.g. ["EC"] or ["EC", "EO"]  (chiku.curate.VIG)
  art         "exclude" (drop artefact blocks), "only" (keep only them) or "any" (default)
  min_events  keep blocks with at least this many focal transients
  min_frac    for spans of several blocks: the share of blocks that must pass (default 1 for 10-s windows,
              2/3 for 60-s spans); every block of a span must still pass quality control
  weight      sample spans within a patient in proportion to (1 + mean events per block) ** power
  power       exponent for weight (default 1)
  patient_power  sample patients in proportion to their total weight ** this (default 0: patients uniform)
  balance     "vig": weight blocks by 1 / (share of their vigilance label), so every state is seen equally often
  src         keep recordings of these TUH sub-corpora only (tuab, tusz, tuep, tusl, tuar)
  path_has    keep recordings whose path contains any of these strings (e.g. "/abnormal/", "/normal/")
  patients    use only the first K training patients of the fixed order
  hours       keep a fixed number of distinct hours: recordings in a seeded random order until the budget is
              met (the last one truncated), so arms can be compared at equal data
  seed        seed of that order (default 20261212)

Selection applies to training data only, unless select_val=True (used by the per-label loss audit)."""
from __future__ import annotations

import json
import queue
import threading

import numpy as np
import torch

from .physics import field_ops

WIN = 2000


def load_curation(cache_dir: str) -> dict:
    z = np.load(f"{cache_dir}/curate.npz")
    return {k: z[k] for k in z.files}


def block_keep(C: dict, sel: dict) -> np.ndarray:
    """bool [n_blocks] for the per-block conditions of a selection."""
    from .curate import VIG
    keep = np.ones(len(C["vig"]), bool)
    if sel.get("vig"):
        keep &= np.isin(C["vig"], [VIG.index(v) for v in sel["vig"]])
    art = sel.get("art", "any")
    if art == "exclude":
        keep &= ~C["art"]
    elif art == "only":
        keep &= C["art"]
    if sel.get("min_events"):
        keep &= C["ev_n"] >= sel["min_events"]
    return keep


class Corpus:
    def __init__(self, cache_dir: str, span_blocks: int = 1, data_frac: float = 1.0, val_frac: float = 0.03,
                 select: dict | None = None, select_val: bool = False):
        meta = json.load(open(f"{cache_dir}/pre_index.json"))
        self.X = np.memmap(f"{cache_dir}/pre.f16", dtype=np.float16, mode="r").reshape(19, -1)
        self.L = span_blocks * WIN
        self.select = select or None
        recs = meta["recs"]
        pids = np.array(sorted({r["pid"] for r in recs}))
        perm = np.random.default_rng(20261211).permutation(pids)
        n_val = max(1, int(round(len(pids) * val_frac)))
        val, order = set(perm[:n_val]), perm[n_val:]
        train = list(order[: max(1, int(round(len(order) * data_frac)))])
        sel = self.select or {}
        if sel.get("patients"):
            k_pat = int(sel["patients"])
            if "patient_subset_seed" in sel:
                rng_p = np.random.default_rng(int(sel["patient_subset_seed"]))
                # Filter to patients who actually have eligible blocks under the non-patient criteria first,
                # so K patients means K eligible patients (e.g., exactly 100/300/1000 clean patients).
                if sel.get("art") or sel.get("vig") or sel.get("min_events"):
                    C_tmp = load_curation(cache_dir)
                    kp_tmp = block_keep(C_tmp, sel) & C_tmp["good"]
                    elig_pids = set()
                    for i_r, r_r in enumerate(recs):
                        if r_r["pid"] in train:
                            s_r = slice(int(C_tmp["first"][i_r]), int(C_tmp["first"][i_r] + C_tmp["nb"][i_r]))
                            if kp_tmp[s_r].any():
                                elig_pids.add(r_r["pid"])
                    pool_p = sorted(elig_pids)
                else:
                    pool_p = sorted(train)
                perm_p = rng_p.permutation(pool_p)
                train = perm_p[: min(k_pat, len(perm_p))].tolist()
            else:
                train = train[: k_pat]
        train = set(train)

        keep_r, wblk_r = [None] * len(recs), [None] * len(recs)
        if sel.get("src") or sel.get("path_has"):
            ok_rec = lambda r: ((not sel.get("src") or r["src"] in sel["src"])
                                and (not sel.get("path_has") or any(h in r["path"] for h in sel["path_has"])))
        else:
            ok_rec = lambda r: True
        if self.select:
            C = load_curation(cache_dir)
            if len(C["paths"]) != len(recs) or any(str(p) != r["path"] for p, r in zip(C["paths"], recs)):
                raise RuntimeError("curate.npz does not match pre_index.json: rerun scripts/curate_cache.py")
            keep = block_keep(C, sel)
            wb = (1.0 + C["ev_n"].astype(np.float64)) ** float(sel.get("power", 1.0)) if sel.get("weight") else None
            if sel.get("balance") == "vig":
                share = np.bincount(C["vig"][keep & C["good"]], minlength=5).astype(float)
                bal = 1.0 / np.maximum(share[C["vig"]], 1.0)
                wb = bal if wb is None else wb * bal
            for i in range(len(recs)):
                s = slice(int(C["first"][i]), int(C["first"][i] + C["nb"][i]))
                keep_r[i] = keep[s]
                wblk_r[i] = None if wb is None else wb[s]
        min_frac = float(sel.get("min_frac", 1.0 if span_blocks == 1 else 2 / 3))

        # fixed distinct-hours budget over training recordings, stratified across ALL eligible patients
        # (water-filling per patient) so sparse curated arms (ec, events, sleep) do NOT get 5-10x more unique
        # patients than dense arms (all, clean) at the same distinct-hours budget H.
        cap_r = [None] * len(recs)
        self.hours_saturated = False
        if sel.get("hours"):
            budget = int(round(float(sel["hours"]) * 360))                # 10-s blocks
            rng_h = np.random.default_rng(int(sel.get("seed", 20261212)))
            by_pid: dict = {}
            avail = {}
            for i, r in enumerate(recs):
                if r["pid"] in train and ok_rec(r):
                    ok = np.asarray(r["good"], bool) & (keep_r[i] if keep_r[i] is not None else True)
                    cnt_ok = int(ok.sum())
                    if cnt_ok > 0:
                        by_pid.setdefault(r["pid"], []).append(i)
                        avail[i] = (ok, cnt_ok)
            pid_list = sorted(by_pid)
            for pid in pid_list:
                rng_h.shuffle(by_pid[pid])
            pid_totals = {pid: sum(avail[i][1] for i in by_pid[pid]) for pid in pid_list}
            total_avail = sum(pid_totals.values())
            if total_avail < int(round(budget * 0.95)):
                self.hours_saturated = True
            # Water-filling quota per patient
            quota = {pid: 0 for pid in pid_list}
            rem = min(budget, total_avail)
            active = list(pid_list)
            rng_h.shuffle(active)
            while rem > 0 and active:
                share = max(1, rem // len(active))
                nxt_active = []
                for pid in active:
                    if rem <= 0:
                        break
                    room = pid_totals[pid] - quota[pid]
                    take = min(share, room, rem)
                    quota[pid] += take
                    rem -= take
                    if quota[pid] < pid_totals[pid]:
                        nxt_active.append(pid)
                active = nxt_active
            for i, r in enumerate(recs):
                if r["pid"] in train:
                    cap_r[i] = np.zeros(len(r["good"]), bool)
                else:
                    cap_r[i] = np.ones(len(r["good"]), bool)
            for pid in pid_list:
                need = quota[pid]
                for i in by_pid[pid]:
                    if need <= 0:
                        break
                    ok, _ = avail[i]
                    idx = np.nonzero(ok)[0][:need]
                    if len(idx):
                        cap_r[i][: idx[-1] + 1] = True
                        need -= len(idx)

        self.splits = {}
        for name, P in (("train", train), ("val", val)):
            apply = self.select is not None and (name == "train" or select_val)
            st, mk, pa, jit, wt, cover = [], [], [], [], [], 0
            pidx = {p: i for i, p in enumerate(sorted(P))}
            for ri, r in enumerate(recs):
                if r["pid"] not in P or (apply and not ok_rec(r)):
                    continue
                g = np.asarray(r["good"], bool)
                n = len(g) - span_blocks + 1
                if n <= 0:
                    continue
                ok = np.ones(n, bool)
                for k in range(span_blocks):
                    ok &= g[k:k + n]
                w = np.ones(n)
                if apply:
                    kp = keep_r[ri].astype(float)
                    frac = sum(kp[k:k + n] for k in range(span_blocks)) / span_blocks
                    ok &= frac >= min_frac - 1e-9
                    if name == "train" and cap_r[ri] is not None:
                        for k in range(span_blocks):
                            ok &= cap_r[ri][k:k + n]
                    if wblk_r[ri] is not None:
                        w = sum(wblk_r[ri][k:k + n] for k in range(span_blocks)) / span_blocks
                b = np.nonzero(ok)[0]
                if len(b) == 0:
                    continue
                covered = np.zeros(len(g), bool)
                for k in range(span_blocks):
                    covered[b + k] = True
                cover += int(covered.sum())
                nxt = np.zeros(n, bool)
                nxt[:-1] = ok[1:]
                st.append(r["off"] + b * WIN)
                jit.append(nxt[b])
                mk.append(np.repeat(np.asarray(r["mask"], bool)[None], len(b), 0))
                pa.append(np.full(len(b), pidx[r["pid"]]))
                wt.append(w[b])
            if not st:
                raise RuntimeError(f"selection {self.select} leaves no {name} windows")
            st, mk, pa, jit, wt = map(np.concatenate, (st, mk, pa, jit, wt))
            o = np.argsort(pa, kind="stable")
            st, mk, pa, jit, wt = st[o], mk[o], pa[o], jit[o], wt[o]
            cnt = np.bincount(pa, minlength=len(P))
            first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            s = dict(start=st, mask=mk, jit=jit, first=first, count=cnt, hours=cover * 10 / 3600)
            if apply and (sel.get("weight") or sel.get("balance")):
                s["cw"] = np.cumsum(wt)
                pw = np.add.reduceat(wt, first[cnt > 0]) if (cnt > 0).any() else np.zeros(0)
                pp = float(sel.get("patient_power", 0.0))
                live = np.nonzero(cnt > 0)[0]
                s["pcum"] = np.cumsum(pw ** pp) / (pw ** pp).sum() if pp else None
                s["live"] = live
            self.splits[name] = s
        tr = self.splits["train"]
        self.n_patients = int((tr["count"] > 0).sum())
        self.n_windows = len(tr["start"])
        self.hours = tr["hours"]                     # distinct hours that training windows draw from

    def sample(self, n: int, rng: np.random.Generator, split: str = "train"):
        s = self.splits[split]
        live = np.nonzero(s["count"] > 0)[0]
        if s.get("pcum") is not None:
            p = s["live"][np.minimum(np.searchsorted(s["pcum"], rng.random(n)), len(s["live"]) - 1)]
        else:
            p = live[rng.integers(len(live), size=n)]
        if "cw" in s:
            cw, f, c = s["cw"], s["first"][p], s["count"][p]
            lo = np.where(f > 0, cw[np.maximum(f - 1, 0)], 0.0)
            hi = cw[f + c - 1]
            i = np.clip(np.searchsorted(cw, lo + rng.random(n) * (hi - lo), side="right"), f, f + c - 1)
        else:
            i = s["first"][p] + (rng.random(n) * s["count"][p]).astype(np.int64)
        start = s["start"][i] + np.where(s["jit"][i], rng.integers(0, WIN, size=n), 0)
        idx = start[:, None] + np.arange(self.L)[None]
        x = np.ascontiguousarray(self.X[:, idx].transpose(1, 0, 2))        # [n, 19, L]
        return x, s["mask"][i]


class Loader:
    """Background thread that keeps a few pinned batches ready."""

    def __init__(self, corpus: Corpus, batch: int, seed: int, split: str = "train", depth: int = 6):
        self.c, self.b, self.split = corpus, batch, split
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(depth)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        pin = torch.cuda.is_available()
        while True:
            x, m = self.c.sample(self.b, self.rng, self.split)
            ops = {k: torch.from_numpy(v) for k, v in field_ops(m).items()}
            x = torch.from_numpy(x)
            if pin:
                x, ops = x.pin_memory(), {k: v.pin_memory() for k, v in ops.items()}
            self.q.put((x, ops))

    def next(self, device):
        """-> x [B, 19, L] on device, and the batch's field operators (a dict the Field layer accepts as mask)."""
        x, ops = self.q.get()
        return x.to(device, non_blocking=True).float(), {k: v.to(device, non_blocking=True) for k, v in ops.items()}
