"""Real-EEG ABX banks for eta.

Everything here is real scalp EEG. Each bank holds ABX triplets (X, A, B), as in the ABX
discriminability test of speech representations:
    X, A  two real 10-s windows of the same patient in the same state, >= 30 s apart (two independent
          realisations of the same meaning)
    B     a third such window with ONE meaning changed by a known amount
Roles are assigned to the three windows at random, so temporal proximity favours no role.

Three meaning families, matching the three things a clinical EEG report records (background
state, transient findings, their location):
    state  B = window with its spectrum moved a fraction lambda toward the same patient's other
              state (the patient's own wake/sleep, or eyes-open/closed, spectral ratio; its own phases
              kept, 0.5-40 Hz only). A real other-state window is kept as an endpoint check.
    event  B = window + alpha * (the patient-averaged real IED of ANOTHER patient), alpha in units of
              that IED's natural amplitude relative to background (alpha = 1: a typical IED);
              and the reverse (X, A carry the IED, B does not).
    where  X, A carry the IED; B carries the same IED reflected through the vertex (left <-> right
              and front <-> back: a left-frontal discharge becomes right-occipital). Same waveform,
              same energy; only the location moves.

Data: vepiset (Lin et al., Sci Data 2025; 84 patients, expert IED marks, wake/sleep marks) split
into two disjoint patient halves A/B, and PhysioNet EEGMMIDB baseline runs (eyes open/closed).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.signal.windows import tukey

from . import operators as ops
from . import vepiset as V
from .montage import CH_NAMES_1020
from .snr import background_rms
from . import DATA

FS = V.FS
WIN_S, CTX_S = 10.0, 5.0
L, CTX = int(WIN_S * FS), int(CTX_S * FS)
MIN_SEP_S = 30.0
STATE_LADDER = tuple(float(2.0 ** (k / 2)) for k in range(-6, 1))     # lambda 0.125 .. 1 (half-octave)
AMP_LADDER = tuple(float(2.0 ** (k / 2)) for k in range(-4, 5))       # alpha 0.25 .. 4 (3-dB steps)
PRE_S, POST_S = 0.5, 0.7                       # template span around the IED peak
MIN_IEDS, TOPO_R = 8, 0.6                      # template: >= 8 IEDs whose peak topography agrees (r >= 0.6)
MORPH_BAND = (0.25, 0.5, 40.0, 45.0)           # gain ramps in 0.25-0.5 Hz, flat 0.5-40 Hz, out by 45 Hz
MAX_LOG_POWER_RATIO = float(np.log(20.0))
BANK_DIR = DATA / "eta_banks"

_LEFT = ["Fp1", "F7", "F3", "T7", "C3", "P7", "P3", "O1"]
_RIGHT = ["Fp2", "F8", "F4", "T8", "C4", "P8", "P4", "O2"]
_FRONT = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"]
_BACK = ["O1", "O2", "P7", "P3", "Pz", "P4", "P8"]
_MIR = {**dict(zip(_LEFT, _RIGHT)), **dict(zip(_RIGHT, _LEFT))}
_AP = {**dict(zip(_FRONT, _BACK)), **dict(zip(_BACK, _FRONT))}
MIRROR_PERM = np.array([CH_NAMES_1020.index(_MIR.get(c, c)) for c in CH_NAMES_1020])       # left <-> right
AP_PERM = np.array([CH_NAMES_1020.index(_AP.get(c, c)) for c in CH_NAMES_1020])           # front <-> back
REFLECT_PERM = MIRROR_PERM[AP_PERM]       # the two symmetries of the 10-20 layout: reflection through Cz
LEFT_IDX = np.array([CH_NAMES_1020.index(c) for c in _LEFT])
RIGHT_IDX = np.array([CH_NAMES_1020.index(c) for c in _RIGHT])


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------
# vepiset: windows, templates, halves
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def patient_windows(pid: str) -> dict:
    """IED-free 10-s windows on a 10-s grid, each with 5 s of context on both sides, no IED mark
    within the window +-2 s, one known state throughout, amplitude sanity (vepiset._ok)."""
    d = V.preprocess(pid)
    x, ann = d["x"], d["ann"]
    dur = x.shape[1] / FS
    spans = V.ied_spans(ann)
    changes = sorted(t for t, lab in ann if lab in ("Waking", "Sleeping"))
    out = []
    for t0 in np.arange(CTX_S, dur - WIN_S - CTX_S, WIN_S):
        a, b = t0 - 2.0, t0 + WIN_S + 2.0
        if any(s0 <= b and s1 >= a for s0, s1 in spans):
            continue
        s = V.state_at(ann, t0)
        if s < 0 or any(V.state_at(ann, c) != s for c in changes if t0 < c <= t0 + WIN_S):
            continue
        i0 = int(round(t0 * FS))
        if not V._ok(x[:, i0:i0 + L]):
            continue
        out.append((float(t0), int(s)))
    return {"x": x, "ann": ann, "windows": out}


def window(x: np.ndarray, t0: float) -> np.ndarray:
    i0 = int(round(t0 * FS))
    return np.asarray(x[:, i0:i0 + L], np.float64)


def context(x: np.ndarray, t0: float) -> np.ndarray:
    i0 = int(round(t0 * FS))
    return np.asarray(x[:, i0 - CTX:i0 + L + CTX], np.float64)


def laterality(T: np.ndarray, pk: int, half_w: int = 10) -> float:
    """(L - R) / (L + R) of the RMS over +-50 ms around the peak, homologous electrodes only."""
    a = np.sqrt(np.mean(T[:, pk - half_w:pk + half_w] ** 2, axis=1))
    l, r = a[LEFT_IDX].sum(), a[RIGHT_IDX].sum()
    return float((l - r) / (l + r + 1e-12))


@lru_cache(maxsize=None)
def ied_template(pid: str):
    """The patient's averaged IED (the 'averaged spike' of clinical EEG source imaging).

    Each '!' mark is aligned to the global-field-power peak (1-30 Hz) within +-250 ms; IEDs whose
    peak topography correlates >= 0.6 with the dominant one are averaged (-0.5 .. +0.7 s, Tukey 0.4
    taper), which cancels the background. The template is rescaled so its peak equals the median
    single-IED peak: alpha = 1 is the patient's natural IED amplitude. Returns None if fewer than
    8 consistent IEDs."""
    P = patient_windows(pid)
    x, ann = P["x"], P["ann"]
    marks = sorted(t for t, lab in ann if lab == "!")
    if len(marks) < MIN_IEDS or not P["windows"]:
        return None
    xb = sosfiltfilt(butter(4, [1.0, 30.0], btype="band", fs=FS, output="sos"), x, axis=-1)
    gfp = xb.std(0)
    pre, post, hw = int(PRE_S * FS), int(POST_S * FS), int(0.25 * FS)
    S, topo, peak = [], [], []
    for t in marks:
        c = int(round(t * FS))
        if c - hw - pre < 0 or c + hw + post > x.shape[1]:
            continue
        k = c - hw + int(np.argmax(gfp[c - hw:c + hw]))
        s = np.asarray(x[:, k - pre:k + post], np.float64)
        if np.abs(s).max() > 1000.0:
            continue
        S.append(s)
        topo.append(xb[:, k])
        peak.append(float(np.abs(x[:, k]).max()))
    if len(S) < MIN_IEDS:
        return None
    Tp = np.asarray(topo, np.float64)
    u = np.linalg.svd(Tp, full_matrices=False)[2][0]
    r = np.array([np.corrcoef(t, u)[0, 1] for t in Tp])
    if r.mean() < 0:
        u, r = -u, -r
    keep = r >= TOPO_R
    if keep.sum() < MIN_IEDS:
        return None
    S, peak = np.asarray(S)[keep], np.asarray(peak)[keep]
    taper = tukey(S.shape[-1], 0.4)[None]
    T = ops.car(S.mean(0) * taper)
    rms_src = float(np.median([background_rms(window(x, t0)) for t0, _ in P["windows"]]))
    T_nat = T * (float(np.median(peak)) / float(np.abs(T[:, pre]).max()))
    # residual background: the same average over as many random IED-free snippets
    rng = np.random.default_rng(_seed("sham", pid))
    sham = []
    for t0, _ in (P["windows"][i] for i in rng.integers(0, len(P["windows"]), int(keep.sum()))):
        i = int(round(t0 * FS)) + int(rng.integers(pre, L - post))
        sham.append(np.asarray(x[:, i - pre:i + post], np.float64))
    resid = ops.car(np.mean(sham, 0) * taper) * (float(np.median(peak)) / float(np.abs(T[:, pre]).max()))
    return {"pid": pid, "T": T_nat.astype(np.float32), "pre": pre, "n_used": int(keep.sum()),
            "n_marks": len(marks), "snr_nat": float(np.median(peak) / rms_src),
            "snr_single": (peak / rms_src).astype(np.float32), "rms_src": rms_src,
            "li": laterality(T_nat, pre),
            "topo_change": float(1 - np.corrcoef(T_nat[:, pre], T_nat[REFLECT_PERM, pre])[0, 1]),
            "purity_db": float(20 * np.log10(np.abs(T_nat).max()
                                                                            / (resid.std() + 1e-12)))}


def pairs(ts: list[float]) -> list[tuple[float, float]]:
    return [(a, b) for a in ts for b in ts if abs(b - a) >= MIN_SEP_S]


def by_state(pid: str) -> dict[int, list[float]]:
    W = patient_windows(pid)["windows"]
    return {s: [t for t, ss in W if ss == s] for s in (0, 1)}


@lru_cache(maxsize=None)
def halves(seed: int = 0) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Two disjoint patient halves, stratified by (has an IED template, has both states)."""
    strata: dict[tuple, list] = {}
    for p in V.patients():
        bs = by_state(p)
        key = (ied_template(p) is not None, bool(pairs(bs[0])) and bool(pairs(bs[1])))
        strata.setdefault(key, []).append(p)
    A, B = [], []
    for key in sorted(strata):
        for i, p in enumerate(sorted(strata[key], key=lambda q: _seed(seed, q))):
            (A if i % 2 == 0 else B).append(p)
    return tuple(sorted(A)), tuple(sorted(B))


def patient_index(pid: str) -> int:
    return V.patients().index(pid)


# ---------------------------------------------------------------------------------------------
# State morph (shared by vepiset and EEGMMIDB)
# ---------------------------------------------------------------------------------------------
def mean_psd(segs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    f, P = welch(np.stack(segs), fs=FS, nperseg=int(2 * FS), noverlap=int(FS), axis=-1)
    return f, P.mean(0)


def log_ratio(f: np.ndarray, SA: np.ndarray, SB: np.ndarray) -> np.ndarray:
    """Smoothed log power ratio B/A per channel, band-limited to 0.5-40 Hz and clipped."""
    R = np.log(SB + 1e-12) - np.log(SA + 1e-12)
    k = np.ones(3) / 3.0
    R = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), -1, R)
    R = np.clip(R, -MAX_LOG_POWER_RATIO, MAX_LOG_POWER_RATIO)
    a, b, c, d = MORPH_BAND
    w = np.interp(f, [0, a, b, c, d, f[-1] + 1], [0, 0, 1, 1, 0, 0])
    w = np.where((f > c) & (f < d), 0.5 * (1 + np.cos(np.pi * (f - c) / (d - c))), w)
    return R * w[None]


def morph(ctx: np.ndarray, f: np.ndarray, R: np.ndarray, lams) -> list[np.ndarray]:
    """Multiply the context's spectrum by exp(lam * R / 2) (amplitude), keep its phases, crop the
    central 10 s, re-reference to the common average."""
    n = ctx.shape[-1]
    X = np.fft.rfft(ctx, axis=-1)
    fx = np.fft.rfftfreq(n, 1.0 / FS)
    Rx = np.stack([np.interp(fx, f, r) for r in R])
    return [ops.car(np.fft.irfft(X * np.exp(0.5 * lam * Rx), n=n, axis=-1)[:, CTX:CTX + L]) for lam in lams]


# ---------------------------------------------------------------------------------------------
# Banks (interface used by scripts/embed.py: .name, .keys, .get(key), .meta(), .ch_names, .fs)
# ---------------------------------------------------------------------------------------------
class _Bank:
    ch_names = list(CH_NAMES_1020)
    fs = FS

    def get(self, key):
        return self.V[key]

    def meta(self):
        return self._meta

    def unmanipulated(self) -> np.ndarray:
        return np.concatenate([self.V[k] for k in self.natural_keys], 0)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"V_{k}": v for k, v in self.V.items()}, **{f"M_{k}": v for k, v in self._meta.items()})

    @classmethod
    def load(cls, path: Path, name: str):
        z = np.load(path, allow_pickle=False)
        self = cls.__new__(cls)
        self.name = name
        self.V = {k[2:]: z[k] for k in z.files if k.startswith("V_")}
        self._meta = {k[2:]: z[k] for k in z.files if k.startswith("M_")}
        self.keys = [k for k in cls.key_order(self.V)]
        return self


def triples(ts: list[float], min_sep: float, rng, k: int, reuse: bool = False) -> list[tuple[float, float, float]]:
    """Up to k triples of window times, pairwise >= min_sep apart (disjoint unless reuse), each in a
    random role order."""
    ts = [float(t) for t in rng.permutation(ts)]
    ok = lambda tri: all(abs(a - b) >= min_sep for i, a in enumerate(tri) for b in tri[i + 1:])
    out, used = [], set()
    if reuse:
        from itertools import combinations
        allt = [c for c in combinations(sorted(ts), 3) if ok(c)]
        for i in rng.permutation(len(allt))[:k]:
            out.append(tuple(float(v) for v in rng.permutation(allt[int(i)])))
        return out
    for t1 in ts:
        if len(out) >= k:
            break
        if t1 in used:
            continue
        for t2 in ts:
            if t2 in used or t2 == t1 or abs(t2 - t1) < min_sep:
                continue
            t3s = [t for t in ts if t not in used and t not in (t1, t2) and ok((t1, t2, t))]
            if t3s:
                tri = (t1, t2, t3s[0])
                out.append(tuple(float(v) for v in rng.permutation(tri)))
                used |= set(tri)
                break
    return out


class StateBank(_Bank):
    """State family. x1, x2, x3: three state-A windows of one subject (random roles); m{j}: x3 moved a
    fraction lambda_j toward the subject's state B (log power ratio from the subject's state-A
    windows other than x3 and its state-B windows other than xr); xr: a real state-B window."""
    natural_keys = ("x1", "x2", "x3", "xr")

    @staticmethod
    def key_order(Vd):
        n = sum(1 for k in Vd if k.startswith("m"))
        return ["x1", "x2", "x3"] + [f"m{j}" for j in range(n)] + ["xr"]

    def __init__(self, name: str, subjects: dict, k: int = 4, seed: int = 0, ladder=STATE_LADDER,
                 min_sep: float = MIN_SEP_S, reuse: bool = False):
        """subjects: id -> {'x': signal [C, T], 'windows': {state: [t0, ...]}, 'index': int}."""
        self.name, self.ladder = name, tuple(ladder)
        self.keys = self.key_order({f"m{j}": 0 for j in range(len(ladder))})
        V_ = {key: [] for key in self.keys}
        meta = {"subject": [], "state": [], "t1": [], "t2": [], "t3": [], "t_real": []}
        for sid in sorted(subjects):
            S = subjects[sid]
            x, bs = S["x"], S["windows"]
            rng = np.random.default_rng(_seed(name, sid, seed))
            for A, B in ((0, 1), (1, 0)):
                if not bs[B]:
                    continue
                for t1, t2, t3 in triples(bs[A], min_sep, rng, k, reuse):
                    tr = float(bs[B][int(rng.integers(len(bs[B])))])
                    restA = [window(x, t) for t in bs[A] if t != t3]
                    restB = [window(x, t) for t in bs[B] if t != tr] or [window(x, tr)]
                    f, SA = mean_psd(restA)
                    _, SB = mean_psd(restB)
                    R = log_ratio(f, SA, SB)
                    for key, t in (("x1", t1), ("x2", t2), ("x3", t3), ("xr", tr)):
                        V_[key].append(window(x, t))
                    for j, m in enumerate(morph(context(x, t3), f, R, self.ladder)):
                        V_[f"m{j}"].append(m)
                    meta["subject"].append(S["index"])
                    meta["state"].append(A)
                    for key, t in (("t1", t1), ("t2", t2), ("t3", t3), ("t_real", tr)):
                        meta[key].append(t)
        self.V = {key: np.stack(v).astype(np.float32) for key, v in V_.items()}
        self._meta = {key: np.asarray(v) for key, v in meta.items()}


class EventBank(_Bank):
    """Event and where families. b1, b2, b3: three IED-free windows of a target patient in one state,
    pairwise >= 30 s apart (random roles). For each alpha_j: e1_j, e2_j, e3_j = b1, b2, b3 + alpha_j x T
    (T = the averaged IED of another patient, at an independent random time in each window, scaled by
    that window's background RMS / the source background RMS, so alpha = 1 keeps its natural SNR);
    w3_j = b3 + alpha_j x reflect(T) at the same time as in e3_j."""
    natural_keys = ("b1", "b2", "b3")

    @staticmethod
    def key_order(Vd):
        n = sum(1 for k in Vd if k.startswith("w3_"))
        return ["b1", "b2", "b3"] + [f"{p}_{j}" for p in ("e1", "e2", "e3", "w3") for j in range(n)]

    def __init__(self, name: str, pids, k_targets: int = 7, seed: int = 0, ladder=AMP_LADDER):
        self.name, self.ladder = name, tuple(ladder)
        self.keys = self.key_order({f"w3_{j}": 0 for j in range(len(ladder))})
        tpls = {p: ied_template(p) for p in pids}
        tpls = {p: t for p, t in tpls.items() if t is not None}
        has3 = lambda p, s: len(triples(by_state(p)[s], MIN_SEP_S, np.random.default_rng(0), 1)) > 0
        targets = [p for p in pids if has3(p, 0) or has3(p, 1)]
        V_ = {key: [] for key in self.keys}
        meta = {"src": [], "tgt": [], "state": [], "li": [], "topo_change": [], "snr_nat": [],
                "t1": [], "t2": [], "t3": [], "pk1": [], "pk2": [], "pk3": []}
        for src in sorted(tpls):
            tp = tpls[src]
            T, pre = tp["T"].astype(np.float64), tp["pre"]
            rng = np.random.default_rng(_seed(name, src, seed))
            cands = [p for p in targets if p != src]
            for tgt in rng.choice(cands, min(k_targets, len(cands)), replace=False):
                tgt = str(tgt)
                st = [s for s in (0, 1) if has3(tgt, s)]
                s = int(st[int(rng.integers(len(st)))])
                t1, t2, t3 = triples(by_state(tgt)[s], MIN_SEP_S, rng, 1)[0]
                x = patient_windows(tgt)["x"]
                bw = [window(x, t) for t in (t1, t2, t3)]
                pks = [int(rng.integers(int(0.2 * L), int(0.8 * L))) for _ in range(3)]
                for i, b in enumerate(bw):
                    V_[f"b{i + 1}"].append(b)
                for j, a in enumerate(self.ladder):
                    for i, (b, pk) in enumerate(zip(bw, pks)):
                        ev = a * (background_rms(b) / tp["rms_src"]) * T
                        V_[f"e{i + 1}_{j}"].append(ops.insert_event(b, ev, pk - pre))
                        if i == 2:
                            V_[f"w3_{j}"].append(ops.insert_event(b, ev[REFLECT_PERM], pk - pre))
                meta["src"].append(patient_index(src))
                meta["tgt"].append(patient_index(tgt))
                meta["state"].append(s)
                meta["li"].append(tp["li"])
                meta["topo_change"].append(tp["topo_change"])
                meta["snr_nat"].append(tp["snr_nat"])
                for key, v in (("t1", t1), ("t2", t2), ("t3", t3), ("pk1", pks[0]), ("pk2", pks[1]), ("pk3", pks[2])):
                    meta[key].append(v)
        self.V = {key: np.stack(v).astype(np.float32) for key, v in V_.items()}
        self._meta = {key: np.asarray(v) for key, v in meta.items()}


def vepiset_subjects(pids) -> dict:
    return {p: {"x": patient_windows(p)["x"], "windows": by_state(p), "index": patient_index(p)} for p in pids}


# ---------------------------------------------------------------------------------------------
# EEGMMIDB eyes open / closed (second state contrast, second site)
# ---------------------------------------------------------------------------------------------
MMI_T0 = (5.0, 15.0, 25.0, 35.0, 45.0)
MMI_CACHE = DATA / "eegmmidb_eoec_200hz.npz"


def mmi_subjects() -> list[int]:
    """The Study 1 EEGMMIDB subjects: those in the Study 1 cache (subjects 1-20) once it exists, so
    downloading more of the cohort (Study 2) cannot change Study 1's subject set or halves."""
    if MMI_CACHE.exists():
        return sorted(int(k[1:]) for k in np.load(MMI_CACHE).files)
    root = Path.home() / "mne_data" / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
    return sorted(int(d.name[1:]) for d in root.glob("S*")
                  if (d / f"{d.name}R01.edf").exists() and (d / f"{d.name}R02.edf").exists())


def mmi_halves(seed: int = 0) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Two disjoint subject halves of the cached EEGMMIDB subjects (hash order, alternating)."""
    subs = sorted(mmi_subjects(), key=lambda s: _seed(seed, "mmi", s))
    return tuple(sorted(subs[0::2])), tuple(sorted(subs[1::2]))


def mmi_data() -> dict:
    """{subject: [C, T] eyes-open run followed by the eyes-closed run} from the local cache only."""
    if MMI_CACHE.exists():
        z = np.load(MMI_CACHE)
        return {int(k[1:]): {"EO": z[k][0], "EC": z[k][1]} for k in z.files}
    from .eegmmidb import load_eegmmidb
    subs = mmi_subjects()
    d = load_eegmmidb(subs)
    n = min(min(v["EO"].shape[1], v["EC"].shape[1]) for v in d.values())
    np.savez(MMI_CACHE, **{f"s{s}": np.stack([d[s]["EO"][:, :n], d[s]["EC"][:, :n]]).astype(np.float32) for s in d})
    return mmi_data()


def mmi_state_subjects() -> dict:
    """Each subject's two runs concatenated with a 20-s gap, so both conditions live in one signal
    and the vepiset StateBank code applies unchanged (state 0 = eyes open, 1 = eyes closed)."""
    out = {}
    for s, d in mmi_data().items():
        eo, ec = d["EO"], d["EC"]
        off = eo.shape[1] / FS + 20.0
        x = np.concatenate([eo, np.zeros((eo.shape[0], int(20 * FS)), np.float32), ec], 1)
        ok = lambda sig, t: (t + WIN_S + CTX_S) * FS <= sig.shape[1] and V._ok(window(sig, t))
        out[s] = {"x": x, "index": s,
                  "windows": {0: [t for t in MMI_T0 if ok(eo, t)], 1: [t + off for t in MMI_T0 if ok(ec, t)]}}
    return out


class NaturalBank(_Bank):
    """Unmanipulated windows with labels, for external criteria (EEGMMIDB eyes open/closed)."""
    natural_keys = ("x0",)

    @staticmethod
    def key_order(Vd):
        return ["x0"]

    def __init__(self, name: str, subjects: dict):
        self.name, self.keys = name, ["x0"]
        W, meta = [], {"subject": [], "state": [], "t0": []}
        for sid in sorted(subjects):
            S = subjects[sid]
            for s in (0, 1):
                for t in S["windows"][s]:
                    W.append(window(S["x"], t))
                    meta["subject"].append(S["index"])
                    meta["state"].append(s)
                    meta["t0"].append(t)
        self.V = {"x0": np.stack(W).astype(np.float32)}
        self._meta = {k: np.asarray(v) for k, v in meta.items()}


# ---------------------------------------------------------------------------------------------
BANKS = ("state_A", "state_B", "event_A", "event_B", "mmi_state", "mmi_nat")


def make_bank(name: str, cache: bool = True):
    f = BANK_DIR / f"{name}.npz"
    cls = {"state": StateBank, "event": EventBank, "mmi_state": StateBank, "mmi_nat": NaturalBank}
    kind = "mmi_state" if name == "mmi_state" else "mmi_nat" if name == "mmi_nat" else name.split("_")[0]
    if cache and f.exists():
        return cls[kind].load(f, name)
    A, B = halves()
    half = {"A": A, "B": B}
    if name in ("state_A", "state_B"):
        bank = StateBank(name, vepiset_subjects(half[name[-1]]))
    elif name in ("event_A", "event_B"):
        bank = EventBank(name, half[name[-1]])
    elif name == "mmi_state":
        bank = StateBank(name, mmi_state_subjects(), k=3, min_sep=10.0, reuse=True)
    elif name == "mmi_nat":
        bank = NaturalBank(name, mmi_state_subjects())
    else:
        raise ValueError(name)
    if cache:
        bank.save(f)
    return bank
