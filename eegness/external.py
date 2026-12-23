"""Study 2 data: LEMON (new centre) and EEGMMIDB-new (new subjects).

Each subject becomes the same structure Study 1 uses for EEGMMIDB ({'x': signal [19, T] in uV at
200 Hz, CAR; 'windows': {0: eyes-open starts, 1: eyes-closed starts}; 'index': int}), so the
Study 1 bank classes (abxbanks.StateBank, abxbanks.NaturalBank) apply unchanged.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import DATA, abxbanks
from . import vepiset as V
from .montage import CH_NAMES_1020, interpolate_missing

FS = abxbanks.FS
LEMON_DIR = DATA / "lemon_s3"
CACHE = DATA / "study2"
BLOCK_OFFSETS = (6.0, 16.0, 26.0, 36.0)      # window starts within each 1-min block (prereg D1)
NATURAL_OFFSET = 16.0                         # the natural window of each block
GAP_S = 20.0                                  # zeros between the EO and EC signals (never windowed)
EDGE_S = 0.5


def sha_halves(ids) -> tuple[tuple, tuple]:
    """Sorted by SHA-256 of the ID string, assigned alternately to A and B (prereg D1, D2)."""
    o = sorted(ids, key=lambda i: hashlib.sha256(str(i).encode()).hexdigest())
    return tuple(sorted(o[0::2], key=str)), tuple(sorted(o[1::2], key=str))


# ------------------------------------------------------------------------------------- LEMON
def _expected_sizes() -> dict:
    """File sizes from the provider's S3 listing (list1.xml), so partial downloads are never used."""
    s = (LEMON_DIR / "list1.xml").read_text()
    keys = re.findall(r"<Key>([^<]+)</Key>", s)
    sizes = [int(v) for v in re.findall(r"<Size>(\d+)</Size>", s)]
    return {k.rsplit("/", 1)[-1]: n for k, n in zip(keys, sizes)}


def lemon_ids() -> list[str]:
    exp = _expected_sizes()
    ids = sorted({m.group(1) for p in LEMON_DIR.glob("sub-*_E?.set") if (m := re.match(r"(sub-\d+)_E[CO]\.set", p.name))})

    def complete(i):
        fs = [f"{i}_{c}.{e}" for c in ("EC", "EO") for e in ("set", "fdt")]
        return all((LEMON_DIR / f).exists() and (LEMON_DIR / f).stat().st_size == exp.get(f, -1) for f in fs)
    return [i for i in ids if complete(i)]


def _read_lemon(path: Path):
    """-> (x [19, T] uV at 200 Hz CAR, block boundaries in s, n_missing) or None if excluded."""
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_eeglab(str(path), preload=True)
    up = {c.upper(): c for c in raw.ch_names}
    keep = np.array([c.upper() in up for c in CH_NAMES_1020])
    if (~keep).sum() > 3:
        return None
    fs0 = raw.info["sfreq"]
    bnd = sorted(float(a["onset"]) for a in raw.annotations if "boundary" in a["description"].lower())
    dur = raw.n_times / fs0
    data = np.zeros((len(CH_NAMES_1020), raw.n_times))
    picks = [up[c.upper()] for c, k in zip(CH_NAMES_1020, keep) if k]
    data[keep] = raw.get_data(picks=picks) * 1e6
    if not keep.all():
        data = interpolate_missing(data, keep)
    from scipy.signal import resample_poly
    from fractions import Fraction
    fr = Fraction(FS / fs0).limit_denominator(1000)
    x = resample_poly(data, fr.numerator, fr.denominator, axis=-1)
    x = x - x.mean(0, keepdims=True)                                   # CAR
    edges = [0.0] + [b for b in bnd if 0.0 < b < dur] + [dur]
    return x.astype(np.float32), edges, int((~keep).sum())


def _block_windows(edges, offsets, x, t_shift: float = 0.0) -> list[float]:
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        for o in offsets:
            t = a + o
            if t - abxbanks.CTX_S >= a + EDGE_S and t + abxbanks.WIN_S + abxbanks.CTX_S <= b - EDGE_S:
                if V._ok(abxbanks.window(x, t)):
                    out.append(round(t + t_shift, 4))
    return out


@lru_cache(maxsize=1)
def lemon_subjects() -> tuple[dict, dict, dict]:
    """(state subjects for StateBank, natural subjects for NaturalBank, exclusions {id: reason})."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "lemon_200hz.npz"
    if not f.exists():
        store, excl = {}, {}
        for sid in lemon_ids():
            parts = {}
            for c in ("EO", "EC"):
                try:
                    r = _read_lemon(LEMON_DIR / f"{sid}_{c}.set")
                except Exception as e:                                  # unreadable file
                    r = None
                    excl[sid] = f"{c}: unreadable ({type(e).__name__})"
                if r is None:
                    excl.setdefault(sid, f"{c}: > 3 of the 19 10-20 channels missing")
                    break
                if r[0].shape[1] / FS < 360.0:
                    excl[sid] = f"{c}: shorter than 6 min"
                    break
                parts[c] = r
            if sid in excl:
                continue
            store[f"{sid}|EO"], store[f"{sid}|EC"] = parts["EO"][0], parts["EC"][0]
            store[f"{sid}|EO|edges"] = np.asarray(parts["EO"][1])
            store[f"{sid}|EC|edges"] = np.asarray(parts["EC"][1])
            store[f"{sid}|nmiss"] = np.asarray([parts["EO"][2], parts["EC"][2]])
        np.savez(f, **store, _excluded=np.asarray([f"{k}\t{v}" for k, v in sorted(excl.items())]))
    z = np.load(f)
    excl = dict(s.split("\t") for s in z["_excluded"]) if len(z["_excluded"]) else {}
    ids = sorted({k.split("|")[0] for k in z.files if k.endswith("|EO")})
    state, nat = {}, {}
    for i, sid in enumerate(ids):
        eo, ec = z[f"{sid}|EO"], z[f"{sid}|EC"]
        off = eo.shape[1] / FS + GAP_S
        x = np.concatenate([eo, np.zeros((19, int(GAP_S * FS)), np.float32), ec], 1)
        w0 = _block_windows(list(z[f"{sid}|EO|edges"]), BLOCK_OFFSETS, eo)
        w1 = _block_windows(list(z[f"{sid}|EC|edges"]), BLOCK_OFFSETS, ec, off)
        n0 = _block_windows(list(z[f"{sid}|EO|edges"]), (NATURAL_OFFSET,), eo)
        n1 = _block_windows(list(z[f"{sid}|EC|edges"]), (NATURAL_OFFSET,), ec, off)
        idx = 20000 + int(sid.split("-")[1]) % 100000
        state[sid] = {"x": x, "index": idx, "windows": {0: w0, 1: w1}}
        nat[sid] = {"x": x, "index": idx, "windows": {0: n0, 1: n1}}
    return state, nat, excl


# ----------------------------------------------------------------------------- EEGMMIDB-new
def mmi_new_ids() -> list[int]:
    import mne
    from mne.datasets import eegbci
    mne.set_log_level("ERROR")
    used = set(abxbanks.mmi_subjects())
    out = []
    root = Path.home() / "mne_data"
    for s in range(1, 110):
        if s in used:
            continue
        ok = True
        for run in (1, 2):
            p = root / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / f"S{s:03d}" / f"S{s:03d}R{run:02d}.edf"
            if not p.exists():
                ok = False
                break
            raw = mne.io.read_raw_edf(str(p), preload=False)
            if raw.info["sfreq"] != 160 or len(raw.ch_names) != 64 or raw.n_times / 160 < 59:
                ok = False
                break
        if ok:
            out.append(s)
    return out


@lru_cache(maxsize=1)
def mmi_new_subjects() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "eegmmidb_new_200hz.npz"
    if not f.exists():
        from .eegmmidb import load_eegmmidb
        d = load_eegmmidb(mmi_new_ids())
        np.savez(f, **{f"s{s}|{c}": d[s][c].astype(np.float32) for s in d for c in ("EO", "EC")})
    z = np.load(f)
    out = {}
    for s in sorted({int(k.split("|")[0][1:]) for k in z.files}):
        eo, ec = z[f"s{s}|EO"], z[f"s{s}|EC"]
        off = eo.shape[1] / FS + GAP_S
        x = np.concatenate([eo, np.zeros((19, int(GAP_S * FS)), np.float32), ec], 1)
        ok = lambda sig, t: (t + abxbanks.WIN_S + abxbanks.CTX_S) * FS <= sig.shape[1] and V._ok(abxbanks.window(sig, t))
        out[s] = {"x": x, "index": 30000 + s,
                  "windows": {0: [t for t in abxbanks.MMI_T0 if ok(eo, t)], 1: [t + off for t in abxbanks.MMI_T0 if ok(ec, t)]}}
    return out


# ------------------------------------------------------------------------------------ banks
BANKS = ("lemon_state", "lemon_nat", "mmi2_state", "mmi2_nat")
BANK_DIR = DATA / "study2_banks"


def make_bank(name: str, cache: bool = True):
    f = BANK_DIR / f"{name}.npz"
    cls = abxbanks.StateBank if name.endswith("_state") else abxbanks.NaturalBank
    if cache and f.exists():
        return cls.load(f, name)
    if name == "lemon_state":
        bank = abxbanks.StateBank(name, lemon_subjects()[0], k=2, min_sep=30.0, reuse=False)
    elif name == "lemon_nat":
        bank = abxbanks.NaturalBank(name, lemon_subjects()[1])
    elif name == "mmi2_state":
        bank = abxbanks.StateBank(name, mmi_new_subjects(), k=3, min_sep=10.0, reuse=True)
    elif name == "mmi2_nat":
        bank = abxbanks.NaturalBank(name, mmi_new_subjects())
    elif name == "tusz_nat":                     # Addendum A windows, cut on the server (scripts/tusz_extract.py)
        z = np.load(CACHE / "tusz_windows.npz")
        bank = abxbanks.NaturalBank.__new__(abxbanks.NaturalBank)
        bank.name, bank.keys = name, ["x0"]
        bank.V = {"x0": z["X"].astype(np.float32)}
        bank._meta = {"subject": z["patient"], "state": z["label"], "t0": z["t0"], "event": z["event"], "rec": z["rec"]}
    else:
        raise ValueError(name)
    if cache:
        BANK_DIR.mkdir(parents=True, exist_ok=True)
        bank.save(f)
    return bank


def halves(name: str) -> tuple[tuple, tuple]:
    """Halves of subject *indices* for a Study 2 bank (LEMON by original ID, EEGMMIDB by number)."""
    if name.startswith("lemon"):
        st = lemon_subjects()[0]
        A, B = sha_halves(list(st))
        return tuple(st[s]["index"] for s in A), tuple(st[s]["index"] for s in B)
    A, B = sha_halves([str(s) for s in mmi_new_subjects()])
    return tuple(30000 + int(s) for s in A), tuple(30000 + int(s) for s in B)
