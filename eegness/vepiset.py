"""The vepiset IED dataset: real clinical EEG with expert-marked IEDs.

Lin N. et al., "An EEG dataset for interictal epileptiform discharge with spatial distribution
information", Scientific Data 12:229 (2025); Figshare doi:10.6084/m9.figshare.28069568 (v2), CC BY.
84 patients x 20 min continuous scalp EEG (19 10-20 channels + auxiliaries, 500 Hz), expert-marked
interictal epileptiform discharges (IEDs) and wake/sleep annotations.

IEDBank: natural 10-s windows, IED-positive (centred on a marked IED, +-2 s jitter) and IED-negative
(no mark within the window +-1 s); meta = patient, label, state, region. These are the windows of the
natural-window criteria R_IED and R_region; eegness/abxbanks.py builds the eta banks from the same recordings.
"""
from __future__ import annotations
import numpy as np
from . import DATA
from . import operators as ops
from .montage import CH_NAMES_1020


ROOT = DATA / "vepiset"


MAT_DIR = ROOT / "MAT_Files"


PREP_DIR = ROOT / "prep200"


FS_RAW, FS = 500, 200


WIN = 10.0


SRC_CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
          "Fz", "Cz", "Pz", "PG1", "PG2", "A1", "A2", "ECG1", "ECG2", "EMG1", "EMG2", "EMG3", "EMG4"]


RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


# ---------------------------------------------------------------------------------------------
# Loading and preprocessing
# ---------------------------------------------------------------------------------------------
def patients() -> list[str]:
    return sorted(p.stem for p in MAT_DIR.glob("*.mat"))


def epoch_regions() -> dict[str, list[tuple[int, int, int]]]:
    """From the zip index (file names of the dataset's 4-s epochs): patient -> [(start, end, region)]
    in 500-Hz samples, IED epochs only."""
    out: dict[str, list] = {}
    for line in (ROOT / "zip_index.tsv").read_text().splitlines():
        name = line.split("\t")[0]
        if not name.endswith(".npy") or "Non-IED" in name:
            continue
        stem = name.rsplit("/", 1)[1][:-4]
        pid, a, b, _fs, lab = stem.replace("__", "_").split("_")
        out.setdefault(pid, []).append((int(a), int(b), int(lab)))
    return out


def read_annotations(mat: dict) -> list[tuple[float, str]]:
    """[(time_s, label)] from the MAT variable `events` (char rows: time in s, code, label; labels
    '!', '!start', '!end', 'Waking', 'Sleeping')."""
    ev = mat.get("events")
    if ev is None or np.size(ev) == 0:
        return []
    ev = np.atleast_2d(ev)
    return [(float(str(r[0]).strip()), str(r[2]).strip()) for r in ev]


def preprocess(pid: str) -> dict:
    """19 ch (10-20, CH_NAMES_1020 order), µV, 0.5 Hz high-pass + 50 Hz notch, 200 Hz, CAR. Cached."""
    f = PREP_DIR / f"{pid}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {"x": z["x"], "ann": list(map(tuple, z["ann"]))}
    from scipy.io import loadmat
    from scipy.signal import butter, iirnotch, filtfilt, resample_poly, sosfiltfilt
    mat = loadmat(MAT_DIR / f"{pid}.mat")
    raw = np.asarray(mat["eeg_data"], np.float64) * 1e6
    names = [RENAME.get(c, c) for c in SRC_CH]
    x = raw[[names.index(c) for c in CH_NAMES_1020]]
    x = sosfiltfilt(butter(4, 0.5, btype="highpass", fs=FS_RAW, output="sos"), x, axis=-1)
    b, a = iirnotch(50.0, 30.0, fs=FS_RAW)
    x = filtfilt(b, a, x, axis=-1)
    x = ops.car(resample_poly(x, 2, 5, axis=-1)).astype(np.float32)
    ann = read_annotations(mat)
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, ann=np.array(ann, dtype=object))
    return {"x": x, "ann": ann}


def state_at(ann, t: float) -> int:
    """0 wake, 1 sleep, -1 unknown: the most recent state label at or before t."""
    s = -1
    for tt, lab in sorted((a for a in ann if a[1] in ("Waking", "Sleeping")), key=lambda a: a[0]):
        if tt <= t:
            s = 0 if lab == "Waking" else 1
    return s


def ied_spans(ann) -> list[tuple[float, float]]:
    """IED marks as time spans: '!' -> (t, t); '!start' .. '!end' -> (t0, t1)."""
    spans, open_t = [], None
    for t, lab in sorted(ann, key=lambda a: a[0]):
        if lab == "!":
            spans.append((t, t))
        elif lab == "!start":
            open_t = t
        elif lab == "!end" and open_t is not None:
            spans.append((open_t, t))
            open_t = None
    return spans


def _ok(w) -> bool:
    sd = w.std(-1)
    return bool(sd.min() >= 0.5 and np.abs(w).max() <= 1000.0)


def extract_windows(pid: str, max_pos: int = 12, max_neg: int = 24, seed: int = 0) -> list[dict]:
    """IED-positive and IED-negative 10-s windows of one recording. A state mark
    ('Waking'/'Sleeping') starts a period; before a recording's first mark the state is unknown and the
    window is not used."""
    d = preprocess(pid)
    x, ann = d["x"], d["ann"]
    T, L = x.shape[-1], int(WIN * FS)
    dur = T / FS
    spans = ied_spans(ann)
    marks = np.array([t for s in spans for t in s]) if spans else np.zeros(0)
    state_changes = sorted(t for t, lab in ann if lab in ("Waking", "Sleeping"))
    rng = np.random.default_rng([seed, int.from_bytes(pid.encode()[-4:], "little")])
    regions = epoch_regions().get(pid, [])

    def region_at(t):
        s = int(round(t * FS_RAW))
        for a, b, r in regions:
            if a <= s < b:
                return r
        return 0

    def constant_state(t0, t1):
        s0 = state_at(ann, t0)
        return s0 >= 0 and all(state_at(ann, c) == s0 for c in state_changes if t0 < c <= t1)

    out, taken = [], []
    order = rng.permutation(len(spans))
    for k in order:                                   # IED-positive windows
        if sum(o["label"] for o in out) >= max_pos:
            break
        t_ied = spans[k][0]
        c = t_ied + rng.uniform(-2.0, 2.0)
        t0 = c - WIN / 2
        if t0 < 5.0 or t0 + WIN > dur - 5.0 or not constant_state(t0, t0 + WIN):
            continue
        if any(abs(t0 - u) < WIN for u in taken):
            continue
        i0 = int(round(t0 * FS))
        w = x[:, i0:i0 + L]
        if not _ok(w):
            continue
        taken.append(t0)
        out.append({"x": w, "label": 1, "t0": t0, "state": state_at(ann, t0), "region": region_at(t_ied)})
    grid = [t0 for t0 in np.arange(5.0, dur - 5.0 - WIN, WIN)]
    cand = {0: [], 1: []}
    for t0 in grid:                                    # IED-negative windows
        if len(marks) and np.any((marks > t0 - 1.0) & (marks < t0 + WIN + 1.0)):
            continue
        if any(a < t0 + WIN + 1.0 and b > t0 - 1.0 for a, b in spans):
            continue
        if not constant_state(t0, t0 + WIN) or any(abs(t0 - u) < WIN for u in taken):
            continue
        cand[state_at(ann, t0)].append(t0)
    good = {s: [t0 for t0 in rng.permutation(ts) if _ok(x[:, int(round(t0 * FS)):int(round(t0 * FS)) + L])]
            for s, ts in cand.items()}
    n0 = min(len(good[0]), max(max_neg // 2, max_neg - len(good[1])))     # balanced where possible
    n1 = min(len(good[1]), max_neg - n0)
    for s, n in ((0, n0), (1, n1)):
        for t0 in sorted(good[s][:n]):
            i0 = int(round(t0 * FS))
            out.append({"x": x[:, i0:i0 + L], "label": 0, "t0": float(t0), "state": s, "region": 0})
    return out


# ---------------------------------------------------------------------------------------------
# Banks (same interface as eta2.LadderBank: .keys, .get(key), .meta(), .ch_names, .fs)
# ---------------------------------------------------------------------------------------------
class IEDBank:
    def __init__(self, seed: int = 0):
        self.fs, self.ch_names, self.keys = FS, list(CH_NAMES_1020), ["x0"]
        W, meta = [], {"subject": [], "label": [], "state": [], "region": [], "t0": []}
        self.pids = patients()
        for i, pid in enumerate(self.pids):
            for w in extract_windows(pid, seed=seed):
                W.append(w["x"])
                meta["subject"].append(i)
                for k in ("label", "state", "region", "t0"):
                    meta[k].append(w[k])
        self.X = np.stack(W).astype(np.float32)
        self._meta = {k: np.asarray(v) for k, v in meta.items()}

    def get(self, key):
        return self.X

    def meta(self):
        return self._meta
