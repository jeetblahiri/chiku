"""A known-answer testbed: synthetic scalp EEG from the generative model the study rests on,
x = A[L(s_bg + s_ev) + a] + n, with every latent recorded, so that what a model learns can be checked against
ground truth and the theory's predictions (event rate pi, pooling, objective weighting) tested directly.

  s_bg  six cortical sources (frontal, left/right central, left/right parietal, occipital), each an AR(2)
        oscillator mixture plus 1/f noise whose parameters are set by a vigilance state:
          0 eyes-closed wake   10-Hz occipital/parietal alpha
          1 eyes-open wake     alpha attenuated, more beta
          2 drowsy             alpha drop-out, 5-6 Hz theta
          3 N2 sleep           delta plus 13-Hz central spindle bursts
  s_ev  focal transients at rate pi per second, of K_ev morphologies (spike, sharp wave, spike-and-wave,
        polyspike), at one of M_loc focal sites; each has a narrow lead field
  L     smooth volume conduction: a Gaussian kernel in angle on the unit sphere (sources broad, events focal)
  a     blinks (eyes-open only), muscle bursts on the temporal chain, electrode pops
  n     1 uV white sensor noise
Amplitudes are in uV and the 19 channels follow the eta order, so a SynthCorpus drops into chiku.train
(--cache synth:pi=0.05,states=0123) and every model trains on it unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .physics import CH19, position

FS = 200
SRC = {"frontal": (0.0, 0.75, 0.66), "c_left": (-0.72, 0.05, 0.69), "c_right": (0.72, 0.05, 0.69),
       "p_left": (-0.55, -0.62, 0.55), "p_right": (0.55, -0.62, 0.55), "occipital": (0.0, -0.95, 0.30)}
LOCS = {"F7": (-0.76, 0.62, -0.17), "F8": (0.76, 0.62, -0.17), "T7": (-0.98, 0.0, -0.16),
        "T8": (0.98, 0.0, -0.16), "C3": (-0.74, 0.04, 0.67), "C4": (0.74, 0.05, 0.66),
        "P7": (-0.78, -0.62, -0.08), "P8": (0.78, -0.62, -0.08)}
EVENTS = ("spike", "sharp", "spike_wave", "polyspike")
STATES = ("EC", "EO", "DROWSY", "N2")
# per state: list of (source, freq Hz, pole radius, amplitude uV); plus 1/f amplitude
RHYTHMS = {
    0: [("occipital", 10.0, 0.990, 30), ("p_left", 10.0, 0.985, 18), ("p_right", 10.0, 0.985, 18),
        ("frontal", 20.0, 0.97, 4)],
    1: [("occipital", 10.0, 0.97, 7), ("c_left", 20.0, 0.97, 6), ("c_right", 20.0, 0.97, 6),
        ("frontal", 22.0, 0.96, 6)],
    2: [("frontal", 5.5, 0.985, 18), ("c_left", 6.0, 0.985, 14), ("c_right", 6.0, 0.985, 14),
        ("occipital", 9.0, 0.96, 5)],
    3: [("frontal", 1.5, 0.995, 45), ("c_left", 1.2, 0.995, 35), ("c_right", 1.2, 0.995, 35),
        ("occipital", 2.0, 0.99, 20)],
}


def _sphere(names_xyz):
    p = np.asarray(names_xyz, float)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


_EPOS = _sphere([position(c) for c in CH19])                                   # [19, 3]


def lead(src_xyz, width):
    """Gaussian-in-angle lead field [19] for a source at src_xyz, zero-mean over channels' average reference."""
    s = np.asarray(src_xyz, float)
    s = s / np.linalg.norm(s)
    ang = np.arccos(np.clip(_EPOS @ s, -1, 1))
    g = np.exp(-0.5 * (ang / width) ** 2)
    return g / g.max()


L_SRC = {k: lead(v, 0.55) for k, v in SRC.items()}
L_LOC = {k: lead(v, 0.30) for k, v in LOCS.items()}


def template(kind, rng):
    t = np.arange(int(0.6 * FS)) / FS
    w = lambda c, s: np.exp(-0.5 * ((t - c) / s) ** 2)
    if kind == "spike":
        y = -w(0.10, 0.012) + 0.35 * w(0.13, 0.03)
    elif kind == "sharp":
        y = -w(0.10, 0.030) + 0.25 * w(0.16, 0.05)
    elif kind == "spike_wave":
        y = -w(0.10, 0.012) + 0.6 * w(0.26, 0.07)
    else:                                                                       # polyspike
        y = -(w(0.08, 0.008) + w(0.11, 0.008) + w(0.14, 0.008)) + 0.4 * w(0.25, 0.06)
    return y * rng.uniform(0.8, 1.25)


def ar2(n, f, r, rng):
    th = 2 * np.pi * f / FS
    return lfilter([1.0], [1.0, -2 * r * np.cos(th), r * r], rng.standard_normal(n))


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    return np.fft.irfft(X, n)


def window(T, state, pi, rng, events=EVENTS, locs=tuple(LOCS), ev_amp=(60, 120), artefacts=True):
    """One window [19, T] uV and its latents: state, list of (onset_s, type, loc), artefact list."""
    x = np.zeros((19, T))
    for src, f, r, a in RHYTHMS[state]:
        s = ar2(T + 400, f * rng.uniform(0.93, 1.07), r, rng)[400:]
        x += np.outer(L_SRC[src], s / (s.std() + 1e-9) * a * rng.uniform(0.8, 1.2))
    for src in SRC:
        s = pink(T, rng)
        x += np.outer(L_SRC[src], s / (s.std() + 1e-9) * 6.0)
    if state == 3:                                                              # spindles
        for _ in range(rng.poisson(T / FS / 6)):
            on = rng.integers(0, max(1, T - 200))
            n = int(rng.uniform(0.6, 1.2) * FS)
            tt = np.arange(min(n, T - on)) / FS
            sp = np.sin(2 * np.pi * 13 * tt) * np.sin(np.pi * tt / tt[-1] if len(tt) > 1 else 1) * 25
            x[:, on:on + len(tt)] += np.outer(L_SRC["c_left"] + L_SRC["c_right"], sp) * 0.5
    ev = []
    for _ in range(rng.poisson(pi * T / FS)):
        k, l = events[rng.integers(len(events))], locs[rng.integers(len(locs))]
        y = template(k, rng) * rng.uniform(*ev_amp)
        on = int(rng.integers(0, T - len(y)))
        x[:, on:on + len(y)] += np.outer(L_LOC[l], y)
        ev.append((on / FS, k, l))
    art = []
    if artefacts:
        fp = np.array([1.0 if c in ("Fp1", "Fp2") else 0.35 if c in ("F7", "F3", "Fz", "F4", "F8") else 0.0
                       for c in CH19])
        if state == 1:
            for _ in range(rng.poisson(T / FS * 0.3)):
                on = int(rng.integers(0, T - 80))
                tt = np.arange(80) / FS
                x[:, on:on + 80] += np.outer(fp, 120 * np.exp(-0.5 * ((tt - 0.2) / 0.06) ** 2))
                art.append(("blink", on / FS))
        if rng.random() < 0.15:
            tm = np.array([1.0 if c in ("T7", "T8", "F7", "F8") else 0.0 for c in CH19])
            on = int(rng.integers(0, T - FS))
            b = lfilter([1, -0.5], [1], rng.standard_normal(FS)) * 15
            x[:, on:on + FS] += np.outer(tm * rng.uniform(0.5, 1, 19), b)
            art.append(("muscle", on / FS))
        if rng.random() < 0.03:
            c, on = int(rng.integers(19)), int(rng.integers(0, T - 100))
            x[c, on:] += 200 * np.exp(-np.arange(T - on) / (0.3 * FS))
            art.append(("pop", on / FS))
    x += rng.standard_normal(x.shape)
    x -= x.mean(0, keepdims=True)                                               # average reference
    return x.astype(np.float32), {"state": state, "events": ev, "artefacts": art}


class SynthCorpus:
    """Drop-in for chiku.data.Corpus: windows generated on the fly. spec e.g. 'pi=0.05,states=0123,artefacts=1'."""

    def __init__(self, spec: str, span_blocks: int = 1):
        kv = dict(p.split("=") for p in spec.split(",") if p)
        self.pi = float(kv.get("pi", 0.05))
        self.states = [int(c) for c in kv.get("states", "0123")]
        self.artefacts = kv.get("artefacts", "1") == "1"
        self.L = span_blocks * 2000
        self.n_patients, self.n_windows, self.hours = 0, 0, float("inf")

    def sample(self, n, rng, split="train"):
        if split == "val":
            rng = np.random.default_rng(int(rng.integers(1 << 30)) + 10 ** 9)
        x = np.stack([window(self.L, self.states[rng.integers(len(self.states))], self.pi, rng,
                             artefacts=self.artefacts)[0] for _ in range(n)])
        return x, np.ones((n, 19), bool)


def probe_banks(n=96, seed=0, T=2000):
    """Fixed evaluation sets with one controlled difference each (the synthetic analogue of eta's families):
      state     clean windows (no events) of each state
      event     windows with exactly one event of each type at C3, otherwise matched (same seed per pair)
      where     windows with one spike at each location
    Each is a dict label -> [n, 19, T]."""
    rng = np.random.default_rng(seed)
    banks = {"state": {}, "event": {}, "where": {}}
    for s in range(4):
        banks["state"][STATES[s]] = np.stack([window(T, s, 0.0, rng, artefacts=False)[0] for _ in range(n)])
    for kind, labels, fixed in (("event", EVENTS, "C3"), ("where", tuple(LOCS), "spike")):
        for lab in labels:
            xs = []
            for i in range(n):
                r = np.random.default_rng([seed, i])                           # same background across labels
                x, _ = window(T, int(r.integers(2)), 0.0, r, artefacts=False)
                k, l = (lab, fixed) if kind == "event" else (fixed, lab)
                y = template(k, r) * 100
                on = int(r.integers(200, T - 400))
                x = x + np.outer(L_LOC[l], np.pad(y, (on, T - on - len(y))))
                xs.append(x.astype(np.float32))
            banks[kind][lab] = np.stack(xs)
    return banks


def abx(Z: dict, n_trip=4000, seed=0):
    """2 P(correct) - 1 over triplets (A, B from different labels, X a different item of A's label), Euclidean."""
    rng = np.random.default_rng(seed)
    labs = list(Z)
    ok = []
    for _ in range(n_trip):
        a, b = rng.choice(len(labs), 2, replace=False)
        A, B = Z[labs[a]], Z[labs[b]]
        i, j = rng.choice(len(A), 2, replace=False)
        k = rng.integers(len(B))
        ok.append(np.linalg.norm(A[j] - A[i]) < np.linalg.norm(A[j] - B[k]))
    return 2 * float(np.mean(ok)) - 1
