"""Reference readers for eta: the scale's anchors, all hand-specified (no training).

    constant          collapse; eta = 0 by construction (V1)
    waveform          the identity map (raw signal, 50 Hz): what the input space already resolves
    bandpower         per-channel log band power (delta..gamma): the clinical spectral reading
    bandpower_global  channel-averaged log band power: spectral reading with no spatial information
    spike             per-channel transient features from the spike-detection literature: maximum
                      nonlinear energy (Teager) and maximum 100-ms line length, 3-35 Hz, log
    expert            bandpower + spike, each block z-scored on unmanipulated windows and weighted
                      1/sqrt(dim) so both blocks count equally
    csd               cross-spectral (covariance tangent-space) features
    randconv          random-init convolutional encoder (architecture without learning)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .encoders.base import FunctionEncoder
from .features import BandPower, CSDOracle, band_power, car


class SpikeFeatures:
    name = "spike"

    def __init__(self, fs: float = 200.0):
        self.sos = butter(4, [3.0, 35.0], btype="band", fs=fs, output="sos")
        self.n = int(round(0.1 * fs))

    def __call__(self, x):
        xb = sosfiltfilt(self.sos, car(np.asarray(x, np.float64)), axis=-1)
        neo = xb[..., 1:-1] ** 2 - xb[..., :-2] * xb[..., 2:]
        ll = np.abs(np.diff(xb, axis=-1))
        c = np.cumsum(ll, axis=-1)
        llw = c[..., self.n:] - c[..., :-self.n]
        return np.log(np.concatenate([np.maximum(neo.max(-1), 1e-6), llw.max(-1) + 1e-6], -1))


class Expert:
    name = "expert"

    def __init__(self, fs: float = 200.0):
        self.blocks = [BandPower(fs), SpikeFeatures(fs)]
        self.stats = None

    def fit(self, x_ref):
        F = [b(x_ref) for b in self.blocks]
        self.stats = [(f.mean(0), f.std(0) + 1e-8, np.sqrt(f.shape[1])) for f in F]
        return self

    def __call__(self, x):
        return np.concatenate([(b(x) - m) / s / r for b, (m, s, r) in zip(self.blocks, self.stats)], -1)


def bandpower_global(fs: float):
    def f(x):
        T = x.shape[-1]
        X = np.fft.rfft(car(np.asarray(x, np.float64)), axis=-1)
        P = (np.abs(X) ** 2 / T).mean(-2)                       # channel-averaged spectrum
        fr = np.fft.rfftfreq(T, 1.0 / fs)
        from .features import BANDS
        return np.log(np.stack([P[..., (fr >= lo) & (fr < hi)].sum(-1) for lo, hi in BANDS.values()], -1) + 1e-12)
    return f


def make_refs(fs: float, x_ref: np.ndarray) -> dict:
    from .encoders.baselines import RandomConvEncoder
    encs = {
        "constant": FunctionEncoder("constant", lambda x: np.ones((len(x), 4))),
        "waveform": FunctionEncoder("waveform", lambda x: resample_poly(car(np.asarray(x, np.float64)), 1, 4,
                                                                         axis=-1).reshape(len(x), -1)),
        "bandpower": FunctionEncoder("bandpower", BandPower(fs)),
        "bandpower_global": FunctionEncoder("bandpower_global", bandpower_global(fs)),
        "spike": FunctionEncoder("spike", SpikeFeatures(fs)),
        "expert": FunctionEncoder("expert", Expert(fs).fit(x_ref)),
        "csd": FunctionEncoder("csd", CSDOracle(fs).fit(x_ref)),
        "randconv": RandomConvEncoder(seed=0),
    }
    return encs
