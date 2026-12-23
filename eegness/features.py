"""Analytic reference features: log band power and the covariance tangent-space (CSD) representation.

Band covariances are computed in the Fourier domain (band masking of the rFFT, then x_b x_b^T/T).
"""
from __future__ import annotations
import numpy as np


BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}


def car_basis(C: int) -> np.ndarray:
    """Orthonormal basis U [C, C-1] of the subspace orthogonal to 1 (Helmert contrasts)."""
    H = np.zeros((C, C - 1))
    for j in range(1, C):
        H[:j, j - 1] = 1.0
        H[j, j - 1] = -j
        H[:, j - 1] /= np.sqrt(j * (j + 1))
    return H


def _band_mask(T: int, fs: float, lo: float, hi: float) -> np.ndarray:
    f = np.fft.rfftfreq(T, 1.0 / fs)
    return (f >= lo) & (f < hi)


def band_signals(x: np.ndarray, fs: float, bands: dict = BANDS) -> np.ndarray:
    """Band-limited signals [..., n_bands, C, T] by rFFT masking (zero-phase, exact)."""
    T = x.shape[-1]
    X = np.fft.rfft(np.asarray(x, dtype=np.float64), axis=-1)
    out = []
    for lo, hi in bands.values():
        m = _band_mask(T, fs, lo, hi)
        out.append(np.fft.irfft(X * m, n=T, axis=-1))
    return np.stack(out, axis=-3)


def band_power(x: np.ndarray, fs: float, bands: dict = BANDS, log: bool = True,
               relative: bool = False) -> np.ndarray:
    """Per-channel band power [..., C * n_bands] from the periodogram."""
    T = x.shape[-1]
    X = np.fft.rfft(np.asarray(x, dtype=np.float64), axis=-1)
    P = (np.abs(X) ** 2) / T
    f = np.fft.rfftfreq(T, 1.0 / fs)
    bp = np.stack([P[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in bands.values()], axis=-1)
    if relative:
        bp = bp / bp.sum(-1, keepdims=True)
    if log:
        bp = np.log(bp + 1e-12)
    return bp.reshape(*bp.shape[:-2], -1)


def band_covariances(x: np.ndarray, fs: float, bands: dict = BANDS, project_car: bool = True,
                     shrink: float = 1e-3) -> np.ndarray:
    """SPD band covariances [..., n_bands, C', C'] with C' = C-1 after projection onto the CAR
    subspace (which makes them full-rank and exactly reference-invariant)."""
    xb = band_signals(x, fs, bands)                     # [..., nb, C, T]
    T = x.shape[-1]
    if project_car:
        U = car_basis(x.shape[-2])
        xb = np.einsum("ck,...ct->...kt", U, xb)
    S = np.einsum("...ct,...dt->...cd", xb, xb) / T
    n = S.shape[-1]
    tr = np.trace(S, axis1=-2, axis2=-1)[..., None, None] / n
    return (1 - shrink) * S + shrink * tr * np.eye(n)


def _spd_fun(S: np.ndarray, fun) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    return np.einsum("...ij,...j,...kj->...ik", V, fun(w), V)


def logm_spd(S):
    return _spd_fun(S, lambda w: np.log(np.maximum(w, 1e-12)))


def invsqrtm_spd(S):
    return _spd_fun(S, lambda w: 1.0 / np.sqrt(np.maximum(w, 1e-12)))


def upper_vec(M: np.ndarray) -> np.ndarray:
    """Vectorise symmetric matrices with sqrt(2) weights off-diagonal (isometric)."""
    n = M.shape[-1]
    iu = np.triu_indices(n)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return M[..., iu[0], iu[1]] * w


def log_euclidean_mean(covs: np.ndarray) -> np.ndarray:
    """Per-band log-Euclidean mean of covs [N, nb, C', C'] -> [nb, C', C']."""
    L = logm_spd(covs).mean(axis=0)
    return _spd_fun(L, np.exp)


def tangent_features(covs: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """AIR tangent-space vectors at `ref` (per band): vec(log(ref^-1/2 S ref^-1/2)).
    covs [..., nb, C', C'] -> [..., nb * C'(C'+1)/2]. ref=None -> identity (log-Euclidean)."""
    if ref is not None:
        R = invsqrtm_spd(ref)                              # [nb, C', C']
        covs = np.einsum("bij,...bjk,bkl->...bil", R, covs, R)
    T = upper_vec(logm_spd(covs))
    return T.reshape(*T.shape[:-2], -1)


class CSDOracle:
    """The cross-spectral reference: per-band CAR-projected covariances mapped to the tangent space
    at the reference-set mean. Any function of the cross-periodogram is T5-invariant; this one
    is also exactly reference-invariant (CAR) and invariant to invertible channel mixing when
    distances are measured with the AIR metric."""

    name = "oracle_csd"

    def __init__(self, fs: float, bands: dict = BANDS, shrink: float = 1e-2):
        self.fs, self.bands, self.ref, self.shrink = fs, bands, None, shrink

    def fit(self, x_ref: np.ndarray):
        self.ref = log_euclidean_mean(band_covariances(x_ref, self.fs, self.bands, shrink=self.shrink))
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return tangent_features(band_covariances(x, self.fs, self.bands, shrink=self.shrink), self.ref)


class BandPower:
    name = "bandpower"

    def __init__(self, fs: float, bands: dict = BANDS):
        self.fs, self.bands = fs, bands

    def __call__(self, x):
        return band_power(car(x), self.fs, self.bands, log=True)


def car(x):
    return x - x.mean(axis=-2, keepdims=True)
