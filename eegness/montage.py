"""19-channel 10-20 montage, electrode geometry, aliases and spherical-spline interpolation.

Positions are unit-sphere coordinates fitted to MNE's standard_1020 template (x right, y anterior,
z up). Spherical-spline interpolation follows Perrin et al. (1989), m = 4, 50 Legendre terms.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre

CH_NAMES_1020 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]

_POS = {
    "Fp1": (-0.2897, +0.9503, -0.1136), "Fp2": (+0.2752, +0.9546, -0.1139),
    "F7": (-0.7629, +0.6224, -0.1750), "F3": (-0.5475, +0.7354, +0.3992),
    "Fz": (-0.0061, +0.7692, +0.6390), "F4": (+0.5440, +0.7464, +0.3834),
    "F8": (+0.7566, +0.6293, -0.1773), "T7": (-0.9862, -0.0050, -0.1653),
    "C3": (-0.7436, +0.0444, +0.6672), "Cz": (-0.0052, +0.0672, +0.9977),
    "C4": (+0.7474, +0.0529, +0.6622), "T8": (+0.9857, +0.0066, -0.1686),
    "P7": (-0.7826, -0.6175, -0.0789), "P3": (-0.5529, -0.6483, +0.5234),
    "Pz": (-0.0057, -0.6447, +0.7645), "P4": (+0.5580, -0.6416, +0.5263),
    "P8": (+0.7796, -0.6211, -0.0805), "O1": (-0.2984, -0.9536, +0.0387),
    "O2": (+0.2869, -0.9572, +0.0386),
}

# Old 10-20 names -> modern 10-10 names
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def canonical(name: str) -> str:
    """Canonical 10-10 spelling ('T3'->'T7', 'FP1'->'Fp1', 'EEG Cz-REF'->'Cz')."""
    n = name.strip()
    for pre in ("EEG ", "EEG-"):
        if n.upper().startswith(pre):
            n = n[len(pre):]
    for suf in ("-REF", "-LE", "-AR", "-AVG"):
        if n.upper().endswith(suf):
            n = n[: -len(suf)]
    up = n.upper()
    for k, v in ALIASES.items():
        if up == k:
            return v
    for ref in CH_NAMES_1020:
        if up == ref.upper():
            return ref
    return n


def positions(ch_names: list[str] | None = None) -> np.ndarray:
    """Unit-sphere positions [C, 3] for the given (canonicalised) channel names."""
    ch_names = ch_names or CH_NAMES_1020
    return np.array([_POS[canonical(c)] for c in ch_names], dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# Spherical-spline interpolation (Perrin et al., 1989)
# ----------------------------------------------------------------------------------------------
def _g_function(cosang: np.ndarray, m: int = 4, n_terms: int = 50) -> np.ndarray:
    n = np.arange(1, n_terms + 1)
    coefs = np.zeros(n_terms + 1)
    coefs[1:] = (2 * n + 1) / (n ** m * (n + 1) ** m) / (4 * np.pi)
    return legendre.legval(np.clip(cosang, -1.0, 1.0), coefs)


def interpolation_matrix(pos_from: np.ndarray, pos_to: np.ndarray, reg: float = 1e-5) -> np.ndarray:
    """Matrix W [n_to, n_from] such that V_to ≈ W @ V_from (spherical splines)."""
    G_ff = _g_function(pos_from @ pos_from.T)
    G_tf = _g_function(pos_to @ pos_from.T)
    n = len(pos_from)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = G_ff + reg * np.eye(n)
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    Ainv = np.linalg.pinv(A)
    B = np.hstack([G_tf, np.ones((len(pos_to), 1))])
    return (B @ Ainv)[:, :n]


def interpolate_missing(x: np.ndarray, keep: np.ndarray, ch_names: list[str] | None = None) -> np.ndarray:
    """Return a full-montage copy of x[..., C, T] with channels where keep==False re-estimated
    from the kept channels by spherical-spline interpolation."""
    keep = np.asarray(keep, dtype=bool)
    if keep.all():
        return x.copy()
    pos = positions(ch_names or CH_NAMES_1020)
    W = interpolation_matrix(pos[keep], pos[~keep])
    out = np.array(x, dtype=np.float64, copy=True)
    out[..., ~keep, :] = np.einsum("mk,...kt->...mt", W, out[..., keep, :])
    return out
