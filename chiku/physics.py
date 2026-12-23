"""The physics layer of Chiku. Nothing here is learned.

1. Field projection. A scalp channel is a linear functional of one potential field on the head: a
   referential channel samples the field at an electrode minus a common reference, a bipolar channel is the
   difference of two samples. Chiku never treats a channel as an entity. It estimates the field itself, in a
   real spherical-harmonic basis (degrees 1..L; degree 0 is exactly what any common reference removes), by
   the Bayesian linear inverse of the actual measurement operator, and re-samples it at fixed virtual sites.
   The same weights therefore read any montage, any channel subset and any reference, and the posterior
   variance says how well each virtual site is observed.

2. The surface Laplacian (current source density) is analytic in this basis: lap Y_lm = -l(l+1) Y_lm.

3. Second-order statistics (band power, cross-spectra) are computed exactly, not learned.

4. Innovations: a spectrally whitened copy of the field keeps phase and morphology but not power. A
   common-phase surrogate keeps the full cross-spectrum and destroys everything else.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from scipy.special import lpmv

FS = 200.0
CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8", "M1": "A1", "M2": "A2"}
BANDS = [(0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]
BROAD = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]

# unit-sphere positions fitted to MNE standard_1020 (x right, y anterior, z up); the 19 match eegness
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
    "Fpz": (-0.0070, +0.9950, -0.0990), "Oz": (-0.0060, -0.9990, +0.0400),
    "A1": (-0.8600, -0.0900, -0.5000), "A2": (+0.8600, -0.0900, -0.5000),
}


_MNE_1005: dict[str, np.ndarray] | None = None
_SPHERE_CENTRE = np.array([0.00089946, -0.01558585, 0.00490785], dtype=float)


def _load_1005() -> dict[str, np.ndarray]:
    global _MNE_1005
    if _MNE_1005 is None:
        import mne
        try:
            m = mne.channels.make_standard_montage("colin27_1005")
        except Exception:
            m = mne.channels.make_standard_montage("standard_1005")
        ch_pos = m.get_positions()["ch_pos"]
        _MNE_1005 = {}
        for k, v in ch_pos.items():
            p = np.asarray(v, float) - _SPHERE_CENTRE
            n = np.linalg.norm(p)
            if n > 0:
                _MNE_1005[k.upper()] = p / n
    return _MNE_1005


def canonical(name: str) -> str:
    n = name.strip()
    if n.upper().startswith("EEG "):
        n = n[4:]
    n = n.strip().rstrip(".")
    for suf in ("-REF", "-LE", "-AVG", "-AR", "-A1", "-A2"):
        if n.upper().endswith(suf) and len(n) > len(suf):
            n = n[:-len(suf)]
    up = n.upper()
    up = ALIAS.get(up, up)
    for k in _POS:
        if k.upper() == up:
            return k
    return n


def position(name: str) -> np.ndarray:
    c = canonical(name)
    if c in _POS:
        p = np.asarray(_POS[c], float)
        return p / np.linalg.norm(p)
    tab = _load_1005()
    up = ALIAS.get(c.upper(), c.upper())
    if up in tab:
        return tab[up]
    raise KeyError(f"Unknown electrode position: {name!r} (canonical={c!r})")


def real_sph(L: int, xyz: np.ndarray) -> np.ndarray:
    """Real orthonormal spherical harmonics of degrees 1..L at unit vectors xyz [N, 3] -> [N, (L+1)^2 - 1]."""
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    ct = np.clip(xyz[:, 2], -1, 1)
    ph = np.arctan2(xyz[:, 1], xyz[:, 0])
    cols = []
    for l in range(1, L + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            P = lpmv(am, l, ct)
            if m == 0:
                cols.append(norm * P)
            elif m > 0:
                cols.append(math.sqrt(2) * norm * P * np.cos(m * ph))
            else:
                cols.append(math.sqrt(2) * norm * P * np.sin(am * ph))
    return np.stack(cols, 1)


def degrees(L: int) -> np.ndarray:
    return np.concatenate([[l] * (2 * l + 1) for l in range(1, L + 1)]).astype(float)


class FieldOperator:
    """Bayesian inverse of a measurement operator onto the field, resampled at virtual sites.

    channels: list of specs, either 'Cz' (referential; the set is re-referenced to its own average) or
    'Fpz-Cz' (bipolar). The operator maps measured channels [C] to (potential at virtual sites [V],
    Laplacian at virtual sites [V], field coefficients [K]) and gives per-site observability in [0, 1].
    """

    def __init__(self, channels, sites=CH19, L: int = 5, smooth: float = 1.0, noise: float = 0.02):
        ref = [c for c in channels if "-" not in c]
        bip = [c for c in channels if "-" in c]
        rows = []
        if ref:
            Y = real_sph(L, np.stack([position(c) for c in ref]))
            P = np.eye(len(ref)) - 1.0 / len(ref)
            rows.append(P @ Y)
        for c in bip:
            a, b = c.split("-")
            rows.append(real_sph(L, position(a)[None]) - real_sph(L, position(b)[None]))
        order = [channels.index(c) for c in ref] + [channels.index(c) for c in bip]
        M = np.concatenate(rows, 0)
        M = M[np.argsort(order)]                               # rows back in the caller's channel order
        deg = degrees(L)
        lam = (deg * (deg + 1)) ** (-smooth)
        Yfull = real_sph(L, np.stack([position(c) for c in CH19]))
        Pf = np.eye(19) - 1 / 19
        lam = lam / np.mean(np.diag(Pf @ Yfull @ np.diag(lam) @ Yfull.T @ Pf))   # unit mean variance on 10-20
        Lam = np.diag(lam)
        G = M @ Lam @ M.T + noise * np.eye(len(M))
        Kmat = Lam @ M.T @ np.linalg.inv(G)                    # [K, C] posterior mean of coefficients
        Sig = Lam - Kmat @ M @ Lam                             # posterior covariance
        Yv = real_sph(L, np.stack([position(s) for s in sites]))
        self.coef = Kmat                                       # [K, C]
        self.pot = Yv @ Kmat                                   # [V, C]
        self.lap = Yv @ np.diag(-deg * (deg + 1)) @ Kmat / 6.0  # [V, C]; /6 puts l=2 at unit gain
        prior_v = np.diag(Yv @ Lam @ Yv.T)
        post_v = np.diag(Yv @ Sig @ Yv.T)
        self.obs = np.clip(1 - post_v / prior_v, 0, 1)         # [V]
        self.L = L
        self.deg = deg


@lru_cache(maxsize=256)
def _op19(mask_bits: int, L: int = 5):
    chans = [c for i, c in enumerate(CH19) if (mask_bits >> i) & 1]
    op = FieldOperator(chans, L=L)
    idx = [i for i in range(19) if (mask_bits >> i) & 1]
    pot = np.zeros((19, 19))
    lap = np.zeros((19, 19))
    coef = np.zeros((op.coef.shape[0], 19))
    pot[:, idx], lap[:, idx], coef[:, idx] = op.pot, op.lap, op.coef
    return pot, lap, coef, op.obs


def mask_bits(mask) -> int:
    return int(sum(1 << i for i, m in enumerate(mask) if m))


def field_ops(mask_np, L: int = 5) -> dict:
    """Per-sample field operators for a batch of channel masks [B, 19] (numpy), stacked as float32 arrays.
    Computed on the CPU (in the loader thread) so the training step never waits on them."""
    bits = [mask_bits(m) for m in mask_np]
    ops = {b: _op19(b, L) for b in set(bits)}
    return {k: np.stack([ops[b][i] for b in bits]).astype(np.float32) for i, k in enumerate(("pot", "lap", "coef", "obs"))}


@lru_cache(maxsize=8)
def _sph_basis_19(L: int = 5, smooth: float = 1.0):
    """Precomputed real spherical-harmonic basis, prior variance, and Laplacian operator on CH19."""
    deg = degrees(L)
    lam = (deg * (deg + 1)) ** (-smooth)
    Y = real_sph(L, np.stack([position(c) for c in CH19]))        # [19, K]
    Pf = np.eye(19) - 1.0 / 19.0
    lam = lam / np.mean(np.diag(Pf @ Y @ np.diag(lam) @ Y.T @ Pf))
    Y_lap = Y * (-deg * (deg + 1) / 6.0)[None, :]                 # [19, K]
    return Y.astype(np.float32), Y_lap.astype(np.float32), lam.astype(np.float32)


@torch.no_grad()
def strict_field_masked(x: torch.Tensor, mask, vis: torch.Tensor, patch: int = 50,
                        L: int = 5, smooth: float = 1.0, noise: float = 0.02) -> dict:
    """Strictly mask-isolated Bayesian field projection on CH19.

    Guarantees ZERO information transfer from any hidden sample (vis == False) to any visible sample:
      1. Hidden samples are zeroed before any operation.
      2. Per-channel DC is subtracted using visible samples only (no whole-window FFT filtering across gaps).
      3. For every time patch p, the measurement operator M uses ONLY channels that are both physically
         present (`mask`) and visible at patch p (`vis_patch`). Inactive rows of M are zeroed so the
         19x19 Gram matrix G = M Lam M^T + noise*I decouples block-diagonally: exact match to
         FieldOperator on active channels, and strictly zero weight on hidden channels.
    """
    B, C, T = x.shape
    assert C == 19, f"strict_field_masked expects 19 CH19 channels, got {C}"
    dev = x.device
    xf = x.float()
    vis_f = vis.float()                                            # [B, 19, T]
    # 1. Zero all hidden samples immediately and remove DC using visible samples only
    xv = xf * vis_f
    v_cnt = vis_f.sum(-1, keepdim=True)                            # [B, 19, 1]
    mu_vis = xv.sum(-1, keepdim=True) / v_cnt.clamp(min=1.0)
    xv = (xv - mu_vis) * vis_f

    # Physical channel availability [B, 19] bool
    if mask is None:
        ch_ok = torch.ones((B, 19), dtype=torch.bool, device=dev)
    elif isinstance(mask, dict):
        # Extract physical availability from precomputed pot matrix columns (non-zero column => channel present)
        ch_ok = mask["pot"].abs().sum(1) > 1e-8                    # [B, 19]
    else:
        ch_ok = mask.to(dev).bool()

    P = T // patch
    rem = T - P * patch
    # Patch-level visible channel mask [B, P, 19]: a channel is usable on patch p iff physically present & visible
    vis_p = vis[:, :, :P * patch].reshape(B, 19, P, patch).all(-1).transpose(1, 2)  # [B, P, 19]
    m_eff = ch_ok[:, None, :] & vis_p                              # [B, P, 19]

    Y_np, Ylap_np, lam_np = _sph_basis_19(L, smooth)
    Y = torch.as_tensor(Y_np, device=dev, dtype=torch.float32)     # [19, K]
    Ylap = torch.as_tensor(Ylap_np, device=dev, dtype=torch.float32)
    lam = torch.as_tensor(lam_np, device=dev, dtype=torch.float32) # [K]
    K = Y.shape[1]

    mf = m_eff.float().reshape(B * P, 19, 1)                       # [N, 19, 1]
    n_act = mf.sum(1, keepdim=True).clamp(min=1.0)                 # [N, 1, 1]
    Y_b = Y[None].expand(B * P, -1, -1)                            # [N, 19, K]
    Y_mean = (Y_b * mf).sum(1, keepdim=True) / n_act               # [N, 1, K]
    M = (Y_b - Y_mean) * mf                                        # [N, 19, K], zero on hidden/missing rows
    ML = M * lam[None, None, :]                                    # [N, 19, K]
    eye19 = torch.eye(19, device=dev, dtype=torch.float32)[None]
    G = torch.bmm(ML, M.transpose(1, 2)) + noise * eye19           # [N, 19, 19] strictly SPD

    # Solve G @ W = X_patch -> coef = ML^T @ W, so hidden channels have exact 0.0 contribution
    xp = xv[:, :, :P * patch].reshape(B, 19, P, patch).permute(0, 2, 1, 3).reshape(B * P, 19, patch)
    # Also multiply xp by mf so even tiny numerical noise on missing rows is strictly 0
    xp = xp * mf
    W = torch.linalg.solve(G, xp)                                  # [N, 19, patch]
    coef_p = torch.bmm(ML.transpose(1, 2), W)                      # [N, K, patch]
    v_p = torch.matmul(Y[None], coef_p)                            # [N, 19, patch]
    lap_p = torch.matmul(Ylap[None], coef_p)                       # [N, 19, patch]

    v = v_p.reshape(B, P, 19, patch).permute(0, 2, 1, 3).reshape(B, 19, P * patch)
    lap = lap_p.reshape(B, P, 19, patch).permute(0, 2, 1, 3).reshape(B, 19, P * patch)
    coef = coef_p.reshape(B, P, K, patch).permute(0, 2, 1, 3).reshape(B, K, P * patch)
    if rem > 0:
        v = torch.nn.functional.pad(v, (0, rem))
        lap = torch.nn.functional.pad(lap, (0, rem))
        coef = torch.nn.functional.pad(coef, (0, rem))
    # Zero output on hidden samples (they will be masked out anyway, keeps tensor strictly isolated)
    v = v * vis_f
    lap = lap * vis_f
    obs = ch_ok.float()
    return dict(v=v, lap=lap, coef=coef, obs=obs)


class Field(nn.Module):
    """x [B, 19, T] (10-20 channels in CH19 order, any common reference, missing channels zero) and a channel
    mask [B, 19] -> dict(v potential [B, 19, T], lap Laplacian [B, 19, T], coef [B, K, T], obs [B, 19]),
    band-limited to 0.5-45 Hz. Other montages: build a FieldOperator and call apply_operator."""

    def __init__(self, L: int = 5):
        super().__init__()
        self.L = L
        self._full: dict = {}

    @torch.no_grad()
    def forward(self, x: torch.Tensor, mask=None) -> dict:
        B = x.shape[0]
        if isinstance(mask, dict):                              # precomputed operators (training loader)
            x = bandlimit(x.float())
            return dict(v=torch.bmm(mask["pot"], x), lap=torch.bmm(mask["lap"], x), coef=torch.bmm(mask["coef"], x),
                        obs=mask["obs"])
        if mask is None:
            key = str(x.device)
            if key not in self._full:
                o = _op19((1 << 19) - 1, self.L)
                self._full[key] = [torch.as_tensor(a, dtype=torch.float32, device=x.device) for a in o]
            pot, lap, coef, obs = self._full[key]
            x = bandlimit(x.float())
            return dict(v=pot @ x, lap=lap @ x, coef=coef @ x, obs=obs[None].expand(B, -1))
        m_np = mask.cpu().numpy()
        if bool(m_np.all()):
            key = str(x.device)
            if key not in self._full:
                o = _op19((1 << 19) - 1, self.L)
                self._full[key] = [torch.as_tensor(a, dtype=torch.float32, device=x.device) for a in o]
            pot, lap, coef, obs = self._full[key]
            x = bandlimit(x.float())
            return dict(v=pot @ x, lap=lap @ x, coef=coef @ x, obs=obs[None].expand(B, -1))
        bits = [mask_bits(m) for m in m_np]
        uniq = sorted(set(bits))
        if len(uniq) == 1:
            o = _op19(uniq[0], self.L)
            pot = torch.as_tensor(o[0], dtype=torch.float32, device=x.device)
            lap = torch.as_tensor(o[1], dtype=torch.float32, device=x.device)
            coef = torch.as_tensor(o[2], dtype=torch.float32, device=x.device)
            obs = torch.as_tensor(o[3], dtype=torch.float32, device=x.device)
            x = bandlimit(x.float())
            return dict(v=pot @ x, lap=lap @ x, coef=coef @ x, obs=obs[None].expand(B, -1))
        ops = {b: _op19(b, self.L) for b in uniq}
        pot = torch.as_tensor(np.stack([ops[b][0] for b in bits]), dtype=torch.float32, device=x.device)
        lap = torch.as_tensor(np.stack([ops[b][1] for b in bits]), dtype=torch.float32, device=x.device)
        coef = torch.as_tensor(np.stack([ops[b][2] for b in bits]), dtype=torch.float32, device=x.device)
        obs = torch.as_tensor(np.stack([ops[b][3] for b in bits]), dtype=torch.float32, device=x.device)
        x = bandlimit(x.float())
        return dict(v=torch.bmm(pot, x), lap=torch.bmm(lap, x), coef=torch.bmm(coef, x), obs=obs)


def apply_operator(op: FieldOperator, x: torch.Tensor) -> dict:
    x = bandlimit(x.float())
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=x.device)
    B = x.shape[0]
    return dict(v=t(op.pot) @ x, lap=t(op.lap) @ x, coef=t(op.coef) @ x, obs=t(op.obs)[None].expand(B, -1))


def bandlimit(x: torch.Tensor, lo: float = 0.5, hi: float = 45.0, fs: float = FS) -> torch.Tensor:
    """Zero-phase band-limit with raised-cosine frequency tapers (avoids brick-wall Gibbs ringing)."""
    T = x.shape[-1]
    X = torch.fft.rfft(x, dim=-1)
    f = torch.fft.rfftfreq(T, 1 / fs, device=x.device)
    lo_t = min(0.25, lo * 0.5)
    hi_t = min(2.0, (fs * 0.5 - hi) * 0.5)
    w = torch.ones_like(f)
    if lo_t > 0:
        r = ((f - (lo - lo_t)) / (2.0 * lo_t)).clamp(0.0, 1.0)
        w = w * (0.5 - 0.5 * torch.cos(math.pi * r))
    else:
        w = w * (f >= lo).float()
    if hi_t > 0:
        r = ((f - (hi - hi_t)) / (2.0 * hi_t)).clamp(0.0, 1.0)
        w = w * (0.5 + 0.5 * torch.cos(math.pi * r))
    else:
        w = w * (f <= hi).float()
    return torch.fft.irfft(X * w, n=T, dim=-1)


def whiten(x: torch.Tensor, smooth_hz: float = 2.0, lo: float = 0.5, hi: float = 45.0, fs: float = FS,
           reg: float = 1e-3) -> torch.Tensor:
    """Divide each channel's spectrum by its own smoothed amplitude spectrum over the window: keeps phase and
    morphology (where in time power concentrates) but not the window's average spectrum. Mild spectral floor
    `reg` prevents low-SNR high-frequency noise blow-up."""
    T = x.shape[-1]
    X = torch.fft.rfft(x.float(), dim=-1)
    f = torch.fft.rfftfreq(T, 1 / fs, device=x.device)
    P = X.real ** 2 + X.imag ** 2
    k = max(1, int(round(smooth_hz * T / fs)))
    ker = torch.ones(1, 1, 2 * k + 1, device=x.device) / (2 * k + 1)
    Ps = torch.nn.functional.conv1d(P.reshape(-1, 1, P.shape[-1]), ker, padding=k).reshape(P.shape)
    w = ((f >= lo) & (f <= hi)).float()
    nb = w.sum().clamp(min=1)
    Y = X * w / torch.sqrt(Ps + reg * Ps.mean(-1, keepdim=True) + 1e-12)
    y = torch.fft.irfft(Y, n=T, dim=-1)
    return y * (T / torch.sqrt(2 * nb))                     # ~unit variance


def whiten_ar(x: torch.Tensor, order: int = 10, ridge: float = 1e-2, vis: torch.Tensor | None = None,
              strict: bool = False) -> torch.Tensor:
    """Short-support causal AR(p) whitening (50 ms at 200 Hz).

    If `strict=True`:
      - Strictly mask-isolated: hidden samples are zeroed BEFORE autocorrelation, FIR history, and
        variance scaling, so perturbing any hidden sample produces 0.0 change on every visible sample.
      - Whole-masked channels (< 200 clean visible samples) output 0.0 rather than falling back to m=1.
      - The `order` samples immediately after any masked gap (or start of window) where fewer than
        `order` consecutive visible lags exist are cleanly zeroed (`e * m_clean`) to prevent step-edge
        spikes and guarantee zero cross-boundary leakage.
    """
    B, C, T = x.shape
    xf = x.float()
    if vis is not None:
        m = vis.float()
        pad_val = 0.0 if strict else 1.0
        mp = torch.nn.functional.pad(m, (order, 0), value=pad_val)
        m_clean = mp.unfold(-1, order + 1, 1)[..., :T, :].amin(-1)
        whole_masked = (m_clean.sum(-1, keepdim=True) < 200.0)
        if not strict:
            # Legacy behaviour preserved for loading v1 checkpoints
            m = torch.where(whole_masked, torch.ones_like(m), m)
            m_clean = torch.where(whole_masked, torch.ones_like(m_clean), m_clean)
        xv = xf * m
    else:
        m = torch.ones_like(xf)
        if strict:
            mp = torch.nn.functional.pad(m, (order, 0), value=0.0)
            m_clean = mp.unfold(-1, order + 1, 1)[..., :T, :].amin(-1)
        else:
            m_clean = m
        whole_masked = torch.zeros((B, C, 1), dtype=torch.bool, device=x.device)
        xv = xf
    lags = []
    for k in range(order + 1):
        if k == 0:
            num = (xv * xv).sum(-1)
            den = m.sum(-1).clamp(min=1.0)
        else:
            num = (xv[..., k:] * xv[..., :-k]).sum(-1)
            den = (m[..., k:] * m[..., :-k]).sum(-1).clamp(min=1.0)
        lags.append(num / den)
    r = torch.stack(lags, -1)                                        # [B, C, p+1]
    r0 = r[..., :1].clamp(min=1e-6)
    rn = r / r0                                                      # normalised autocorrelation
    idx = torch.arange(order, device=x.device)
    R = rn[..., torch.abs(idx[:, None] - idx[None, :])]              # [B, C, p, p] Toeplitz
    R = R + ridge * torch.eye(order, device=x.device)
    rhs = rn[..., 1:].unsqueeze(-1)                                  # [B, C, p, 1]
    a = torch.linalg.solve(R, rhs).squeeze(-1)                       # [B, C, p] AR coefficients
    # Causal FIR residual: in strict mode, read STRICTLY from masked xv and zero post-gap transient
    src = xv if strict else xf
    xp = torch.nn.functional.pad(src, (order, 0))
    hist = xp.unfold(-1, order, 1)[..., :T, :].flip(-1)
    e = src - (hist * a.unsqueeze(-2)).sum(-1)
    if strict:
        e = e * m_clean
    var_e = ((e * m_clean) ** 2).sum(-1, keepdim=True) / m_clean.sum(-1, keepdim=True).clamp(min=1.0)
    out = e / torch.sqrt(var_e.clamp(min=1e-6))
    if strict:
        out = torch.where(whole_masked, torch.zeros_like(out), out * m_clean)
    return out


def phase_surrogate(x: torch.Tensor, generator=None) -> torch.Tensor:
    """Common-phase randomisation: the same random phase at every frequency for every channel, which keeps
    the full cross-spectrum of the window exactly and destroys events and nonlinearity."""
    T = x.shape[-1]
    X = torch.fft.rfft(x.float(), dim=-1)
    ph = torch.rand(x.shape[0], 1, X.shape[-1], device=x.device, generator=generator) * 2 * math.pi
    ph[..., 0] = 0
    if T % 2 == 0:
        ph[..., -1] = 0
    return torch.fft.irfft(X * torch.exp(1j * ph), n=T, dim=-1)


def band_masks(T: int, bands=BANDS, fs: float = FS, device="cpu") -> torch.Tensor:
    f = torch.fft.rfftfreq(T, 1 / fs, device=device)
    return torch.stack([((f >= a) & (f < b)).float() for a, b in bands])   # [nb, F]


def segment_spectra(x: torch.Tensor, seg: int = 400, hop: int = 200) -> torch.Tensor:
    """x [B, C, T] -> Hann-windowed segment spectra [B, S, C, F] (complex)."""
    w = torch.hann_window(seg, device=x.device)
    xs = x.float().unfold(-1, seg, hop)                     # [B, C, S, seg]
    X = torch.fft.rfft(xs * w, dim=-1)                       # [B, C, S, F]
    return X.permute(0, 2, 1, 3)


def log_bandpower(x: torch.Tensor, seg: int = 400, hop: int = 200, bands=BANDS, per_segment: bool = False):
    """[B, C, T] -> log band power [B, C, nb] (Welch over the window) or [B, S, C, nb] per segment."""
    X = segment_spectra(x, seg, hop)
    P = X.real ** 2 + X.imag ** 2                            # [B, S, C, F]
    m = band_masks(seg, bands, device=x.device)
    bp = torch.einsum("bscf,nf->bscn", P, m) / m.sum(-1).clamp(min=1)
    if not per_segment:
        bp = bp.mean(1)
    return torch.log(bp + 1e-6)


def spd_log(C: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Matrix log of SPD matrices [..., n, n], regularised relative to the mean eigenvalue, as the upper
    triangle with off-diagonals scaled by sqrt(2) (log-Euclidean tangent coordinates)."""
    n = C.shape[-1]
    tr = torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    C = C + eps * tr * torch.eye(n, device=C.device)
    e, U = torch.linalg.eigh(C.double())
    Lg = (U * torch.log(e.clamp(min=1e-12))[..., None, :]) @ U.transpose(-1, -2)
    iu = torch.triu_indices(n, n, device=C.device)
    w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2)).to(Lg.dtype)
    return (Lg[..., iu[0], iu[1]] * w).float()


def coef_csd_tangent(coef: torch.Tensor, lmax: int = 3, seg: int = 400, hop: int = 200, bands=BROAD) -> torch.Tensor:
    """Cross-spectral (co-spectrum) matrices of the field coefficients of degree <= lmax, per broad band,
    in log-Euclidean tangent coordinates: [B, nb * K(K+1)/2]."""
    K = (lmax + 1) ** 2 - 1
    X = segment_spectra(coef[:, :K], seg, hop)               # [B, S, K, F]
    m = band_masks(seg, bands, device=coef.device)
    C = torch.einsum("bsif,bsjf,nf->bnij", X, X.conj(), m.to(X.dtype)).real / (X.shape[1] * m.sum(-1)[None, :, None, None])
    return spd_log(C).reshape(coef.shape[0], -1)


class Background(nn.Module):
    """The analytic background statistic of a window: log band power of the potential and of the Laplacian at
    the 19 virtual sites (9 bands each) and the log-Euclidean cross-spectra of the low-degree field. It is
    computed, not learned; the model never spends capacity re-deriving it."""

    def __init__(self):
        super().__init__()
        self.field = Field()

    @torch.no_grad()
    def forward(self, x, mask=None, f: dict | None = None) -> dict:
        f = f or self.field(x, mask)
        pw = log_bandpower(f["v"]).flatten(1)               # 171
        lp = log_bandpower(f["lap"]).flatten(1)             # 171
        cs = coef_csd_tangent(f["coef"])                    # 5 * 120 = 600
        return dict(power=pw, laplacian=lp, csd=cs)
