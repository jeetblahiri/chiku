"""What is in each 10-s block of the pretraining corpus, computed from the signal alone.

The TUH cache carries no annotations, so every descriptor is a fixed, interpretable function of the block:
19 channels of the 10-20 system in the eta order, uV, 200 Hz, band-passed 0.5-45 Hz, any reference (each
block is re-referenced to the common average of its present channels first). Three questions are asked:

  vigilance  EC     eyes closed and awake: a posterior dominant rhythm (PDR) above the aperiodic spectrum,
                    posterior-dominant alpha
             EO     eyes open and awake: blinks, alpha attenuated
             DROWSY alpha drop-out with posterior theta and no blinks
             SLEEP  spindle bursts, or high-amplitude delta without blinks or a PDR
             UNK    none of these with confidence
  artefact   muscle (30-45 Hz share over the temporal chain), an electrode pop or single-channel fault
             (step or channel dominance), gross amplitude
  events     focal transients: Teager-energy bursts of the spectrally whitened signal on 2-10 channels at
             once, not confined to the eye channels

Eyes closed against eyes open is a logistic model on the descriptors, fitted once on LEMON (labelled
eyes-closed and eyes-open blocks) and tested on EEGMMIDB runs 1-2 (scripts/calibrate_curation.py); its
coefficients live in curate_calib.json next to this file. The drowsy, sleep, artefact and event rules use fixed
thresholds from the clinical literature (THRESH below); check them against the TUAR and TUEV annotations
(scripts/curate_cache.py --validate) before a curated arm is run. Nothing here is fitted to eta or to any
downstream label.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

FS = 200
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
      "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
_I = {c: i for i, c in enumerate(CH)}
POST = [_I[c] for c in ("O1", "O2", "P3", "P4")]
OCC = [_I["O1"], _I["O2"]]
FRONT = [_I[c] for c in ("F3", "Fz", "F4")]
FP = [_I["Fp1"], _I["Fp2"]]
CENT = [_I[c] for c in ("C3", "Cz", "C4")]
TEMP = [_I[c] for c in ("F7", "F8", "T7", "T8")]
EYE = [_I[c] for c in ("Fp1", "Fp2", "F7", "F8")]
SEG, HOP = 400, 200

VIG = ("UNK", "EC", "EO", "DROWSY", "SLEEP")
THRESH = dict(
    blink_uv=40.0,        # frontal minus occipital 0.5-4 Hz deflection (and the frontal one above half of this)
    sacc_uv=50.0,         # F7-F8 antiphase 0.5-4 Hz deflection (descriptor only; not used by the rules)
    emg=-0.9,             # log10 of the 30-45 Hz share of 1-45 Hz power, worst temporal channel
    dominance=6.0,        # worst channel RMS / median channel RMS
    step_z=60.0,          # largest sample-to-sample jump in robust SDs of that channel's jumps
    amp_uv=150.0,         # median channel RMS
    theta_alpha=0.15,     # log10 posterior theta / alpha power, drowsy above
    spindle=3.5,          # central 12-15 Hz envelope, 95th percentile / median
    sigma_rel=0.08,       # central 12-15 Hz share of 1-30 Hz power
    pdr_sleep=0.5,        # sleep needs the PDR to be weak (wake alpha leaks into the central sigma band)
    delta_rel=0.70,       # 0.5-4 Hz share of 0.5-30 Hz power, all channels
    pdr_low=0.15,         # PDR prominence (log10 above the aperiodic fit) below which alpha is absent
    p_ec=0.8,             # logistic P(eyes closed) for EC; EO needs P < 1 - p_ec and a blink
    blink_ec_max=2,       # eyes closed tolerates a little frontal activity (lid flutter, roving eye movements)
    teager_z=30.0,        # whitened Teager energy / its median, per channel
)
# The eyes-closed model uses cortical and muscle features only. LEMON, where it is fitted, is distributed
# ICA-cleaned of eye artefacts, so eye features cannot be learned there; blinks enter through the EO rule.
FEATURES = ("pdr_prom", "alpha_rel", "ap_grad", "theta_alpha", "slope", "delta_rel", "emg")


def car(x, mask=None):
    """Common-average reference over present channels. x [n, 19, T] -> x, mask [n, 19]"""
    if mask is None:
        mask = np.abs(x).sum(-1) > 0
    m = mask.astype(x.dtype)
    mu = (x * m[..., None]).sum(1, keepdims=True) / np.maximum(m.sum(1), 1)[:, None, None]
    return (x - mu) * m[..., None], mask


def welch(x):
    """2-s Hann segments, 1-s hop -> f [201], P [n, C, 201] in uV^2/Hz"""
    T = x.shape[-1]
    k = 1 + (T - SEG) // HOP
    idx = np.arange(SEG)[None] + HOP * np.arange(k)[:, None]
    seg = x[..., idx]
    seg = seg - seg.mean(-1, keepdims=True)
    w = np.hanning(SEG).astype(x.dtype)
    P = (np.abs(np.fft.rfft(seg * w, axis=-1)) ** 2).mean(-2) * (2.0 / (FS * (w ** 2).sum()))
    return np.fft.rfftfreq(SEG, 1 / FS), P


def band(P, f, lo, hi):
    return P[..., (f >= lo) & (f < hi)].sum(-1) * (f[1] - f[0])


def bandpass(x, lo, hi):
    """Zero-phase 4th-order Butterworth bandpass (avoids brick-wall FFT ringing at 10-s block edges)."""
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def _events(cond, merge, max_len=None):
    """Number of separate runs of True along the last axis after merging gaps shorter than `merge` samples;
    with max_len, only runs no longer than max_len samples (after merging) count."""
    c = maximum_filter1d(cond.astype(np.uint8), size=merge, axis=-1) > 0
    if max_len is None:
        return (c[..., 1:] & ~c[..., :-1]).sum(-1) + c[..., 0]
    e = np.diff(np.pad(c.astype(np.int8), [(0, 0)] * (c.ndim - 1) + [(1, 1)]), axis=-1)
    out = np.zeros(c.shape[:-1], np.int64)
    for i in np.ndindex(*c.shape[:-1]):
        on, off = np.nonzero(e[i] == 1)[0], np.nonzero(e[i] == -1)[0]
        out[i] = int(((off - on) - (merge - 1) <= max_len).sum())
    return out


def describe(x, mask=None) -> dict:
    """x [n, 19, T] uV at 200 Hz (T >= 400) -> dict of [n] descriptors."""
    x = np.asarray(x, np.float32)
    x, mask = car(x, mask)
    n = x.shape[0]
    f, P = welch(x)
    eps = 1e-6
    d = {}

    # posterior dominant rhythm: peak of the posterior spectrum above a log-log aperiodic fit
    fit = (f >= 2) & (f <= 30) & ~((f >= 6.5) & (f <= 14))
    pk = (f >= 6.5) & (f <= 14)
    Lp = np.log10(P[:, POST].mean(1) + eps)
    A = np.stack([np.ones(fit.sum()), np.log10(f[fit])], 1)
    coef = np.linalg.lstsq(A, Lp[:, fit].T, rcond=None)[0]
    r = Lp[:, pk] - (coef[0][:, None] + coef[1][:, None] * np.log10(f[pk])[None])
    d["pdr_prom"] = r.max(1)
    d["pdr_hz"] = f[pk][r.argmax(1)]
    d["slope"] = coef[1]
    a_post = band(P[:, POST], f, 8, 13).mean(1)
    d["alpha_rel"] = a_post / (band(P[:, POST], f, 1, 30).mean(1) + eps)
    d["ap_grad"] = np.log10((a_post + eps) / (band(P[:, FRONT], f, 8, 13).mean(1) + eps))
    d["theta_alpha"] = np.log10((band(P[:, POST], f, 4, 8).mean(1) + eps) / (a_post + eps))

    # eyes: blinks (positive frontal low-frequency deflections well above the occipital level), saccades (F7/F8 antiphase)
    lf = bandpass(x[:, FP + OCC + [_I["F7"], _I["F8"]]], 0.5, 4.0)
    fp, oc = lf[:, :2].mean(1), lf[:, 2:4].mean(1)
    d["eye_lf"] = np.log10((fp.var(-1) + eps) / (oc.var(-1) + eps))
    blink = (fp - oc > THRESH["blink_uv"]) & (fp > 0.5 * THRESH["blink_uv"])    # positive at Fp, robust to the CAR
    d["blink_n"] = _events(blink, int(0.3 * FS), max_len=int(0.5 * FS)).astype(np.float32)  # delta/K-complexes are longer
    f7, f8 = lf[:, 4], lf[:, 5]
    sacc = (np.abs(f7 - f8) > THRESH["sacc_uv"]) & (np.sign(f7) != np.sign(f8))
    d["sacc_n"] = _events(sacc, int(0.3 * FS)).astype(np.float32)

    # sleep: central spindle bursts, diffuse delta
    c = bandpass(x[:, CENT].mean(1), 12, 15)
    env = np.abs(hilbert(c, axis=-1))
    d["spindle"] = np.percentile(env, 95, axis=-1) / (np.median(env, axis=-1) + eps)
    d["sigma_rel"] = band(P[:, CENT], f, 12, 15).mean(1) / (band(P[:, CENT], f, 1, 30).mean(1) + eps)
    m = mask.astype(np.float32)
    tot = lambda lo, hi: (band(P, f, lo, hi) * m).sum(1) / np.maximum(m.sum(1), 1)
    d["delta_rel"] = tot(0.5, 4) / (tot(0.5, 30) + eps)

    # artefacts
    hf = band(P[:, TEMP], f, 30, 45) / (band(P[:, TEMP], f, 1, 45) + eps)
    d["emg"] = np.log10(hf.max(1) + eps)
    rms = np.sqrt((x ** 2).mean(-1))
    rms_p = np.where(mask, rms, np.nan)
    med = np.nanmedian(rms_p, 1)
    d["amp"] = med
    d["dominance"] = np.nanmax(rms_p, 1) / (med + eps)
    dx = np.diff(x, axis=-1)
    mad = 1.4826 * np.median(np.abs(dx - np.median(dx, -1, keepdims=True)), -1) + 1e-3
    d["step_z"] = np.where(mask, np.abs(dx).max(-1) / mad, 0).max(1)

    # focal transients: Teager energy of the spectrally whitened signal
    X = np.fft.rfft(x, axis=-1)
    fx = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    p2 = np.abs(X) ** 2
    k = max(1, int(round(1.0 / (fx[1] - fx[0]))))                          # +-1 Hz smoothing
    cs = np.cumsum(np.pad(p2, [(0, 0), (0, 0), (k, k)], mode="edge"), -1)
    sm = (cs[..., 2 * k:] - cs[..., :-2 * k]) / (2 * k)
    W = X / np.sqrt(sm[..., : X.shape[-1]] + eps)
    W[..., (fx < 0.5) | (fx > 45)] = 0
    w = np.fft.irfft(W, n=x.shape[-1], axis=-1)
    w = w / (1.4826 * np.median(np.abs(w), -1, keepdims=True) + eps)
    psi = w[..., 1:-1] ** 2 - w[..., :-2] * w[..., 2:]
    z = psi / (np.median(np.abs(psi), -1, keepdims=True) + eps)
    exc = maximum_filter1d((z > THRESH["teager_z"]).astype(np.uint8), size=11, axis=-1) > 0
    exc &= mask[..., None]
    nch = exc.sum(1)
    eye_only = exc[:, EYE].sum(1) == nch
    ev = (nch >= 2) & (nch <= 10) & ~eye_only
    d["ev_n"] = _events(ev, int(0.2 * FS)).astype(np.float32)
    wm = np.where(mask[..., None], w, np.nan)
    kurt = np.nanmean(wm ** 4, -1) / (np.nanmean(wm ** 2, -1) ** 2 + eps) - 3
    d["kurt_w"] = np.nanmax(np.where(mask, kurt, np.nan), 1)
    d["n_ch"] = mask.sum(1).astype(np.float32)
    # adaptive PDR-centred relative power (handles clinically slowed 6.5-8 Hz PDRs)
    pdr_p = np.array([band(P[i:i + 1, POST], f, max(5.0, float(d["pdr_hz"][i]) - 1.5),
                           min(15.5, float(d["pdr_hz"][i]) + 1.5)).mean() for i in range(n)], np.float32)
    d["pdr_rel"] = pdr_p / (band(P[:, POST], f, 1, 30).mean(1) + eps)
    # ECG/QRS periodicity proxy on temporal/posterior channels (autocorrelation peak at 0.45-1.35 s, 44-133 bpm)
    ac_src = w[:, TEMP + [_I["O1"], _I["O2"]]] ** 2
    ac_src = ac_src - ac_src.mean(-1, keepdims=True)
    A_f = np.fft.rfft(ac_src, n=2 * x.shape[-1], axis=-1)
    ac = np.fft.irfft(A_f * np.conj(A_f), n=2 * x.shape[-1], axis=-1)[..., : x.shape[-1]]
    ac = ac / (ac[..., :1] + eps)
    lo_lag, hi_lag = int(0.45 * FS), min(x.shape[-1] - 1, int(1.35 * FS))
    d["ecg_ac"] = np.nanmax(ac[..., lo_lag:hi_lag], axis=(1, 2)).astype(np.float32)
    return {k: np.asarray(v, np.float32) for k, v in d.items()}


# ------------------------------------------------------------------------------------------------
_CALIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "curate_calib.json")


def load_calib(path: str = _CALIB) -> dict | None:
    return json.load(open(path)) if os.path.exists(path) else None


def feature_matrix(d: dict) -> np.ndarray:
    return np.stack([d[k] for k in FEATURES], 1).astype(np.float64)


def p_eyes_closed(d: dict, calib: dict | None = None) -> np.ndarray:
    calib = calib or load_calib()
    if calib is None:
        raise FileNotFoundError("curate_calib.json missing: run scripts/calibrate_curation.py")
    F = (feature_matrix(d) - np.asarray(calib["mu"])) / np.asarray(calib["sd"])
    return 1.0 / (1.0 + np.exp(-(F @ np.asarray(calib["coef"]) + calib["intercept"])))


def label(d: dict, calib: dict | None = None) -> dict:
    """-> vig [n] int8 (index into VIG), art [n] bool, p_ec [n]."""
    t = THRESH
    p = p_eyes_closed(d, calib)
    art = ((d["emg"] > t["emg"]) | (d["dominance"] > t["dominance"]) | (d["step_z"] > t["step_z"])
           | (d["amp"] > t["amp_uv"]))
    eyes_still = d["blink_n"] <= 1
    sleep = eyes_still & (((d["spindle"] > t["spindle"]) & (d["sigma_rel"] > t["sigma_rel"])
                           & (d["pdr_prom"] < t["pdr_sleep"]))
                          | ((d["delta_rel"] > t["delta_rel"]) & (d["pdr_prom"] < t["pdr_low"])))
    ec = (p > t["p_ec"]) & (d["blink_n"] <= t["blink_ec_max"]) & ~sleep
    drowsy = eyes_still & (p < 0.5) & (d["theta_alpha"] > t["theta_alpha"]) & (d["pdr_prom"] < t["pdr_low"]) & ~sleep
    eo = (p < 1 - t["p_ec"]) & (d["blink_n"] >= 1) & ~sleep
    vig = np.zeros(len(p), np.int8)
    vig[eo] = VIG.index("EO")
    vig[drowsy] = VIG.index("DROWSY")
    vig[ec] = VIG.index("EC")
    vig[sleep] = VIG.index("SLEEP")
    return {"vig": vig, "art": art, "p_ec": p.astype(np.float32)}
