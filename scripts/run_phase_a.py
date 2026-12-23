"""Participant-grouped representation probes on LEMON."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.signal import csd as sp_csd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from chiku.embed import compose  # noqa: E402
from chiku.eta_adapter import ChikuEncoder  # noqa: E402
from chiku.physics import Background, Field, whiten  # noqa: E402
from downstream_local import lemon_bank  # noqa: E402


def rankme(F: np.ndarray) -> float:
    """RankMe effective rank = exp(-sum p_i log p_i) on centered singular values."""
    X = F - F.mean(0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def participation(F: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh(np.cov(F, rowvar=False)), 0, None)
    return float(ev.sum() ** 2 / ((ev ** 2).sum() + 1e-12))


def r2_cv(F: np.ndarray, Y: np.ndarray, g: np.ndarray) -> float:
    pred = np.zeros_like(Y)
    for tr, te in GroupKFold(5).split(F, Y, g):
        sc = StandardScaler().fit(F[tr])
        A, B = sc.transform(F[tr]), sc.transform(F[te])
        if A.shape[1] > 256:
            p = PCA(min(256, len(tr) - 1), random_state=0).fit(A)
            A, B = p.transform(A), p.transform(B)
        sy = StandardScaler().fit(Y[tr])
        m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(A, sy.transform(Y[tr]))
        pred[te] = sy.inverse_transform(m.predict(B))
    ss_res = ((Y - pred) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-12
    return float(np.mean(1.0 - ss_res / ss_tot))


def auc_cv(F: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    probs = np.zeros(len(y), dtype=np.float64)
    for tr, te in GroupKFold(5).split(F, y, g):
        sc = StandardScaler().fit(F[tr])
        A, B = sc.transform(F[tr]), sc.transform(F[te])
        if A.shape[1] > 128:
            p = PCA(min(128, len(tr) - 1), random_state=0).fit(A)
            A, B = p.transform(A), p.transform(B)
        clf = LogisticRegression(C=0.1, max_iter=500, class_weight="balanced").fit(A, y[tr])
        probs[te] = clf.predict_proba(B)[:, 1]
    return float(roc_auc_score(y, probs))


def compute_targets(X: np.ndarray):
    bg, fld = Background(), Field()
    P_list, K_list = [], []
    for i in range(0, len(X), 128):
        x = torch.from_numpy(X[i:i + 128]).float()
        P_list.append(bg(x)["power"].numpy())
        w = whiten(fld(x)["v"])
        k = ((w - w.mean(-1, keepdim=True)) ** 4).mean(-1) / w.var(-1).clamp(min=1e-6) ** 2 - 3.0
        K_list.append(torch.log1p(k.clamp(min=-0.9)).numpy())
    P_raw = np.concatenate(P_list)
    P_pca = PCA(16, random_state=0).fit_transform(StandardScaler().fit_transform(P_raw))
    K_raw = np.concatenate(K_list)
    return P_raw, P_pca, K_raw


def run_a8_imag_csd(X: np.ndarray, y: np.ndarray, g: np.ndarray, P_raw: np.ndarray, K_raw: np.ndarray):
    """A8: Real CSD (Background) vs. Imaginary Quad-Spectrum (phase-lag) + non-Gaussian kurtosis."""
    # Compute imaginary part of cross-spectral density across 5 canonical bands on all pairs
    fs = 200.0
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    n_win, n_ch, _ = X.shape
    iu = np.triu_indices(n_ch, k=1)
    # Fast batched rFFT cross-spectrum over 2-s Hanning sub-segments (5 segments per 10s window)
    seg = X.reshape(n_win, n_ch, 5, 400)
    win = np.hanning(400)[None, None, None, :]
    F = np.fft.rfft(seg * win, axis=-1)  # [N, C, 5, 201]
    freqs = np.fft.rfftfreq(400, 1.0 / fs)
    # Cross-spectrum S[n, i, j, f] = mean_s F_i * conj(F_j)
    imag_feats, real_feats = [], []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        Fb = F[..., m]  # [N, C, 5, Fb]
        # [N, C, C] mean over 5 segs and band freqs
        S = np.einsum("ncsf,ndsf->ncd", Fb, np.conj(Fb)) / (5.0 * max(1, m.sum()))
        # Normalize to coherency so scale matches log-power
        diag = np.sqrt(np.clip(np.real(np.diagonal(S, axis1=1, axis2=2)), 1e-12, None))
        coh = S / (diag[:, :, None] * diag[:, None, :] + 1e-12)
        imag_feats.append(np.imag(coh)[:, iu[0], iu[1]])
        real_feats.append(np.real(coh)[:, iu[0], iu[1]])
    Im = np.concatenate(imag_feats, axis=1)
    Re = np.concatenate(real_feats, axis=1)
    res = {
        "lemon_auroc_bg_power_real_csd": auc_cv(P_raw, y, g),
        "lemon_auroc_real_coherency": auc_cv(Re, y, g),
        "lemon_auroc_imag_quad_spectrum": auc_cv(Im, y, g),
        "lemon_auroc_kurtosis_nongauss": auc_cv(K_raw, y, g),
        "lemon_auroc_bg_plus_imag": auc_cv(np.concatenate([P_raw, Im], axis=1), y, g),
        "lemon_auroc_bg_plus_kurt": auc_cv(np.concatenate([P_raw, K_raw], axis=1), y, g),
        "lemon_auroc_bg_plus_imag_plus_kurt": auc_cv(np.concatenate([P_raw, Im, K_raw], axis=1), y, g),
    }
    res["delta_imag_over_bg"] = res["lemon_auroc_bg_plus_imag"] - res["lemon_auroc_bg_power_real_csd"]
    res["delta_kurt_over_bg"] = res["lemon_auroc_bg_plus_kurt"] - res["lemon_auroc_bg_power_real_csd"]
    return res


def run_a5_kriging(X: np.ndarray, g: np.ndarray):
    """A5: Subject-disjoint linear spatial, temporal, and spatiotemporal kriging R2 under BOTH
    single-channel random patch masks AND actual training block + whole-site masks."""
    uniq_s = np.unique(g)
    rng = np.random.default_rng(42)
    perm_s = rng.permutation(uniq_s)
    tr_s = set(perm_s[: int(0.7 * len(perm_s))].tolist())
    is_tr = np.array([s in tr_s for s in g])
    is_te = ~is_tr
    mu = X.mean(-1, keepdims=True)
    sd = X.std(-1, keepdims=True) + 1e-5
    Xn = (X - mu) / sd                                           # [N, 19, 2000]
    patches = Xn.reshape(len(X), 19, 40, 50)                     # [N, 19, 40, 50]

    # 1) Single-channel patch mask (18 visible channels at t=20, and/or t=19,21 temporal neighbors)
    spat_r2, temp_r2, both_r2 = [], [], []
    # Subsample up to 400 train / 200 test windows uniformly across disjoint subjects
    tr_idx = np.nonzero(is_tr)[0][:400]
    te_idx = np.nonzero(is_te)[0][:200]
    for c in range(19):
        others = [j for j in range(19) if j != c]
        y_tr = patches[tr_idx, c, 20, :].reshape(-1)
        y_te = patches[te_idx, c, 20, :].reshape(-1)
        var_te = float(np.var(y_te)) + 1e-12
        # Spatial-only (18 neighboring channels at same sample)
        Xs_tr = patches[tr_idx][:, others, 20, :].transpose(0, 2, 1).reshape(-1, 18)
        Xs_te = patches[te_idx][:, others, 20, :].transpose(0, 2, 1).reshape(-1, 18)
        rs = RidgeCV(alphas=[1e-2, 1e-1, 1.0, 10.0]).fit(Xs_tr, y_tr)
        spat_r2.append(1.0 - float(np.mean((y_te - rs.predict(Xs_te)) ** 2)) / var_te)
        # Temporal-only (same channel t=19 and t=21 patch -> predict t=20 patch)
        Xt_tr = np.concatenate([patches[tr_idx, c, 19, :], patches[tr_idx, c, 21, :]], axis=1)
        Xt_te = np.concatenate([patches[te_idx, c, 19, :], patches[te_idx, c, 21, :]], axis=1)
        rt = RidgeCV(alphas=[1e-1, 1.0, 10.0, 100.0]).fit(Xt_tr, patches[tr_idx, c, 20, :])
        pred_t = rt.predict(Xt_te).reshape(-1)
        temp_r2.append(1.0 - float(np.mean((y_te - pred_t) ** 2)) / var_te)
        # Spatiotemporal (18 spatial + patch temporal summary)
        Xb_tr = np.concatenate([patches[tr_idx][:, others, 20, :].reshape(len(tr_idx), -1), Xt_tr], axis=1)
        Xb_te = np.concatenate([patches[te_idx][:, others, 20, :].reshape(len(te_idx), -1), Xt_te], axis=1)
        rb = RidgeCV(alphas=[1.0, 10.0, 100.0, 1000.0]).fit(Xb_tr, patches[tr_idx, c, 20, :])
        pred_b = rb.predict(Xb_te).reshape(-1)
        both_r2.append(1.0 - float(np.mean((y_te - pred_b) ** 2)) / var_te)

    # 2) Actual block mask: all 19 channels hidden for 6 consecutive patches (t=17..22, 1.5s),
    # predict center patch t=20 purely from flanking temporal boundaries t=16 and t=23 across all 19 channels
    blk_r2 = []
    Xf_tr = np.concatenate([patches[tr_idx, :, 16, :].reshape(len(tr_idx), -1),
                            patches[tr_idx, :, 23, :].reshape(len(tr_idx), -1)], axis=1)
    Xf_te = np.concatenate([patches[te_idx, :, 16, :].reshape(len(te_idx), -1),
                            patches[te_idx, :, 23, :].reshape(len(te_idx), -1)], axis=1)
    for c in range(19):
        rbk = RidgeCV(alphas=[10.0, 100.0, 1000.0, 1e4]).fit(Xf_tr, patches[tr_idx, c, 20, :])
        pred_k = rbk.predict(Xf_te).reshape(-1)
        y_te = patches[te_idx, c, 20, :].reshape(-1)
        blk_r2.append(1.0 - float(np.mean((y_te - pred_k) ** 2)) / (float(np.var(y_te)) + 1e-12))

    # 3) Whole-site mask with 3 dropped sites (16 visible sites)
    drop3_r2 = []
    for c in range(19):
        # Hide c plus 2 random other channels (fixed seed per c)
        others_all = [j for j in range(19) if j != c]
        rng_c = np.random.default_rng(100 + c)
        kept16 = sorted(rng_c.choice(others_all, size=16, replace=False).tolist())
        y_tr = patches[tr_idx, c, 20, :].reshape(-1)
        y_te = patches[te_idx, c, 20, :].reshape(-1)
        X16_tr = patches[tr_idx][:, kept16, 20, :].transpose(0, 2, 1).reshape(-1, 16)
        X16_te = patches[te_idx][:, kept16, 20, :].transpose(0, 2, 1).reshape(-1, 16)
        r16 = RidgeCV(alphas=[1e-2, 1e-1, 1.0, 10.0]).fit(X16_tr, y_tr)
        drop3_r2.append(1.0 - float(np.mean((y_te - r16.predict(X16_te)) ** 2)) / (float(np.var(y_te)) + 1e-12))

    return {
        "n_train_subjects": int(len(tr_s)),
        "n_test_subjects": int(len(uniq_s) - len(tr_s)),
        "single_ch_spatial_r2": float(np.mean(spat_r2)),
        "single_ch_temporal_r2": float(np.mean(temp_r2)),
        "single_ch_spatiotemporal_r2": float(np.mean(both_r2)),
        "whole_site_3dropped_spatial_r2": float(np.mean(drop3_r2)),
        "block_6patch_allch_temporal_r2": float(np.mean(blk_r2)),
    }


def run_a4_val_by_kind(runs_dir: str):
    """A4: Aggregate val_by_kind across key study checkpoints in runs_dir."""
    out = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(p))
        if not name.endswith("_r0"):
            continue
        s = json.load(open(p))
        vbk = s.get("val_by_kind", {})
        if vbk and "error" not in vbk:
            out[name] = {k: (v.get("loss", v) if isinstance(v, dict) else v) for k, v in vbk.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--runs_dir", default=os.path.join(HERE, "results", "runs_v2"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    X, y, g = lemon_bank()
    print(f"Loaded LEMON bank: X={X.shape}, subjects={len(np.unique(g))}", flush=True)
    P_raw, P_pca, K_raw = compute_targets(X)

    res = {}
    print("\n=== A8: Imaginary-CSD & Non-Gaussian Residual Audit ===", flush=True)
    res["A8_imag_csd"] = run_a8_imag_csd(X, y, g, P_raw, K_raw)
    for k, v in res["A8_imag_csd"].items():
        print(f"  {k:<36} {v:+.4f}", flush=True)

    print("\n=== A5: Subject-Disjoint Linear Kriging Audit ===", flush=True)
    res["A5_kriging"] = run_a5_kriging(X, g)
    for k, v in res["A5_kriging"].items():
        print(f"  {k:<34} {v}", flush=True)

    print("\n=== A4: Per-Kind Validation Loss Audit ===", flush=True)
    res["A4_val_by_kind"] = run_a4_val_by_kind(a.runs_dir)
    for k, v in res["A4_val_by_kind"].items():
        print(f"  {k:<28} { {kk: round(vv, 3) if isinstance(vv, (int, float)) else vv for kk, vv in v.items()} }", flush=True)

    print("\n=== A7 (Geometry/Decodability) & A1 (Layer-wise Depth) ===", flush=True)
    res["A7_geometry"] = {}
    res["A1_layers"] = {}
    for c in a.ckpts:
        enc = ChikuEncoder(c)
        name = os.path.basename(os.path.dirname(c))
        G_lp, G_gl, layer_chunks = [], [], []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = torch.from_numpy(X[i:i + 64]).float().to(enc.dev)
                eb = enc.model.embed_blocks(xb, None, None, layers=True)
                G_gl.append(eb["global"].float().cpu().numpy())
                # Build genuine learned_peak from non-layer blocks (fixed Modular.embed_blocks now retains peak/sites_peak!)
                non_layer = {k: v.float().cpu() for k, v in eb.items() if k != "layers" and not k.startswith("layer")}
                comp = compose(non_layer, enc.stats)
                G_lp.append(comp["learned_peak"].float().numpy())
                lyrs = eb.get("layers")
                if lyrs is None:
                    lyrs = [eb[k] for k in sorted([k for k in eb if k.startswith("layer")], key=lambda s: int(s[5:]))]
                if lyrs:
                    if not layer_chunks:
                        layer_chunks = [[] for _ in lyrs]
                    for li, lv in enumerate(lyrs):
                        layer_chunks[li].append(lv.float().cpu().numpy())
        G_gl = np.concatenate(G_gl)
        G_lp = np.concatenate(G_lp)
        res["A7_geometry"][name] = {
            "dim_global": int(G_gl.shape[1]),
            "rankme_global": rankme(G_gl),
            "part_ratio_global": participation(G_gl),
            "rankme_peak": rankme(G_lp),
            "R2_state_global": r2_cv(G_gl, P_pca, g),
            "R2_innov_global": r2_cv(G_gl, K_raw, g),
            "R2_state_peak": r2_cv(G_lp, P_pca, g),
            "R2_innov_peak": r2_cv(G_lp, K_raw, g),
            "lemon_auroc_peak": auc_cv(G_lp, y, g),
        }
        g7 = res["A7_geometry"][name]
        print(f"  A7 {name:<26} | RankMe={g7['rankme_global']:5.1f}/{g7['dim_global']:<3} "
              f"PR={g7['part_ratio_global']:4.1f} | R2_st={g7['R2_state_peak']:.3f} "
              f"R2_inn={g7['R2_innov_peak']:.3f} | LEMON_AUC={g7['lemon_auroc_peak']:.4f}", flush=True)
        if layer_chunks:
            l_res = []
            for li, chunks in enumerate(layer_chunks):
                Lmat = np.concatenate(chunks)
                # Pool to [N, D] if token-level
                if Lmat.ndim > 2:
                    Lmat = Lmat.reshape(Lmat.shape[0], -1, Lmat.shape[-1]).mean(1)
                l_res.append({
                    "layer": li + 1,
                    "rankme": rankme(Lmat),
                    "R2_state": r2_cv(Lmat, P_pca, g),
                    "R2_innov": r2_cv(Lmat, K_raw, g),
                    "lemon_auroc": auc_cv(Lmat, y, g),
                })
            res["A1_layers"][name] = l_res
            print(f"    A1 layers ({len(l_res)}): " +
                  " | ".join(f"L{d['layer']}:st={d['R2_state']:.2f},inn={d['R2_innov']:.2f},auc={d['lemon_auroc']:.3f}" for d in l_res),
                  flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nPhase A audits saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
