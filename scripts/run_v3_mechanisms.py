#!/usr/bin/env python3
"""Timing and gradient tests for the Chiku study.

1. Amplitude-preserving multivariate Fourier phase randomization (Prichard-Theiler
   surrogate preserving exact per-channel power spectra AND inter-channel cross-spectra)
   and +100 ms circular latency shift on real human ERP CORE P300 test trials (n=640).
   Tests directly whether spectral vs. waveform vs. Dual-NLL encoders preserve phase/timing.

2. Separated shared-encoder vs. mean-head vs. variance-head gradient dissection on
   real neurologist-annotated TUSZ seizure windows (label=1), matched clean background
   (label=0, max|x|<=150 uV), and high-amplitude non-seizure artefact-like windows
   (label=0, max|x|>250 uV) under identical masks across all 3 seeds of the matched
   Phase-1 arms.

Outputs: results/benchmarks_v2/v3_mechanisms.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chiku.embed import compose, raw_blocks
from chiku.models import build
from chiku.physics import CH19, Background, FieldOperator


def load_full_model(run_dir: Path, device: torch.device):
    ck = torch.load(run_dir / "embed.pt", map_location="cpu", weights_only=False)
    model = build(ck["arch"], ck["size"], **ck.get("kw", {}))
    state = {k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    return model.to(device).eval(), ck["stats"], ck.get("cfg", {}), missing, unexpected


def multivariate_phase_randomize(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Prichard-Theiler multivariate phase surrogate.
    Applies the SAME random phase shift phi(f) ~ U[-pi, pi] across all channels at each
    frequency bin 0 < f < fs/2. Preserves BOTH per-channel power spectra AND inter-channel
    cross-spectral density / coherency identically while destroying waveform phase & timing.
    """
    N, C, T = X.shape
    F = np.fft.rfft(X.astype(np.float64), axis=-1)  # [N, C, K]
    K = F.shape[-1]
    phases = rng.uniform(-np.pi, np.pi, size=(N, 1, K))
    phases[:, :, 0] = 0.0
    if T % 2 == 0:
        phases[:, :, -1] = 0.0
    F_rot = F * np.exp(1j * phases)
    X_surr = np.fft.irfft(F_rot, n=T, axis=-1).astype(np.float32)
    return X_surr


def circular_latency_shift(X: np.ndarray, shift_samples: int = 20) -> np.ndarray:
    """Circular +100 ms shift at 200 Hz: preserves PSD, cross-spectra, and amplitude distribution."""
    return np.roll(X, shift=shift_samples, axis=-1).copy()


def extract_features_and_tokens(model, stats, X_np: np.ndarray, op, device: torch.device, batch: int = 128):
    feats_lp, feats_gl, tok_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(X_np), batch):
            xb = torch.from_numpy(X_np[i : i + batch]).to(device=device, dtype=torch.float32)
            inp, st, wc = model._prep(xb, None, op)
            h = model.enc(inp, None, wc)  # [B, S, P, d]
            tok_list.append(h.float().cpu())
            rb = {k: v.float().cpu() for k, v in model.embed_blocks(xb, None, op).items()}
            comp = compose(rb, stats)
            feats_lp.append(comp["learned_peak"].cpu().numpy())
            feats_gl.append(comp["global"].cpu().numpy())
    return (
        np.concatenate(feats_lp, axis=0),
        np.concatenate(feats_gl, axis=0),
        torch.cat(tok_list, dim=0),  # [N, S, P, d]
    )


def cosine_dist_tokens(h1: torch.Tensor, h2: torch.Tensor) -> float:
    # h1, h2: [N, S, P, d]
    c = torch.nn.functional.cosine_similarity(h1.reshape(-1, h1.shape[-1]), h2.reshape(-1, h2.shape[-1]), dim=-1)
    return float((1.0 - c).mean().item())


def cosine_dist_vec(a: np.ndarray, b: np.ndarray) -> float:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return float(np.mean(1.0 - np.sum(an * bn, axis=1)))


def run_phase_sensitivity(device: torch.device) -> dict:
    ep3 = np.load(ROOT / "results/bench_cache_v2/erpcore_p3.npz", allow_pickle=False)
    X_all = ep3["X"].astype(np.float32)
    y_all = ep3["y"].astype(np.int64)
    split = ep3["split"].astype(str)
    chans = [str(c) for c in ep3["channels"].tolist()]
    op = FieldOperator(chans)

    tr = split == "train"
    va = split == "val"
    te = split == "test"

    rng = np.random.default_rng(20261218)
    X_te = X_all[te]
    X_te_phase = multivariate_phase_randomize(X_te, rng)
    X_te_shift = circular_latency_shift(X_te, shift_samples=20)  # +100 ms

    # Verify exact spectral & cross-spectral preservation
    psd_orig = np.abs(np.fft.rfft(X_te.astype(np.float64), axis=-1)) ** 2
    psd_ph = np.abs(np.fft.rfft(X_te_phase.astype(np.float64), axis=-1)) ** 2
    rel_psd_err = float(np.max(np.abs(psd_orig - psd_ph)) / np.max(psd_orig))

    # Check all complex channel cross-products in batches so the peak error includes off-diagonal terms.
    largest = error = 0.0
    for i in range(0,len(X_te),20):
        a,b=[np.fft.rfft(q[i:i+20].astype(np.float64)) for q in (X_te,X_te_phase)]
        a,b=[q[:,:,None,:]*q[:,None,:,:].conj() for q in (a,b)]
        largest=max(largest,float(abs(a).max()))
        error=max(error,float(abs(a-b).max()))
    print("Normalized maximum cross-spectrum discrepancy",error/largest)

    arms = [
        ("raw_mse_sec", "v2_p1_raw_mse_sec_s_w400k"),
        ("raw_nll_sec", "v2_p1_raw_nll_sec_s_w400k"),
        ("state_mse_sec", "v2_p1_state_mse_sec_s_w400k"),
        ("state_nll_sec", "v2_p1_state_nll_sec_s_w400k"),
        ("raw_nll_patch", "v2_p1b_raw_nll_patch_s_w400k"),
        ("dual_mse_patch", "v2_p1b_dual_mse_patch_s_w400k"),
        ("dual_nll_patch", "v2_p1b_dual_nll_patch_s_w400k"),
    ]

    results = {"n_test": int(te.sum()), "rel_psd_preservation_err": rel_psd_err, "relative_cross_spectrum_error": error/largest, "arms": {}}
    print(f"[Phase test] n_test={te.sum()}, max rel PSD error={rel_psd_err:.2e}", flush=True)

    for label, stem in arms:
        per_seed = []
        for s in (0, 1, 2):
            run_dir = ROOT / "results/runs_v2" / f"{stem}_r{s}"
            model, stats, _, _, _ = load_full_model(run_dir, device)
            # Train/val/test features on original
            F_tr, _, _ = extract_features_and_tokens(model, stats, X_all[tr], op, device)
            F_va, _, _ = extract_features_and_tokens(model, stats, X_all[va], op, device)
            F_te, G_te, H_te = extract_features_and_tokens(model, stats, X_te, op, device)
            F_ph, G_ph, H_ph = extract_features_and_tokens(model, stats, X_te_phase, op, device)
            F_sh, G_sh, H_sh = extract_features_and_tokens(model, stats, X_te_shift, op, device)

            # Tune L2 probe on original train/val, evaluate on orig vs phase-rand vs shifted test
            sc = StandardScaler().fit(F_tr)
            Xtr_s, Xva_s = sc.transform(F_tr), sc.transform(F_va)
            best_c, best_va = 0.01, -1.0
            for C in (1e-3, 1e-2, 1e-1, 1.0):
                clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced")
                clf.fit(Xtr_s, y_all[tr])
                auc_v = roc_auc_score(y_all[va], clf.predict_proba(Xva_s)[:, 1])
                if auc_v > best_va:
                    best_va, best_c = auc_v, C
            clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced").fit(Xtr_s, y_all[tr])
            auc_orig = float(roc_auc_score(y_all[te], clf.predict_proba(sc.transform(F_te))[:, 1]) * 100.0)
            auc_ph = float(roc_auc_score(y_all[te], clf.predict_proba(sc.transform(F_ph))[:, 1]) * 100.0)
            auc_sh = float(roc_auc_score(y_all[te], clf.predict_proba(sc.transform(F_sh))[:, 1]) * 100.0)

            rec = {
                "seed": s,
                "tok_cos_phase": cosine_dist_tokens(H_te, H_ph),
                "tok_cos_shift": cosine_dist_tokens(H_te, H_sh),
                "lp_cos_phase": cosine_dist_vec(F_te, F_ph),
                "lp_cos_shift": cosine_dist_vec(F_te, F_sh),
                "glob_cos_phase": cosine_dist_vec(G_te, G_ph),
                "p3_auc_orig": auc_orig,
                "p3_auc_phase": auc_ph,
                "p3_auc_shift": auc_sh,
                "p3_drop_phase": auc_orig - auc_ph,
            }
            per_seed.append(rec)
        agg = {}
        for k in ("tok_cos_phase", "tok_cos_shift", "lp_cos_phase", "lp_cos_shift", "glob_cos_phase",
                  "p3_auc_orig", "p3_auc_phase", "p3_auc_shift", "p3_drop_phase"):
            vals = [r[k] for r in per_seed]
            agg[k + "_mean"] = float(np.mean(vals))
            agg[k + "_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        results["arms"][label] = {"seeds": per_seed, "summary": agg}
        print(
            f"  {label:15s}: tok_phase={agg['tok_cos_phase_mean']:.4f} tok_shift={agg['tok_cos_shift_mean']:.4f} "
            f"| P3 orig={agg['p3_auc_orig_mean']:.2f} -> phase={agg['p3_auc_phase_mean']:.2f} "
            f"(drop={agg['p3_drop_phase_mean']:+.2f})",
            flush=True,
        )
    return results


def run_gradient_dissection(device: torch.device) -> dict:
    """Separated shared-encoder vs. mean-head vs. variance-head gradient norms on real TUSZ strata."""
    tusz_X = np.load(ROOT / "work/cache/tusz_X.npy", mmap_mode="r")
    tusz_m = np.load(ROOT / "work/cache/tusz_meta.npz")
    y = np.asarray(tusz_m["label"], dtype=np.int64)
    split = np.asarray(tusz_m["split"]).astype(str)
    # Use held-out dev+eval splits (zero overlap with pretraining!)
    ho = split != "train"
    ho_idx = np.nonzero(ho)[0]
    X_ho = np.asarray(tusz_X[ho_idx], dtype=np.float32)
    y_ho = y[ho_idx]
    max_abs = np.max(np.abs(X_ho), axis=(1, 2))

    rng = np.random.default_rng(20261218)
    idx_seiz = np.nonzero(y_ho == 1)[0]
    idx_clean = np.nonzero((y_ho == 0) & (max_abs <= 150.0))[0]
    idx_art = np.nonzero((y_ho == 0) & (max_abs > 250.0))[0]

    n_per = min(256, len(idx_seiz), len(idx_clean), len(idx_art))
    strata = {
        "seizure": X_ho[rng.choice(idx_seiz, size=n_per, replace=False)],
        "clean_bg": X_ho[rng.choice(idx_clean, size=n_per, replace=False)],
        "high_amp": X_ho[rng.choice(idx_art, size=n_per, replace=False)],
    }
    print(
        f"\n[Gradient dissection] TUSZ held-out strata (n={n_per} each; pools: seiz={len(idx_seiz)}, "
        f"clean={len(idx_clean)}, high_amp={len(idx_art)})",
        flush=True,
    )

    # Identical block + whole-site mask draw shared across all arms and strata (P=40 patches, S=19 sites)
    # Build deterministic masks per batch of 32
    B_batch = 32
    n_batches = n_per // B_batch
    shared_masks = []
    for b in range(n_batches):
        m = torch.zeros((B_batch, 19, 40), dtype=torch.bool)
        for i in range(B_batch):
            # Two 6-patch all-site temporal blocks + 2 whole sites (matches Chiku block+site masking)
            t1 = int(rng.integers(4, 14))
            t2 = int(rng.integers(22, 32))
            m[i, :, t1 : t1 + 6] = True
            m[i, :, t2 : t2 + 6] = True
            sites = rng.choice(19, size=2, replace=False)
            m[i, sites, :] = True
        shared_masks.append(m)

    arms = [
        ("raw_mse_sec", "v2_p1_raw_mse_sec_s_w400k"),
        ("raw_nll_sec", "v2_p1_raw_nll_sec_s_w400k"),
        ("state_mse_sec", "v2_p1_state_mse_sec_s_w400k"),
        ("state_nll_sec", "v2_p1_state_nll_sec_s_w400k"),
        ("dual_nll_patch", "v2_p1b_dual_nll_patch_s_w400k"),
    ]

    out = {"n_per_stratum": int(n_per), "strata_pool_sizes": {
        "seizure": int(len(idx_seiz)), "clean_bg": int(len(idx_clean)), "high_amp": int(len(idx_art))
    }, "arms": {}}

    for label, stem in arms:
        per_seed = []
        for s in (0, 1, 2):
            run_dir = ROOT / "results/runs_v2" / f"{stem}_r{s}"
            model, _, cfg, missing, _ = load_full_model(run_dir, device)
            model.train(False)
            enc_params = [p for n, p in model.named_parameters() if n.startswith("enc.")]
            mu_params = [p for n, p in model.named_parameters() if (not n.startswith("enc.")) and ("logv" not in n)]
            lv_params = [p for n, p in model.named_parameters() if "logv" in n]

            st_res = {}
            for sname, Xs in strata.items():
                g_enc_list, g_mu_list, g_lv_list, lv_mean_list, loss_list = [], [], [], [], []
                for b in range(n_batches):
                    xb = torch.from_numpy(Xs[b * B_batch : (b + 1) * B_batch]).to(device=device, dtype=torch.float32)
                    hide = shared_masks[b].to(device)
                    model.zero_grad(set_to_none=True)
                    # Call forward with explicit mask override by temporarily patching mask_batch?
                    # Cleaner: run exact forward body using model's own methods with identical `hide`!
                    c = model.cfg
                    strict = bool(c.get("strict_mask", False))
                    inp0, st0, wc0 = model._prep(xb, None, None)
                    if strict:
                        inp_vis, st_vis, wc = model._prep(xb, None, hide=hide)
                    else:
                        inp_vis, st_vis, wc = inp0, st0, wc0
                    h = model.enc(inp_vis, hide, wc)
                    if c.get("sup_scope", "default") == "sec":
                        B_h, S_h, P_h = hide.shape
                        n_sec = P_h // 4
                        sec_h = hide[:, :, : n_sec * 4].reshape(B_h, S_h, n_sec, 4).all(3).all(1)
                        sup_mask = sec_h[:, None, :].repeat_interleave(4, dim=-1).expand(B_h, S_h, n_sec * 4)
                    else:
                        sup_mask = hide

                    loss = 0.0
                    lv_vals = []
                    if c["objective"] in ("rec", "dual_mse", "mix"):
                        err = ((model.head(h).float() - model._target(inp0).float()) ** 2).mean(-1)
                        loss = loss + (err[sup_mask].mean())
                    if c["objective"] in ("rec_nll", "dual_nll"):
                        mu = model.head(h).float()
                        lv = model.head_logv(h).float().clamp(-6, 4)
                        tgt_w = model._target(inp0).float()
                        nll = 0.5 * (lv + (tgt_w - mu) ** 2 * torch.exp(-lv))
                        w_r = float(c.get("w_raw", 0.5)) if c["objective"] == "dual_nll" else 1.0
                        loss = loss + w_r * nll[sup_mask].mean()
                        lv_vals.append(float(lv[sup_mask].mean().item()))
                    if c["objective"] in ("state", "state_mse", "dual_nll", "dual_mse", "mix"):
                        B_h, S_h, P_h, D_h = h.shape
                        n_sec = st0.shape[1]
                        hs = h[:, :, : n_sec * 4].reshape(B_h, S_h, n_sec, 4, D_h).mean((1, 3))
                        sec_h = hide[:, :, : n_sec * 4].reshape(B_h, S_h, n_sec, 4).all(3).all(1)
                        mu_s = model.mu(hs).float()
                        if c["objective"] == "state_mse":
                            ls = ((mu_s - st0.float()) ** 2).mean(-1)[sec_h].mean()
                        else:
                            lv_s = model.logv(hs).float().clamp(-6, 4)
                            ls = (0.5 * (lv_s + (st0.float() - mu_s) ** 2 * torch.exp(-lv_s))).mean(-1)[sec_h].mean()
                            lv_vals.append(float(lv_s[sec_h].mean().item()))
                        loss = loss + ls

                    loss.backward()
                    gn = lambda ps: float(np.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in ps if p.grad is not None)))
                    g_enc_list.append(gn(enc_params))
                    g_mu_list.append(gn(mu_params))
                    g_lv_list.append(gn(lv_params))
                    loss_list.append(float(loss.item()))
                    if lv_vals:
                        lv_mean_list.append(float(np.mean(lv_vals)))

                st_res[sname] = {
                    "g_enc": float(np.mean(g_enc_list)),
                    "g_mu": float(np.mean(g_mu_list)),
                    "g_lv": float(np.mean(g_lv_list)),
                    "loss": float(np.mean(loss_list)),
                    "mean_logv": float(np.mean(lv_mean_list)) if lv_mean_list else None,
                }
            st_res["enc_ratio_seiz_clean"] = st_res["seizure"]["g_enc"] / max(st_res["clean_bg"]["g_enc"], 1e-12)
            st_res["enc_ratio_art_clean"] = st_res["high_amp"]["g_enc"] / max(st_res["clean_bg"]["g_enc"], 1e-12)
            st_res["mu_ratio_seiz_clean"] = st_res["seizure"]["g_mu"] / max(st_res["clean_bg"]["g_mu"], 1e-12)
            st_res["lv_ratio_seiz_clean"] = (
                st_res["seizure"]["g_lv"] / max(st_res["clean_bg"]["g_lv"], 1e-12)
                if st_res["clean_bg"]["g_lv"] > 1e-12 else None
            )
            per_seed.append(st_res)

        agg = {}
        for k in ("enc_ratio_seiz_clean", "enc_ratio_art_clean", "mu_ratio_seiz_clean"):
            vals = [r[k] for r in per_seed]
            agg[k + "_mean"] = float(np.mean(vals))
            agg[k + "_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        if per_seed[0]["seizure"]["mean_logv"] is not None:
            for sn in ("clean_bg", "seizure", "high_amp"):
                vals = [r[sn]["mean_logv"] for r in per_seed]
                agg[f"logv_{sn}_mean"] = float(np.mean(vals))
                agg[f"logv_{sn}_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            lv_r = [r["lv_ratio_seiz_clean"] for r in per_seed if r["lv_ratio_seiz_clean"] is not None]
            if lv_r:
                agg["lv_ratio_seiz_clean_mean"] = float(np.mean(lv_r))
        out["arms"][label] = {"seeds": per_seed, "summary": agg}
        lv_str = (
            f" | logv(cln/seiz/art)={agg['logv_clean_bg_mean']:.2f}/{agg['logv_seizure_mean']:.2f}/{agg['logv_high_amp_mean']:.2f}"
            if "logv_clean_bg_mean" in agg else ""
        )
        print(
            f"  {label:15s}: enc_seiz/cln={agg['enc_ratio_seiz_clean_mean']:.3f}±{agg['enc_ratio_seiz_clean_se']:.3f} "
            f"enc_art/cln={agg['enc_ratio_art_clean_mean']:.3f}±{agg['enc_ratio_art_clean_se']:.3f}{lv_str}",
            flush=True,
        )
    return out


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running v3 mechanistic verification on {device}...", flush=True)
    res = {
        "phase_sensitivity": run_phase_sensitivity(device),
        "gradient_dissection": run_gradient_dissection(torch.device("cpu")),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results/benchmarks_v2/v3_mechanisms.json"
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
