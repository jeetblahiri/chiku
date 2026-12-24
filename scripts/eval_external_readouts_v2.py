"""Evaluate published EEG encoders with multiple readouts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from chiku.embed import ANALYTIC, compose  # noqa: E402
from chiku.physics import Background, apply_operator  # noqa: E402
from eegness.encoders.fm import ROSTER, apply_scale, resample  # noqa: E402
from eval_benchmarks import ALL_TASKS, _fit_probe, _score_predictions, load_model, load_task  # noqa: E402
from eval_external_fms import _build_fm_for_task  # noqa: E402


@torch.no_grad()
def extract_analytic(stats: dict, td: dict, device: torch.device, batch: int = 128) -> np.ndarray:
    # spd_log uses float64 eigendecomposition; run Background on CPU when device is MPS
    bg_dev = torch.device("cpu") if device.type == "mps" else device
    X, M, op = td["X"], td["mask"], td["op"]
    bg = Background().to(bg_dev)
    outs = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(bg_dev)
        m = None if M is None else torch.from_numpy(np.asarray(M[i:i + batch])).to(bg_dev)
        f = apply_operator(op, x) if op is not None else None
        blocks = {k: v.float() for k, v in bg(x, m if op is None else None, f).items()}
        outs.append(compose(blocks, stats)["analytic"].cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def extract_fm_mean_and_peak(model, spec, chunk_s: float, td: dict, device: str, batch: int = 32):
    """Extract both standard mean-pooled embedding (`global`) and token/sub-window mean+max (`peak`)."""
    X, channels = td["X"], td["channels"]
    N = len(X)
    ref_maxabs = float(np.max(np.abs(np.asarray(X[:min(512, N)], dtype=np.float32)))) if spec.scale == "bank_maxabs" else None
    L = int(round(chunk_s * spec.fs))
    # Also evaluate overlapping 2-s sub-windows (stride 2 s) when window >= 4 s to give external FMs a fair
    # temporal mean+max readout even when their forward() only returns a single pooled embedding!
    sub_s = 2.0 if (X.shape[-1] / 200.0) >= 4.0 and (chunk_s >= 4.0) else chunk_s
    L_sub = int(round(sub_s * spec.fs))

    g_list, p_list = [], []
    for i in range(0, N, batch):
        xb = np.asarray(X[i:i + batch], dtype=np.float32)
        xb = apply_scale(xb, spec.scale, ref_maxabs, fs=200.0)
        xb = resample(xb, 200.0, spec.fs)

        def _run_seg(seg):
            if seg.shape[-1] < L:
                seg_in = np.pad(seg, ((0, 0), (0, 0), (0, L - seg.shape[-1])))
            else:
                seg_in = seg[..., :L]
            t = torch.as_tensor(seg_in, dtype=torch.float32, device=device)
            kw = {"ch_names": [c.upper() for c in channels]} if spec.fwd_ch_names else {}
            out = model(t, return_features=True, **kw)
            tok_feat = None
            if isinstance(out, dict):
                z = out.get("embedding")
                tok_raw = out.get("tokens")
                if tok_raw is None or (torch.is_tensor(tok_raw) and tok_raw.ndim < 3):
                    tok_raw = out.get("features")
                if torch.is_tensor(tok_raw) and tok_raw.ndim >= 3:
                    tok_feat = tok_raw.reshape(tok_raw.shape[0], -1, tok_raw.shape[-1])
                if z is None:
                    z = tok_feat.mean(1)
            else:
                z = out
            d_tok = getattr(model, "embed_dim", None)
            if z.ndim == 2 and isinstance(d_tok, int) and z.shape[1] > 16 * d_tok and z.shape[1] % d_tok == 0:
                tok_feat = z.reshape(z.shape[0], -1, d_tok)
                z = tok_feat.mean(1)
            z_np = z.float().cpu().numpy()
            if tok_feat is not None and tok_feat.shape[1] > 1:
                zp_np = np.concatenate([tok_feat.mean(1).float().cpu().numpy(),
                                        tok_feat.amax(1).float().cpu().numpy()], axis=1)
            else:
                zp_np = None
            return z_np, zp_np

        n_chunks = max(1, xb.shape[-1] // L)
        cz, cp = [], []
        for k in range(n_chunks):
            z_np, zp_np = _run_seg(xb[..., k * L:(k + 1) * L])
            cz.append(z_np)
            if zp_np is not None:
                cp.append(zp_np)
        g_arr = np.mean(cz, axis=0)
        g_list.append(g_arr)
        if cp:
            # Token-level mean+max averaged/maxed over chunks
            d2 = cp[0].shape[1] // 2
            p_mean = np.mean([c[:, :d2] for c in cp], axis=0)
            p_max = np.max([c[:, d2:] for c in cp], axis=0)
            p_list.append(np.concatenate([p_mean, p_max], axis=1))
        elif n_chunks > 1:
            p_list.append(np.concatenate([np.mean(cz, axis=0), np.max(cz, axis=0)], axis=1))
        else:
            # Single-chunk model without exposed token grid: compute temporal mean+max over 2-s sub-slices
            n_sub = max(1, xb.shape[-1] // L_sub)
            if n_sub > 1:
                subs = [_run_seg(xb[..., s * L_sub:(s + 1) * L_sub])[0] for s in range(n_sub)]
                p_list.append(np.concatenate([g_arr, np.max(subs, axis=0)], axis=1))
            else:
                p_list.append(g_arr)
    return np.concatenate(g_list, axis=0), np.concatenate(p_list, axis=0)


def _fuse_equal_norm(F_fm: np.ndarray, F_ana: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    """Fuse external FM embedding with Chiku analytic features at matched expected squared norm (1/sqrt(2)),
    fitting the FM standardization strictly on training examples."""
    mu = F_fm[tr_mask].mean(0, keepdims=True)
    sd = F_fm[tr_mask].std(0, keepdims=True) + 1e-6
    z_fm = (F_fm - mu) / sd / np.sqrt(F_fm.shape[1])
    return np.concatenate([F_ana, z_fm], axis=1) / np.sqrt(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["pratibha2", "axon", "reve", "cbramod", "luna"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--bench_v2", default="")
    ap.add_argument("--stats_ckpt", required=True, help="Clean v2 checkpoint providing analytic Background stats")
    ap.add_argument("--tasks", nargs="+", default=list(ALL_TASKS) + ["erpcore_p3", "erpcore_lrp", "erpcore_n2pc"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--preds_dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev_str = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dev = torch.device(dev_str)
    _, ref_stats = load_model(a.stats_ckpt, dev)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    task_data = {}
    for t in a.tasks:
        bdir = a.bench_v2 if (t.startswith("erpcore_") and a.bench_v2) else a.bench
        try:
            td = load_task(t, a.cache, bdir)
            if t.startswith("erpcore_"):
                td["binary"] = True
            task_data[t] = td
        except FileNotFoundError:
            print(f"  [skip missing] {t}", flush=True)
    ana_cache = {}
    for t, td in task_data.items():
        t0 = time.time()
        ana_cache[t] = extract_analytic(ref_stats, td, dev)
        print(f"  [analytic] {t:<12} shape={ana_cache[t].shape} ({time.time()-t0:.1f}s)", flush=True)

    for mname in a.models:
        res.setdefault(mname, {})
        for t, td in task_data.items():
            if t in res[mname] and "global_analytic" in res[mname][t]:
                continue
            win_s = td["X"].shape[-1] / 200.0
            t0 = time.time()
            try:
                model, spec, chunk_s, n_params = _build_fm_for_task(mname, td["channels"], win_s, dev_str)
                inputs = td
                if mname == "ubm":
                    import ubm
                    inputs = dict(td, X=ubm.prepare(td))
                F_g, F_p = extract_fm_mean_and_peak(model, spec, chunk_s, inputs, dev_str, batch=a.batch)
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                y, pid, split, binary, rec = td["y"], td["pid"], td["split"], td["binary"], td["rec"]
                tr, va, te = split == "train", split == "val", split == "test"
                F_a = ana_cache[t]
                mats = {
                    "global": F_g,
                    "global_analytic": _fuse_equal_norm(F_g, F_a, tr),
                    "peak": F_p,
                    "peak_analytic": _fuse_equal_norm(F_p, F_a, tr),
                }
                res[mname][t] = {"n_params": int(n_params), "sec": round(time.time() - t0, 1)}
                psink = {}
                for ro, F in mats.items():
                    probs, C = _fit_probe(
                        F[tr], y[tr], pid[tr],
                        F[va] if va.any() else None, y[va] if va.any() else None,
                        F[te], binary, device=dev,
                    )
                    m = _score_predictions(y[te], probs, binary, rec=rec[te] if rec is not None else None)
                    m["C"] = C
                    m["emb_dim"] = int(F.shape[1])
                    if t in ("tusl", "bcic2a", "siena"):
                        n_grp = len(np.unique(pid))
                        n_folds = n_grp if n_grp <= 15 else 5
                        oof = np.zeros((len(y), td["n_classes"]), dtype=np.float64)
                        for itr, ite in GroupKFold(n_folds).split(F, y, pid):
                            F_fold = _fuse_equal_norm(F_g if "global" in ro else F_p, F_a, np.isin(np.arange(len(y)), itr)) if "analytic" in ro else F
                            pf, _ = _fit_probe(F_fold[itr], y[itr], pid[itr], None, None, F_fold[ite], binary, device=dev)
                            oof[ite] = pf
                        m["cv"] = _score_predictions(y, oof, binary)
                    res[mname][t][ro] = m
                    psink[f"{ro}__probs"] = probs.astype(np.float32)
                    psink[f"{ro}__y"] = y[te]
                    psink[f"{ro}__pid"] = pid[te]
                    if rec is not None:
                        psink[f"{ro}__rec"] = rec[te]
                if a.preds_dir:
                    os.makedirs(a.preds_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(a.preds_dir, f"ext_{mname}__{t}.npz"), **psink)
                g_k = "auroc_rec" if t == "tuab" else ("auroc" if binary else "bacc")
                print(f"  {mname:<10} | {t:<9} | g={res[mname][t]['global'][g_k]:.2f} "
                      f"g+A={res[mname][t]['global_analytic'][g_k]:.2f} "
                      f"pk={res[mname][t]['peak'][g_k]:.2f} "
                      f"pk+A={res[mname][t]['peak_analytic'][g_k]:.2f}", flush=True)
            except Exception as e:
                res[mname][t] = {"error": str(e)[:240]}
                print(f"  {mname:<10} | {t:<9} ERROR: {e}", flush=True)
            json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
