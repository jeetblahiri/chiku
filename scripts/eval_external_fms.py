"""Adapters for published EEG checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import mne
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eegness.encoders.fm import ROSTER, FMEncoder, apply_scale, resample  # noqa: E402
from scripts.eval_benchmarks import (ALL_TASKS, BINARY_TASKS, _fit_probe,  # noqa: E402
                                     _score_predictions, load_task)

DEFAULT_MODELS = [
    "pratibha2", "axon", "reve", "luna", "cbramod", "codebrain",
    "labram", "eegpt", "biot", "eegdino", "neurorvq", "brainomni",
    "steegformer", "signaljepa", "bendr",
]


def _make_chs_info(channels: list[str], sfreq: float):
    """Build MNE chs_info with 3D standard_1005 positions for arbitrary referential or bipolar channels."""
    try:
        mont = mne.channels.make_standard_montage("colin27_1005")
    except Exception:
        mont = mne.channels.make_standard_montage("standard_1005")
    pos_map = {k.upper(): v for k, v in mont.get_positions()["ch_pos"].items()}
    alias = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8", "M1": "A1", "M2": "A2"}

    info = mne.create_info(list(channels), sfreq, "eeg")
    for ch, name in zip(info["chs"], channels):
        if "-" in name:
            a, b = name.split("-", 1)
            pa = pos_map.get(alias.get(a.upper(), a.upper()), np.zeros(3))
            pb = pos_map.get(alias.get(b.upper(), b.upper()), np.zeros(3))
            p = 0.5 * (np.asarray(pa, float) + np.asarray(pb, float))
        else:
            p = np.asarray(pos_map.get(alias.get(name.upper(), name.upper()), np.zeros(3)), float)
        ch["loc"][:3] = p
    return info["chs"]


def _build_fm_for_task(model_name: str, channels: list[str], win_s: float, device: str, protocol: str = "v2"):
    """Load pretrained FM configured for the task's exact channel list and window duration."""
    if model_name == "ubm":                                              # expects windows from ubm.prepare
        import ubm
        return ubm.build(channels, win_s, device)
    import braindecode.models as bm
    spec = ROSTER[model_name]
    chunk_s = min(win_s, spec.chunk_s) if spec.chunk_s else win_s
    n_times = int(round((spec.build_s or chunk_s) * spec.fs))
    Cls = getattr(bm, spec.cls)
    # Models that use fixed 19-ch spline or fixed referential montages need referential names;
    # for 2-ch bipolar Sleep-EDF, check whether the model supports arbitrary channels or needs spline.
    is_bipolar = any("-" in c for c in channels)
    kw = dict(chs_info=_make_chs_info(channels, spec.fs), n_times=n_times, sfreq=spec.fs, **spec.kwargs)
    if spec.strategy != "native" or (is_bipolar and spec.cls in ("BIOT", "BENDR", "CodeBrain")):
        kw["channel_strategy"] = "spline"
    if spec.filename:
        kw["filename"] = spec.filename
    if protocol == "v2":
        torch.manual_seed(0)
        np.random.seed(0)
        if spec.cls == "EEGPT":
            kw["chan_proj_type"] = "none"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Cls.from_pretrained(spec.repo, **kw)
    model = model.to(device).eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    return model, spec, chunk_s, n_params


@torch.no_grad()
def extract_fm_embeddings(model, spec, chunk_s: float, td: dict, device: str, batch: int = 32) -> np.ndarray:
    X = td["X"]
    channels = td["channels"]
    N = len(X)
    ref_maxabs = float(np.max(np.abs(np.asarray(X[:min(512, N)], dtype=np.float32)))) if spec.scale == "bank_maxabs" else None
    L = int(round(chunk_s * spec.fs))
    outs = []
    for i in range(0, N, batch):
        xb = np.asarray(X[i:i + batch], dtype=np.float32)
        xb = apply_scale(xb, spec.scale, ref_maxabs, fs=200.0)
        xb = resample(xb, 200.0, spec.fs)
        n_chunks = max(1, xb.shape[-1] // L)
        cz = []
        for k in range(n_chunks):
            seg = xb[..., k * L:(k + 1) * L]
            if seg.shape[-1] < L:
                seg = np.pad(seg, ((0, 0), (0, 0), (0, L - seg.shape[-1])))
            t = torch.as_tensor(seg, dtype=torch.float32, device=device)
            kw = {"ch_names": [c.upper() for c in channels]} if spec.fwd_ch_names else {}
            if spec.cls == "BENDR":
                for lay in ("channel_layer", "channel_tokenizer"):
                    if getattr(model, lay, None) is not None:
                        y = getattr(model, lay)(t)
                        t = y[0] if isinstance(y, tuple) else y
                enc = model.encoder(t)
                z = torch.cat([c.mean(2) for c in torch.tensor_split(enc, 4, dim=2)], 1)
            else:
                out = model(t, return_features=True, **kw)
                if isinstance(out, dict):
                    z = out.get("embedding")
                    if z is None:
                        f = out["features"]
                        z = f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)
                else:
                    z = out
                d_tok = getattr(model, "embed_dim", None)
                if z.ndim == 2 and isinstance(d_tok, int) and z.shape[1] > 16 * d_tok and z.shape[1] % d_tok == 0:
                    z = z.reshape(z.shape[0], -1, d_tok).mean(1)
            cz.append(z.float().cpu().numpy())
        outs.append(np.mean(cz, axis=0))
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--cache", default="work/cache")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tasks", nargs="+", default=["tusl", "siena", "bcic2a", "sleepedf"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev_str = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dev = torch.device(dev_str)
    print(f"eval_external_fms: device={dev_str} models={len(a.models)} tasks={a.tasks}", flush=True)

    task_data = {}
    for t in a.tasks:
        try:
            task_data[t] = load_task(t, a.cache, a.bench)
        except FileNotFoundError as e:
            print(f"  [skip] {e}", flush=True)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    for mname in a.models:
        if mname not in ROSTER:
            print(f"  [unknown model] {mname}", flush=True)
            continue
        res.setdefault(mname, {})
        for t, td in task_data.items():
            if t in res[mname] and "error" not in res[mname][t]:
                continue
            win_s = td["X"].shape[-1] / 200.0
            t0 = time.time()
            try:
                model, spec, chunk_s, n_params = _build_fm_for_task(mname, td["channels"], win_s, dev_str)
                F = extract_fm_embeddings(model, spec, chunk_s, td, dev_str, batch=a.batch)
                y, pid, split, binary, rec = td["y"], td["pid"], td["split"], td["binary"], td["rec"]
                tr, va, te = split == "train", split == "val", split == "test"
                probs, C = _fit_probe(
                    F[tr], y[tr], pid[tr],
                    F[va] if va.any() else None, y[va] if va.any() else None,
                    F[te], binary, device=dev,
                )
                m = _score_predictions(y[te], probs, binary, rec=rec[te] if rec is not None else None)
                m["C"] = C
                m["n_params"] = n_params
                m["emb_dim"] = int(F.shape[1])
                m["sec"] = round(time.time() - t0, 1)
                res[mname][t] = m
                print(f"  {mname:<12} ({n_params/1e6:5.1f}M) | {t:<9} -> {m}", flush=True)
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                res[mname][t] = {"error": str(e)[:240]}
                print(f"  {mname:<12} | {t:<9} ERROR: {e}", flush=True)
            json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
