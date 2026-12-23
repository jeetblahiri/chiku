"""Chiku's embedding: the exact background statistic and the learned blocks, each block standardised with
statistics fitted on pretraining windows and scaled to unit expected squared norm, so every factor gets equal
weight in the geometry. Readouts:

  analytic   exact background only (potential power, Laplacian power, low-degree field cross-spectra)
  global     the network's mean-pooled embedding, raw (what a frozen probe of any FM sees)
  learned    standardised [global, per-site] network blocks
  chiku      [analytic, learned]: the composite
"""
from __future__ import annotations

import numpy as np
import torch

from .physics import Background, apply_operator

ANALYTIC = ("power", "laplacian", "csd")


@torch.no_grad()
def raw_blocks(model, x, mask=None, bg: Background | None = None, op=None) -> dict:
    bg = bg or Background().to(x.device)
    out = {k: v.float() for k, v in model.embed_blocks(x, mask, op).items()} if model is not None else {}
    f = apply_operator(op, x) if op is not None else None
    out.update({k: v.float() for k, v in bg(x, mask, f).items()})
    return out


@torch.no_grad()
def fit_stats(model, sampler, device, n: int = 4096, batch: int = 256) -> dict:
    acc: dict = {}
    bg = Background().to(device)
    for i in range(0, n, batch):
        x, m = sampler(batch)
        for k, v in raw_blocks(model, x.to(device), m.to(device), bg).items():
            acc.setdefault(k, []).append(v.cpu())
    st = {}
    for k, v in acc.items():
        v = torch.cat(v).double()
        st[k] = (v.mean(0).float(), v.std(0).clamp(min=1e-6).float())
    return st


def compose(blocks: dict, stats: dict) -> dict:
    z = {}
    for k, v in blocks.items():
        if k in stats:
            mu, sd = stats[k]
            z[k] = (v - mu.to(v.device)) / sd.to(v.device) / np.sqrt(v.shape[1])
    out = {}
    a = [z[k] for k in ANALYTIC if k in z]
    if a:
        out["analytic"] = torch.cat(a, 1) / np.sqrt(len(a))
    l = [z[k] for k in ("global", "sites") if k in z]
    if l:
        out["learned"] = torch.cat(l, 1) / np.sqrt(len(l))
    # Clean non-duplicated readouts (v2): global_peak = [global_mean, global_max] (2d),
    # sites_peak_clean = [global_mean, global_max, sites_mean, sites_max] (40d) with no duplicated global block.
    if "global" in z and "global_max" in z:
        out["global_peak"] = torch.cat([z["global"], z["global_max"]], 1) / np.sqrt(2)
    if all(k in z for k in ("global", "global_max", "sites", "sites_max")):
        out["sites_peak_clean"] = torch.cat([z["global"], z["global_max"], z["sites"], z["sites_max"]], 1) / 2.0
    # Legacy learned_peak preserved for backward compatibility; for v2 checkpoints with non-overlapping blocks,
    # alias learned_peak to sites_peak_clean so there is zero double-counting of global mean.
    if "sites_peak_clean" in out:
        out["learned_peak"] = out["sites_peak_clean"]
    else:
        lp = [z[k] for k in ("global", "peak", "sites_peak") if k in z]
        if lp:
            out["learned_peak"] = torch.cat(lp, 1) / np.sqrt(len(lp))
    if "global" in blocks:
        out["global"] = blocks["global"]
    if "analytic" in out and "global" in z:
        out["global_analytic"] = torch.cat([out["analytic"], z["global"]], 1) / np.sqrt(2)
    if "analytic" in out and "global_peak" in out:
        out["global_peak_analytic"] = torch.cat([out["analytic"], out["global_peak"]], 1) / np.sqrt(2)
    if "analytic" in out and "learned" in out:
        out["chiku"] = torch.cat([out["analytic"], out["learned"]], 1) / np.sqrt(2)
    if "analytic" in out and "learned_peak" in out:
        out["chiku_peak"] = torch.cat([out["analytic"], out["learned_peak"]], 1) / np.sqrt(2)
    return out
