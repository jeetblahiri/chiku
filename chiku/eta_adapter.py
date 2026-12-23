"""Score a Chiku checkpoint with eta through the eegness release (score_encoder), so every number is paired
with the 15 FMs of the paper (same banks, same bootstrap draws).

    enc = ChikuEncoder("runs/p1_sigma_m/embed.pt")
    score_encoder(enc, readout="chiku")       # or analytic / global / learned
"""
from __future__ import annotations

import numpy as np
import torch

from .embed import compose, raw_blocks
from .models import build
from .physics import CH19, Background, canonical


def pick_device(arch, kw=None):
    kw = kw or {}
    if torch.cuda.is_available():
        return torch.device("cuda")
    if arch == "psi" or (arch == "mod" and kw.get("backbone") == "ssm") or not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device("mps")


class ChikuEncoder:
    readouts = ("mean", "analytic", "global", "global_peak", "global_analytic", "global_peak_analytic",
                "learned", "learned_peak", "sites_peak_clean", "chiku", "chiku_peak")

    def __init__(self, path=None, arch=None, size="m", stats=None, name=None, device=None):
        kw = {}
        if path is not None:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            arch, size, stats, kw = ck["arch"], ck["size"], ck["stats"], ck.get("kw", {})
            self.model = build(arch, size, **kw) if arch else None
        if path is not None and self.model is not None:
            state = {k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            bad = [k for k in missing if not k.startswith("student.") and not k.startswith("pred")
                   and not k.startswith("to_") and not k.startswith("pnorm") and not k.startswith("mu")
                   and not k.startswith("logv") and not k.startswith("distill_") and not k.startswith("head")]
            if bad:
                raise RuntimeError(f"missing weights: {bad[:5]}")
        elif path is None:
            self.model = build(arch, size) if arch else None
        self.stats = stats
        self.arch = arch
        self.name = name or (path or arch)
        self.dev = device or pick_device(arch, kw)
        if self.model is not None:
            self.model.to(self.dev).eval()
        self.bg = Background()

    @torch.no_grad()
    def encode(self, x, ch_names, fs):
        assert abs(fs - 200) < 1e-6
        order = [[canonical(c) for c in ch_names].index(c) for c in CH19]
        x = torch.as_tensor(np.asarray(x)[:, order], dtype=torch.float32)
        blocks = {}
        if self.model is not None:
            blocks = {k: v.float().cpu() for k, v in self.model.embed_blocks(x.to(self.dev)).items()}
        blocks.update({k: v.float() for k, v in self.bg(x).items()})
        out = {k: v.numpy() for k, v in compose(blocks, self.stats).items()}
        out["mean"] = out.get("chiku", out.get("analytic"))
        return out
