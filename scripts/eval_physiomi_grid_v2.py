"""Test alternative virtual grids at different harmonic degrees."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from chiku.models import SIZES, CrissCross, SCALE, sincos, soft  # noqa: E402
from chiku.physics import CH19, FieldOperator, apply_operator, bandlimit, position, real_sph, whiten_ar  # noqa: E402
from eval_benchmarks import _score_predictions, load_model, load_task  # noqa: E402

GRID32 = list(CH19) + ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C1", "C2", "CP5", "CP3", "CP1", "CP2"]


class FlexibleGridClassifier(nn.Module):
    """Exact CrissCross backbone with arbitrary virtual site set S, using spherical-harmonic site signatures."""

    def __init__(self, sites: list[str], n_classes: int = 4, size: str = "s", T: int = 800,
                 pretrained_state: dict | None = None):
        super().__init__()
        d, L = SIZES[size]
        self.patch = 50
        self.P = T // self.patch
        self.embed = nn.Linear(3 * self.patch, d)
        sig = torch.tensor(real_sph(5, np.stack([position(c) for c in sites])), dtype=torch.float32)  # [S, 35]
        self.register_buffer("sig", sig)
        self.site = nn.Linear(35, d)
        self.register_buffer("time", sincos(40, d))
        h = max(2, d // 64)
        self.blocks = nn.ModuleList([CrissCross(d, h) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.1), nn.Linear(2 * d, n_classes))
        if pretrained_state is not None:
            # Transfer all encoder weights (enc.*); site linear maps ANY spherical-harmonic signature to d!
            own = self.state_dict()
            loaded = 0
            for k, v in pretrained_state.items():
                if k.startswith("enc."):
                    nk = k[4:]
                    if nk in own and own[nk].shape == v.shape and nk != "sig":
                        own[nk].copy_(v.float())
                        loaded += 1
            print(f"    loaded {loaded} pretrained tensors into {len(sites)}-site CrissCross", flush=True)

    def forward(self, inp):
        # inp: [B, S, 3, T]
        B, S, C, T = inp.shape
        P = min(self.P, T // self.patch)
        t = inp[..., : P * self.patch].reshape(B, S, C, P, self.patch).permute(0, 1, 3, 2, 4).reshape(B, S, P, -1)
        pos = self.site(self.sig)[None, :, None] + self.time[None, None, :P]
        h = self.embed(t) + pos
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        feat = torch.cat([h.mean((1, 2)), h.amax((1, 2))], dim=-1)
        return self.head(feat)


@torch.no_grad()
def precompute_grid_inputs(X: np.ndarray, chans: list[str], sites: list[str], L_deg: int,
                           device: torch.device, batch: int = 256) -> np.ndarray:
    op = FieldOperator(chans, sites=sites, L=L_deg)
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device)
        xb = bandlimit(xb, 0.5, 45.0, 200.0)
        f = apply_operator(op, xb)
        w = whiten_ar(f["v"], strict=True)
        inp = torch.stack([soft(f["v"] / SCALE), soft(f["lap"] / SCALE), soft(w, 8.0)], dim=2)
        outs.append(inp.half().cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_grid_condition(X_inp: np.ndarray, y, split, sites: list[str], device: torch.device,
                       pretrained_state: dict | None, seeds=(0, 1, 2), epochs: int = 25, batch: int = 64):
    tr = np.nonzero(split == "train")[0]
    va = np.nonzero(split == "val")[0]
    te = np.nonzero(split == "test")[0]
    lr_bb = 1e-4 if pretrained_state is not None else 5e-4
    seed_res = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = FlexibleGridClassifier(sites, n_classes=4, size="s", T=X_inp.shape[-1],
                                   pretrained_state=pretrained_state).to(device)
        bb_params = [p for n, p in m.named_parameters() if not n.startswith("head.")]
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": lr_bb, "weight_decay": 0.05},
            {"params": list(m.head.parameters()), "lr": 1e-3, "weight_decay": 0.01},
        ])
        steps_ep = max(1, (len(tr) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_ep)
        best_v, best_st = -1.0, None
        rng = np.random.default_rng(sd)

        @torch.no_grad()
        def pred(idxs):
            m.eval()
            ps = []
            for i in range(0, len(idxs), 128):
                xb = torch.from_numpy(X_inp[idxs[i:i + 128]]).to(device).float()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ps.append(F.softmax(m(xb).float(), dim=-1).cpu().numpy())
            return np.concatenate(ps, axis=0)

        for _ in range(epochs):
            m.train()
            order = rng.permutation(tr)
            for i in range(0, len(order), batch):
                ii = order[i:i + batch]
                xb = torch.from_numpy(X_inp[ii]).to(device).float()
                yb = torch.from_numpy(y[ii]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = F.cross_entropy(m(xb).float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            mv = _score_predictions(y[va], pred(va), binary=False)
            if mv["bacc"] > best_v:
                best_v = mv["bacc"]
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        mt = _score_predictions(y[te], pred(te), binary=False)
        seed_res.append(mt)
    return {
        "n_sites": len(sites),
        "bacc_mean": float(np.mean([r["bacc"] for r in seed_res])),
        "bacc_sd": float(np.std([r["bacc"] for r in seed_res], ddof=1)),
        "kappa_mean": float(np.mean([r["kappa"] for r in seed_res])),
        "seeds": seed_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="work/cache_clean")
    ap.add_argument("--bench", default="work/cache_clean/bench")
    ap.add_argument("--ckpt", required=True, help="Clean pretrained Chiku-s checkpoint")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    td = load_task("physiomi", a.cache, a.bench)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    pre_state = ck["state"]

    grids = [
        ("grid19", list(CH19), 5),
        ("grid32", GRID32, 6),
        ("native64", list(td["channels"]), 7),
    ]
    res = {}
    for gname, sites, ldeg in grids:
        t0 = time.time()
        print(f"\n[PhysioMI {gname}] ({len(sites)} sites, L={ldeg}) precomputing inputs...", flush=True)
        X_inp = precompute_grid_inputs(td["X"], td["channels"], sites, ldeg, dev)
        res[f"{gname}_scratch"] = run_grid_condition(X_inp, td["y"], td["split"], sites, dev, None)
        print(f"  {gname}_scratch: bacc={res[f'{gname}_scratch']['bacc_mean']:.2f} +/- {res[f'{gname}_scratch']['bacc_sd']:.2f}", flush=True)
        res[f"{gname}_pretrained"] = run_grid_condition(X_inp, td["y"], td["split"], sites, dev, pre_state)
        print(f"  {gname}_pretrained: bacc={res[f'{gname}_pretrained']['bacc_mean']:.2f} +/- {res[f'{gname}_pretrained']['bacc_sd']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
