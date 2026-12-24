"""Pretrain the three-branch encoder on the cache written by build_wide_cache.py.

usage: python scripts/train_branches.py CACHE OUT '{"samples": 1600000, "d": 256, "h": 8, "trunk": 6, "fine": true, "enll": true, "gate": 0.5, "w_s": 1.0}'

The settings of all ten completed runs are in study/stage3.json. A batch draws a source, then a person with weight
1/sqrt(number of windows) per window, then a window.
"""
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chiku.branches import ThreeBranch, whitener

SHARE = {"tuh": 0.4, "clinical_in": 0.4, "openneuro": 0.2}
BATCH = 128


class Windows:
    def __init__(self, cache, split, sites=None, car=False):
        meta = np.load(f"{cache}/meta.npz")
        self.X = np.load(f"{cache}/X.npy", mmap_mode="r")
        rec = meta["rec"][: int(meta["n"])]
        keep = meta["split"][rec] == split
        if sites:
            keep &= np.isin(meta["site"][rec], sites)
        self.rec, self.mask, cov = rec, torch.from_numpy(meta["mask"]), torch.from_numpy(meta["cov"])
        self.W, self.a = whitener(cov, self.mask, car)
        live = whitener(cov, self.mask, True)[1].numpy() > 2          # drop recordings whose electrodes all carry one signal
        self.i = np.where(keep)[0]
        self.i = self.i[live[rec[self.i]]]
        person, site = meta["pid"][rec][self.i], meta["site"][rec][self.i]
        people, index = np.unique(person, return_inverse=True)
        weight = 1 / np.sqrt(np.bincount(index)[index])
        p = np.zeros(len(self.i))
        for k in np.unique(site):
            p[site == k] = weight[site == k] / weight[site == k].sum() * SHARE[k]
        self.cum, self.people = np.cumsum(p / p.sum()), len(people)

    def batch(self, n, rng):
        j = np.sort(self.i[np.searchsorted(self.cum, rng.random(n)).clip(max=len(self.i) - 1)])
        r = torch.from_numpy(self.rec[j].astype(np.int64))
        x = torch.from_numpy(np.asarray(self.X[j]))
        return (x.pin_memory() if torch.cuda.is_available() else x), self.W[r], self.a[r], self.mask[r]


def main():
    cache, out, kw = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    samples, seed, lr = kw.pop("samples", 400000), kw.pop("seed", 0), kw.pop("lr", 2e-3)
    sites, compile_ = kw.pop("sites", None), kw.pop("compile", True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out)                                                   # refuses to overwrite a run
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    train, val = (Windows(cache, s, sites, kw.get("car", False)) for s in ("train", "val"))
    net = ThreeBranch(**kw).to(dev)
    amp = lambda: torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")
    move = lambda b: [t.to(dev, non_blocking=True).float() if i < 3 else t.to(dev) for i, t in enumerate(b)]
    fixed = np.random.default_rng(1)
    val_batches = [val.batch(BATCH, fixed) for _ in range(12)]
    with torch.no_grad():                                              # statistics that standardize the state target
        x, W, a, m = map(torch.cat, zip(*[move(train.batch(BATCH, fixed)) for _ in range(16)]))
        x, W, a, m = x[:1024], W[:1024], a[:1024], m[:1024]
        if net.cfg["car"]:
            x = net.views(x, W, a, None, m)[0] * a[:, None, None]
        state, _ = net.second_targets(x, x, net.bands)
        net.sm.copy_(state.mean((0, 2)))
        net.sv.copy_(state.std((0, 2)).clamp(min=0.1))
    matrices = [p for n, p in net.named_parameters() if p.ndim == 2 and not n.startswith(("he", "hs", "hu", "inp", "amp"))]
    chosen = {id(p) for p in matrices}
    optimizers = [torch.optim.Muon(matrices, lr=lr, momentum=0.95, weight_decay=0.05),
                  torch.optim.AdamW([p for p in net.parameters() if id(p) not in chosen], lr=lr / 2, betas=(0.9, 0.95), weight_decay=0.01)]
    groups = [g for o in optimizers for g in o.param_groups]
    base = [g["lr"] for g in groups]
    steps, ready, stop = samples // BATCH, queue.Queue(12), threading.Event()

    def load(k):
        rng = np.random.default_rng([seed, k])
        while not stop.is_set():
            ready.put(train.batch(BATCH, rng))

    for k in range(3):
        threading.Thread(target=load, args=(k,), daemon=True).start()
    print(json.dumps(dict(cfg=net.cfg, parameters=sum(p.numel() for p in net.parameters()), windows=len(train.i), people=train.people, steps=steps)), flush=True)
    save = lambda u: torch.save(dict(c3=net.cfg, state=net.state_dict()), f"{out}/u{u}.pt")
    loss_fn = torch.compile(net.loss) if compile_ else net.loss
    start = time.time()
    with open(f"{out}/log.jsonl", "w") as log:
        for i in range(steps):
            scale = min(1, (i + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * i / steps)))
            for g, b in zip(groups, base):
                g["lr"] = b * scale
            with amp():
                loss, _ = loss_fn(*move(ready.get()))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            for o in optimizers:
                o.step()
                o.zero_grad(set_to_none=True)
            assert math.isfinite(loss.item())
            if (i + 1) % max(1, steps // 4) == 0 and i < steps - 4:
                save(i + 1)
            if i % 250 == 0 or i == steps - 1:
                net.eval()
                torch.manual_seed(5)
                with torch.no_grad(), amp():
                    v = [net.loss(*move(b)) for b in val_batches]
                torch.manual_seed(seed * 7919 + i)
                net.train()
                parts = {"val_" + k: float(np.mean([z[1][k].item() for z in v])) for k in v[0][1]}
                log.write(json.dumps(dict(step=i, seconds=round(time.time() - start), loss=loss.item(), grad=norm.item(),
                                          val=float(np.mean([z[0].item() for z in v])), **parts)) + "\n")
                log.flush()
    stop.set()
    save(steps)
    print("done", round(time.time() - start), flush=True)
    os._exit(0)                                                        # loader threads may be waiting on a full queue


if __name__ == "__main__":
    main()
