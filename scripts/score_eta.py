"""Score Chiku checkpoints on whole or split EEG-ness banks."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from eegness.scoring import embed_banks, load_banks, pool  # noqa: E402
from eegness import abx  # noqa: E402
from eegness.abxbanks import mmi_halves  # noqa: E402

from chiku.eta_adapter import ChikuEncoder  # noqa: E402


def split_pool(E, banks, split):
    if split == "all":
        return pool(E, banks)
    h = "A" if split == "dev" else "B"
    Zs, Ms = pool({b: v for b, v in E.items() if b.endswith(f"_{h}")}, banks)
    if "mmi_state" in E:
        meta = dict(banks["mmi_state"].meta())
        subs = mmi_halves()[0 if split == "dev" else 1]
        Zs["rea"], Ms["rea"] = abx.subset(E["mmi_state"], meta, np.isin(np.asarray(meta["subject"]).astype(int), subs))
    return Zs, Ms


def score_from_embeddings(E, banks, n_boot, split="all"):
    Zs, Ms = split_pool(E, banks, split)
    s = abx.score(Zs, Ms, n_boot=n_boot, seed=0)
    return dict(eta=s.eta, families=s.families, delta75=s.threshold,
                ci={k: list(abx.ci(v)) for k, v in s.boot.items()}, P={k: list(map(float, v)) for k, v in s.P.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--readouts", nargs="+",
                    default=["analytic", "global", "global_peak", "global_analytic", "global_peak_analytic",
                             "learned", "learned_peak", "chiku", "chiku_peak"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    banks = load_banks()
    if a.split == "dev":
        active_banks = {b: bk for b, bk in banks.items() if b.endswith("_A") or b == "mmi_state"}
    elif a.split == "test":
        active_banks = {b: bk for b, bk in banks.items() if b.endswith("_B") or b == "mmi_state"}
    else:
        active_banks = banks
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    import torch
    from chiku.physics import CH19, Background, canonical
    from chiku.embed import compose
    dev = torch.device(a.device) if a.device else None
    # Precompute raw Background blocks ONCE across all checkpoints (depends only on x; stats applied per checkpoint)
    bg_dev = torch.device("cuda") if (dev is not None and dev.type == "cuda") else torch.device("cpu")
    bg_mod = Background().to(bg_dev)
    bg_cache: dict = {}
    t_bg = time.time()
    with torch.no_grad():
        for b, bank in active_banks.items():
            bg_cache[b] = {}
            order = [[canonical(c) for c in bank.ch_names].index(c) for c in CH19]
            for k in bank.keys:
                arr = np.asarray(bank.get(k))[:, order]
                outs = {}
                for i in range(0, len(arr), 128):
                    xt = torch.as_tensor(arr[i:i + 128], dtype=torch.float32, device=bg_dev)
                    for bk, bv in bg_mod(xt).items():
                        outs.setdefault(bk, []).append(bv.float().cpu())
                bg_cache[b][k] = {bk: torch.cat(vs, dim=0) for bk, vs in outs.items()}
    print(f"  [bg_cache] precomputed raw Background for {list(active_banks.keys())} in {time.time()-t_bg:.1f}s", flush=True)
    for p in a.ckpts:
        name = os.path.basename(os.path.dirname(p))
        suf = "" if a.split == "all" else f":{a.split}"
        if all(((("analytic" + suf) if r == "analytic" else f"{name}:{r}{suf}") in res) for r in a.readouts):
            continue
        t0 = time.time()
        enc = ChikuEncoder(p, name=name, device=dev)
        E = {}
        for b, bank in active_banks.items():
            outs = {}
            order = [[canonical(c) for c in bank.ch_names].index(c) for c in CH19]
            for k in bank.keys:
                o = encode_all_cached(enc, bank.get(k), order, bg_cache[b][k], bank.fs)
                for r, v in o.items():
                    outs.setdefault(r, {})[k] = v
            for r, d in outs.items():
                E.setdefault(r, {})[b] = d
        for r in a.readouts:
            key = "analytic" if r == "analytic" else f"{name}:{r}"
            key += suf
            if r == "analytic" and key in res:
                continue
            if r not in E:
                continue
            res[key] = score_from_embeddings(E[r], banks, a.n_boot, a.split)
            f = res[key]["families"]
            print(f"{key:42s} eta {res[key]['eta']:+.3f}  state {f['state']:+.3f}  event {f['event']:+.3f}  "
                  f"where {f['where']:+.3f}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


def encode_all_cached(enc, x, order, bg_blocks, fs, batch=128):
    import torch
    from chiku.embed import compose
    assert abs(fs - 200) < 1e-6
    arr = np.asarray(x)[:, order]
    blocks = dict(bg_blocks)
    if enc.model is not None:
        m_outs = {}
        with torch.no_grad():
            for i in range(0, len(arr), batch):
                xt = torch.as_tensor(arr[i:i + batch], dtype=torch.float32, device=enc.dev)
                for k, v in enc.model.embed_blocks(xt).items():
                    m_outs.setdefault(k, []).append(v.float().cpu())
        for k, vs in m_outs.items():
            blocks[k] = torch.cat(vs, dim=0)
    out = {k: v.numpy().astype(np.float32) for k, v in compose(blocks, enc.stats).items()}
    out["mean"] = out.get("chiku", out.get("analytic"))
    return out


def encode_all(enc, x, ch_names, fs, batch=64):
    import numpy as np
    outs = {}
    for i in range(0, len(x), batch):
        o = enc.encode(x[i:i + batch], ch_names, fs)
        for k, v in o.items():
            outs.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
    return {k: np.concatenate(v) for k, v in outs.items()}


if __name__ == "__main__":
    main()
