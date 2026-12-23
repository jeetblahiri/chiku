"""Time the front end and encoder on synthetic inputs."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from chiku.models import build, n_params  # noqa: E402
from chiku.physics import Background  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def bench_fn(fn, dev, n_warm=10, n_rep=50):
    with torch.no_grad():
        for _ in range(n_warm):
            fn()
        sync(dev)
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            sync(dev)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev_str = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(dev_str)
    hw = {
        "device": dev_str,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "N/A",
        "torch_version": torch.__version__,
    }
    print("Hardware:", hw, flush=True)

    bg = Background().to(dev).eval()
    x1 = torch.randn(1, 19, 2000, device=dev)
    x32 = torch.randn(32, 19, 2000, device=dev)
    kw = dict(backbone="cc", objective="state", masking="block", strict_mask=True)

    bg1_med, bg1_p95 = bench_fn(lambda: bg(x1), dev, n_warm=5, n_rep=30)
    bg32_med, bg32_p95 = bench_fn(lambda: bg(x32), dev, n_warm=5, n_rep=20)

    models_out = {}
    for sz in ("t1", "t2", "t3", "xs", "s", "m", "l"):
        m = build("mod", sz, **kw).to(dev).eval()
        # Exclude pretraining heads to measure actual inference encoder size
        enc_params = sum(p.numel() for p in m.enc.parameters())
        tot_params = n_params(m)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        # Split Front preprocessing vs pure encoder forward
        front1_med, _ = bench_fn(lambda: m._prep(x1, None), dev, n_warm=5, n_rep=30)
        inp1, _, wc1 = m._prep(x1, None)
        enc1_med, enc1_p95 = bench_fn(lambda: m.enc(inp1, None, wc1), dev, n_warm=10, n_rep=50)
        e2e1_med, e2e1_p95 = bench_fn(lambda: m.embed_blocks(x1), dev, n_warm=10, n_rep=40)

        e2e32_med, e2e32_p95 = bench_fn(lambda: m.embed_blocks(x32), dev, n_warm=5, n_rep=20)
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else float(enc_params * 4 / (1024 ** 2))

        models_out[sz] = {
            "enc_params": int(enc_params),
            "total_params": int(tot_params),
            "fp16_mb": round(enc_params * 2 / (1024 ** 2), 3),
            "peak_mem_mb": round(peak_mb, 2),
            "b1_front_ms": round(front1_med, 3),
            "b1_enc_ms": round(enc1_med, 3),
            "b1_e2e_ms": round(e2e1_med, 3),
            "b1_e2e_p95_ms": round(e2e1_p95, 3),
            "b1_e2e_plus_analytic_ms": round(e2e1_med + bg1_med, 3),
            "b32_e2e_ms_per_win": round(e2e32_med / 32.0, 3),
            "b32_throughput_win_s": round(32000.0 / e2e32_med, 1),
        }
        print(f"  {sz:<3} ({enc_params/1e6:5.3f}M enc) | b1: front={front1_med:.2f}ms enc={enc1_med:.2f}ms "
              f"e2e={e2e1_med:.2f}ms (+A={e2e1_med+bg1_med:.2f}ms) | b32={e2e32_med/32:.2f}ms/win "
              f"peak={peak_mb:.1f}MB", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out = {"hardware": hw, "analytic_b1_ms": round(bg1_med, 3), "analytic_b32_ms_per_win": round(bg32_med / 32.0, 3),
           "models": models_out}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
