"""Pretrain one Chiku engine (or the MAE baseline), then fit embedding statistics and run frozen probes.

    python -m chiku.train --arch sigma --size m --samples 2000000 --cache CACHE --out RUN_DIR
    python -m chiku.train --arch mod --model_kw '{"backbone": "cc", "objective": "rec", "target": "white"}' \
        --select '{"vig": ["EC"], "art": "exclude", "hours": 100}' --size s --cache CACHE --out RUN_DIR

Logs: RUN_DIR/log.jsonl (train and validation losses), RUN_DIR/summary.json (parameters, FLOPs, data,
final validation losses, downstream), RUN_DIR/embed.pt (what is needed to embed: weights + statistics + model options). When CACHE holds curate.npz,
summary.json also gets the final validation loss on each kind of window (eyes closed, eyes open, drowsy, sleep,
artefact, event-rich, clean): where in the data the pretext loss is spent and gained (study diagnostic A4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from . import downstream
from .data import Corpus, Loader
from .embed import fit_stats
from .models import build, n_params


def parse_json(v):
    v = (v or "").strip().strip("'")
    if not v:
        return {}
    if v.startswith("@"):
        return json.load(open(v[1:]))
    return json.loads(v)


AUDIT = {"EC": {"vig": ["EC"]}, "EO": {"vig": ["EO"]}, "DROWSY": {"vig": ["DROWSY"]}, "SLEEP": {"vig": ["SLEEP"]},
         "artefact": {"art": "only"}, "events": {"min_events": 1, "art": "exclude"}, "clean": {"art": "exclude"}}


def audit(model, cache, span, device, batch, n_batches=8):
    """Validation loss on validation patients' windows of each kind (min_frac 2/3 for multi-block spans)."""
    from .data import Corpus
    out = {}
    for name, sel in AUDIT.items():
        try:
            c = Corpus(cache, span, select=sel, select_val=True)
        except RuntimeError:
            continue
        v = validate(model, c, device, n_batches, batch)
        v["n_val_windows"] = int(len(c.splits["val"]["start"]))
        out[name] = v
    return out


def lr_at(step, total, base, warm=0.03, floor=0.05):
    w = max(1, int(total * warm))
    if step < w:
        return base * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


class Lion(torch.optim.Optimizer):
    """EvoLved Sign Momentum (Chen et al., 2023): decoupled weight decay + sign update."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.99), weight_decay=0.1):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr, (b1, b2), wd = g["lr"], g["betas"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                if wd:
                    p.mul_(1.0 - lr * wd)
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                u = m.mul(b1).add(p.grad, alpha=1.0 - b1).sign_()
                p.add_(u, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1.0 - b2)
        return loss


def _zeropower_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalisation (Jordan et al., Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    trans = X.shape[0] > X.shape[1]
    if trans:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if trans else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum Orthogonalised by Newton-Schulz for 2D hidden matrices; decoupled AdamW for all other groups."""

    def __init__(self, params, lr=1e-2, momentum=0.95, betas=(0.9, 0.95), weight_decay=0.05):
        super().__init__(params, dict(lr=lr, momentum=momentum, betas=betas, weight_decay=weight_decay,
                                      use_muon=False))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr, wd, use_m = g["lr"], g["weight_decay"], g.get("use_muon", False)
            if use_m:
                mom = g["momentum"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.mul_(mom).add_(p.grad)
                    u = p.grad.add(buf, alpha=mom)                           # Nesterov momentum
                    o = _zeropower_ns(u)
                    scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o, alpha=-lr * scale)
            else:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(p.grad, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** st["step"])
                    vh = st["v"] / (1.0 - b2 ** st["step"])
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(mh, vh.sqrt().add_(1e-8), value=-lr)
        return loss


def _file_sha256(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return ""


def _log_grad_strata_fn(model, cache, span, device, batch, seed=777) -> dict:
    """Measure per-stratum gradient norms and pairwise cosine alignment on validation patients
    under the active pretraining loss (direct empirical test of rare-event gradient dominance)."""
    from .data import Corpus
    strata = {"clean": {"art": "exclude"}, "artefact": {"art": "only"}, "events": {"min_events": 1, "art": "exclude"}}
    params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("teacher.")]
    grads = {}
    norms = {}
    losses = {}
    was_train = model.training
    model.train()
    for name, sel in strata.items():
        try:
            c = Corpus(cache, span, select=sel, select_val=True)
        except RuntimeError:
            continue
        rng = np.random.default_rng(seed)
        model.zero_grad(set_to_none=True)
        n_b = 4
        tot_loss = 0.0
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            for _ in range(n_b):
                x, m = c.sample(batch, rng, "val")
                x, m = torch.from_numpy(x).to(device).float(), torch.from_numpy(m).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, _ = model.pretrain_loss(x, m)
                (loss / n_b).backward()
                tot_loss += float(loss.detach()) / n_b
        gvec = torch.cat([p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1) for p in params])
        norms[name] = float(gvec.norm().item())
        losses[name] = tot_loss
        grads[name] = gvec
        model.zero_grad(set_to_none=True)
    cos = {}
    keys = sorted(grads)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            denom = max(norms[a] * norms[b], 1e-12)
            cos[f"{a}_vs_{b}"] = float(torch.dot(grads[a], grads[b]).item() / denom)
    if not was_train:
        model.eval()
    return {"grad_norms": norms, "losses": losses, "cosines": cos}


def _is_no_decay(name: str, p: torch.Tensor) -> bool:
    """Never apply weight decay to 1D params, SSM dynamics (log_a, w, c, D), FiLM, or identity-init spatial mix."""
    if p.ndim < 2:
        return True
    parts = name.split(".")
    if any(k in parts for k in ("ssm", "mix", "film", "mtok", "site", "time")):
        return True
    return False


def _is_hidden_matrix(name: str, p: torch.Tensor) -> bool:
    """True for 2D hidden weight matrices inside transformer/conv/SSM blocks (for muP & Muon)."""
    if p.ndim != 2 or _is_no_decay(name, p):
        return False
    parts = name.split(".")
    if any(k in parts for k in ("embed", "head", "head_logv", "mu", "logv", "proj", "to_lat", "to_white", "distill_proj")):
        return False
    return True


def build_optimizer(named_params, opt_name: str, base_lr: float, d: int, wd: float, beta2: float,
                    lr_scale: str, device_type: str):
    """Build optimizer with muP width scaling (optional) and SSM/norm weight-decay exclusion."""
    # Under muP (Yang et al., 2022) for Adam-family: hidden 2D & output heads scale as (128 / d),
    # while input embeddings / 1D / SSM dynamics stay at O(1).
    mup_mult = (128.0 / d) if lr_scale == "mup" else 1.0
    groups_map: dict = {}
    for name, p in named_params:
        nd = _is_no_decay(name, p)
        hid = _is_hidden_matrix(name, p)
        is_out = any(k in name.split(".") for k in ("head", "head_logv", "mu", "logv", "proj", "to_lat", "to_white", "distill_proj"))
        if lr_scale == "mup":
            mult = mup_mult if (hid or is_out) else 1.0
        else:
            mult = 1.0
        use_muon = (opt_name == "muon") and hid
        opt_scale = 10.0 if opt_name == "sgd" else 0.25 if opt_name == "lion" else 1.0
        # Muon uses larger base LR on orthogonalised 2D matrices (~5x AdamW)
        lr_mult = (mult * 5.0) if use_muon else (mult * opt_scale)
        key = (0.0 if nd else wd, lr_mult, use_muon)
        groups_map.setdefault(key, []).append(p)
    groups = [{"params": ps, "weight_decay": gwd, "lr": base_lr * lrm, "lr_mult": lrm, "use_muon": um}
              for (gwd, lrm, um), ps in groups_map.items()]
    if opt_name == "adamw":
        return torch.optim.AdamW(groups, lr=base_lr, betas=(0.9, beta2), fused=device_type == "cuda")
    if opt_name == "sgd":
        return torch.optim.SGD(groups, lr=base_lr, momentum=0.9, nesterov=True)
    if opt_name == "lion":
        return Lion(groups, lr=base_lr, betas=(0.9, 0.99), weight_decay=wd * 2.0)
    if opt_name == "muon":
        return Muon(groups, lr=base_lr, momentum=0.95, betas=(0.9, beta2), weight_decay=wd)
    raise ValueError(f"unknown optimizer: {opt_name}")


@torch.no_grad()
def validate(model, corpus, device, n_batches, batch):
    model.eval()
    acc: dict = {}
    rng = np.random.default_rng(777)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(777)
        for _ in range(n_batches):
            x, m = corpus.sample(batch, rng, "val")
            x, m = torch.from_numpy(x).to(device).float(), torch.from_numpy(m).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, logs = model.pretrain_loss(x, m)
            for k, v in {"loss": loss, **logs}.items():
                acc.setdefault(k, []).append(float(v))
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--size", default="m")
    ap.add_argument("--samples", type=int, default=1_000_000, help="training windows (Omega: 60-s spans)")
    ap.add_argument("--flops", type=float, default=0.0, help="compute budget; overrides --samples when > 0")
    ap.add_argument("--max_samples", type=int, default=0, help="cap on training windows under --flops (data throughput)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro_batch", type=int, default=0,
                    help="micro-batch size for gradient accumulation (0 = auto safe cap for l/xl/xxl to prevent OOM)")
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgd", "lion", "muon"])
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--lr_scale", default="mup", choices=["sp", "mup"],
                    help="muP scales hidden/output LR as 1/d and keeps input/1D/SSM at O(1); sp uses sqrt(128/d)")
    ap.add_argument("--ema_samples", type=int, default=0,
                    help="if > 0, JEPA EMA horizon in samples (invariant across IsoFLOP step counts)")
    ap.add_argument("--teacher", default="", help="S4 distillation: frozen teacher embed.pt checkpoint")
    ap.add_argument("--ckpt_every", type=int, default=2000, help="atomic mid-run checkpoint cadence (0 disables)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (recommended for small runs on H200)")
    ap.add_argument("--data_frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_batches", type=int, default=16)
    ap.add_argument("--snapshots", type=int, nargs="*", default=[], help="also save the encoder after these numbers of updates")
    ap.add_argument("--no_downstream", action="store_true")
    ap.add_argument("--log_grad_strata", action="store_true",
                    help="Log per-stratum gradient norms/cosines (clean/artefact/events) during training")
    ap.add_argument("--select", default="", help="curated training data: JSON dict or @file (chiku.data)")
    ap.add_argument("--model_kw", default="", help="model options: JSON dict or @file (chiku.modular for --arch mod)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    span = 6 if a.arch in ("omega", "chiku") else 1
    batch = a.batch if a.arch not in ("omega", "chiku") else max(16, a.batch // 4)
    if a.micro_batch > 0:
        mb = min(batch, a.micro_batch)
    elif a.size in ("xxl", "x3"):
        mb = min(batch, 32)
    elif a.size in ("l", "xl"):
        mb = min(batch, 64)
    else:
        mb = batch
    # Ensure exact divisibility for clean gradient accumulation at constant effective batch size
    while batch % mb != 0 and mb > 1:
        mb -= 1
    grad_accum = batch // mb
    sel, kw = parse_json(a.select), parse_json(a.model_kw)
    if a.cache.startswith("synth:"):                                   # the known-answer testbed (chiku.synth)
        from .synth import SynthCorpus
        corpus, c1 = SynthCorpus(a.cache[6:], span), SynthCorpus(a.cache[6:], 1)
        a.no_downstream = True
    elif a.cache.startswith("multisite:"):                             # zero-extra-disk multi-site EDF streaming
        from .streaming import StreamingMultiCorpus
        corpus = StreamingMultiCorpus(a.cache[10:], select=sel or None, seed=a.seed)
        c1 = corpus
        a.no_downstream = True
    else:
        corpus = Corpus(a.cache, span, a.data_frac, select=sel or None)
        # Subset-scoped embedding calibration: restricted-data runs fit stats strictly on their own training subset!
        c1 = corpus if span == 1 else Corpus(a.cache, 1, a.data_frac, select=sel or None)
    model = build(a.arch, a.size, **kw).to(dev)

    # Optional S4 distillation: load frozen teacher checkpoint and attach linear projector to student
    distill_teacher = None
    if a.teacher:
        tck = torch.load(a.teacher, map_location="cpu", weights_only=False)
        distill_teacher = build(tck["arch"], tck["size"], **tck.get("kw", {})).to(dev).eval()
        distill_teacher.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in tck["state"].items()}, strict=False)
        for p in distill_teacher.parameters():
            p.requires_grad_(False)
        d_t = distill_teacher.d if hasattr(distill_teacher, "d") else distill_teacher.student.norm.normalized_shape[0]
        d_s = model.d if hasattr(model, "d") else model.student.norm.normalized_shape[0]
        model.distill_proj = nn.Linear(d_s, d_t).to(dev)

    # Fit internal normalisation statistics (s_mean/w_mean) over many windows BEFORE FlopCounterMode
    if hasattr(model, "init_stats"):
        stat_rng = np.random.default_rng(a.seed + 101)
        def _stat_sampler(n):
            x, m = corpus.sample(n, stat_rng, "train")
            return torch.from_numpy(x).float(), torch.from_numpy(m)
        model.init_stats(_stat_sampler, dev, n=min(2048, max(256, batch * 16)), batch=min(128, batch))

    N = n_params(model)
    d = model.student.norm.normalized_shape[0] if hasattr(model, "student") else model.d
    if a.lr:
        base_lr = a.lr
    elif a.lr_scale == "mup":
        base_lr = 1.5e-3 * (batch / 128) ** 0.5                                 # hidden/output scaled by 128/d in groups
    else:
        base_lr = 1.5e-3 * math.sqrt(128 / d) * (batch / 128) ** 0.5
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith("teacher.")]
    params = [p for _, p in named_params]
    opt = build_optimizer(named_params, a.opt, base_lr, d, a.wd, a.beta2, a.lr_scale, dev.type)
    loader = Loader(corpus, mb, a.seed, depth=3)

    def _loss_fn(x, m, frac=0.0):
        if distill_teacher is None:
            return model.pretrain_loss(x, m, frac)
        with torch.no_grad():
            th = distill_teacher.embed_tokens(x, m)
            tgt = F.layer_norm(th.float(), (th.shape[-1],))
        inp, _, wc = model._prep(x, m)
        sh = model.enc(inp, None, wc)
        l_dist = F.smooth_l1_loss(model.distill_proj(sh).float(), tgt)
        return l_dist, {"distill": l_dist.detach()}

    # FLOPs of one optimisation step measured on a tiny micro-slice (<=4 windows) and scaled linearly to `batch`,
    # avoiding a huge transient FlopCounterMode VRAM spike on large models (xl/xxl).
    x_fc, m_fc = loader.next(dev)
    n_fc = min(4, x_fc.shape[0])
    x_sub = x_fc[:n_fc]
    m_sub = {k: v[:n_fc] for k, v in m_fc.items()} if isinstance(m_fc, dict) else m_fc[:n_fc]
    fc = FlopCounterMode(display=False)
    with fc:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, _ = _loss_fn(x_sub, m_sub)
        loss.backward()
    opt.zero_grad(set_to_none=True)
    step_flops = int(round(fc.get_total_flops() * (batch / float(n_fc))))
    del x_fc, m_fc, x_sub, m_sub, loss
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    steps = int(a.flops // step_flops) if a.flops > 0 else a.samples // batch
    if a.max_samples > 0:
        steps = min(steps, a.max_samples // batch)
    if a.compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    if a.cache.startswith("multisite:"):
        manifest_path = os.path.join(os.path.dirname(a.cache[10:]), "multisite_manifest.json")
    elif not a.cache.startswith("synth:"):
        manifest_path = os.path.join(a.cache, "patient_manifest.json")
    else:
        manifest_path = ""
    cfg = dict(vars(a), select=sel, model_kw=kw, n_params=N, width=d, base_lr=base_lr, batch_eff=batch,
               micro_batch_eff=mb, grad_accum=grad_accum, steps=steps,
               step_flops=step_flops, total_flops=step_flops * steps, train_patients=corpus.n_patients,
               train_windows=corpus.n_windows, train_hours=corpus.hours,
               hours_saturated=bool(getattr(corpus, "hours_saturated", False)),
               epochs=steps * batch * span * 10 / 3600 / max(corpus.hours, 1e-9),
               git_sha=_git_sha(),
               cli_args=sys.argv[1:],
               cache_manifest_sha256=_file_sha256(manifest_path),
               teacher_sha256=_file_sha256(a.teacher) if a.teacher else "")
    print(json.dumps(cfg), flush=True)

    # Atomic mid-run checkpoint resume (guards against server crashes on xl/xxl runs)
    ckpt_path = os.path.join(a.out, "last.pt")
    start_step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"]) + 1
        print(json.dumps({"resumed_from_step": start_step}), flush=True)

    logf = open(os.path.join(a.out, "log.jsonl"), "a" if start_step > 0 else "w")
    t0 = time.time()
    hist: dict = {}
    model.train()
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    grad_strata_log = {}
    grad_steps = {500, 1500, steps - 1} if a.log_grad_strata and distill_teacher is None and steps > 0 else set()
    def snapshot(u):
        torch.save(dict(arch=a.arch, size=a.size, kw=kw, stats=None, state=raw_model.state_dict()), os.path.join(a.out, f"u{u}.pt"))

    if 0 in a.snapshots and start_step == 0:
        snapshot(0)
    for step in range(start_step, steps):
        lr_now = lr_at(step, steps, base_lr)
        for g in opt.param_groups:
            g["lr"] = lr_now * g.get("lr_mult", 1.0)
        loss_acc = 0.0
        logs_acc: dict = {}
        for _ in range(grad_accum):
            x, m = loader.next(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss_mb, logs_mb = _loss_fn(x, m, step / max(1, steps))
            (loss_mb / grad_accum).backward()
            loss_acc = loss_acc + loss_mb.detach().float() / grad_accum
            for k, v in logs_mb.items():
                logs_acc[k] = logs_acc.get(k, 0.0) + v.detach().float() / grad_accum
        loss = loss_acc
        logs = logs_acc
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if distill_teacher is None and hasattr(raw_model, "ema"):
            if a.ema_samples > 0:
                prog = min(1.0, ((step + 1) * batch) / a.ema_samples)
                tau = 1.0 - (1.0 - 0.996) * 0.5 * (1 + math.cos(math.pi * prog))
            else:
                tau = 1.0 - (1.0 - 0.996) * 0.5 * (1 + math.cos(math.pi * step / max(1, steps)))
            raw_model.ema(tau)
        for k, v in {"loss": loss, "gn": gn, **logs}.items():
            hist.setdefault(k, []).append(v.detach().float())
        if step % 100 == 0 or step == steps - 1:
            keys = list(hist)
            vals = torch.stack([torch.stack(hist[k]).mean() for k in keys]).tolist()     # one host sync per 100 steps
            hist = {}
            if not np.isfinite(vals[0]):
                raise RuntimeError(f"non-finite loss near step {step}")
            rec = {"step": step, "samples": (step + 1) * batch, "time": time.time() - t0, **dict(zip(keys, vals))}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
        if (step + 1) % a.val_every == 0 or step == steps - 1:
            v = validate(raw_model, corpus, dev, a.val_batches * grad_accum, mb) if distill_teacher is None else {"loss": float(loss.detach())}
            rec = {"step": step, "samples": (step + 1) * batch, "time": time.time() - t0,
                   **{f"val_{k}": x for k, x in v.items()}}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(json.dumps(rec), flush=True)
        if step + 1 in a.snapshots:
            snapshot(step + 1)
        if a.ckpt_every > 0 and (step + 1) % a.ckpt_every == 0 and step < steps - 1:
            tmp = ckpt_path + ".tmp"
            torch.save({"step": step, "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp)
            os.replace(tmp, ckpt_path)
        if step in grad_steps:
            try:
                grad_strata_log[str(step)] = _log_grad_strata_fn(raw_model, a.cache, span, dev, mb)
            except Exception as e:  # noqa: BLE001
                grad_strata_log[str(step)] = {"error": f"{type(e).__name__}: {e}"}
    train_time = time.time() - t0
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    final_val = validate(raw_model, corpus, dev, a.val_batches * 4 * grad_accum, mb) if distill_teacher is None else {}
    by_kind = {}
    if distill_teacher is None and not a.cache.startswith("synth:") and os.path.exists(os.path.join(a.cache, "curate.npz")):
        try:
            by_kind = audit(raw_model, a.cache, span, dev, mb)
        except Exception as e:  # noqa: BLE001  (a diagnostic must never cost a run)
            by_kind = {"error": f"{type(e).__name__}: {e}"}

    # embedding statistics on 10-s pretraining windows, then frozen probes
    raw_model.eval()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    rng = np.random.default_rng(1)

    def sampler(n):
        x, m = c1.sample(n, rng)
        return torch.from_numpy(x).float(), torch.from_numpy(m)
    eval_bs = min(128, max(32, mb))
    stats = fit_stats(raw_model, sampler, dev, batch=eval_bs)
    keep = {k: v.half() if v.is_floating_point() else v for k, v in raw_model.state_dict().items()
            if not (k.startswith("student.") and any(s.startswith("teacher.") for s in raw_model.state_dict()))
            and not k.startswith("distill_proj.")}
    torch.save({"arch": a.arch, "size": a.size, "kw": kw, "state": keep, "stats": stats, "cfg": cfg},
               os.path.join(a.out, "embed.pt"))
    summary = dict(cfg=cfg, train_time_s=train_time, final_val=final_val, val_by_kind=by_kind)
    if grad_strata_log:
        summary["grad_strata"] = grad_strata_log
    if not a.no_downstream:
        t1 = time.time()
        summary["downstream"] = downstream.run(raw_model, stats, a.cache, dev, batch=eval_bs)
        summary["downstream_time_s"] = time.time() - t1
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    if hasattr(corpus, "close"):
        corpus.close()
    print("DONE", json.dumps(summary.get("downstream", {})), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
