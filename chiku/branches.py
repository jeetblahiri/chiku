"""The three-branch encoder of the third stage.

A shared trunk reads two copies of the recording: one scaled by its overall amplitude and one aligned by its own
channel covariance. Three branches then learn from separate targets:

  event     E   the aligned waveform of hidden 250-ms patches
  state     S   log band powers of the original signal in hidden seconds
  location  L   normalized covariance between sites, in four bands, over hidden two-second spans

Gradients from the state and location branches are reduced before they reach the trunk.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FS, PATCH, SITES = 200, 50, 19
COARSE_BANDS = ((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45), (45, 70))
FINE_BANDS = tuple((i, i + 2) for i in range(1, 31, 2)) + ((31, 37), (37, 45), (45, 70))
LOCATION_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30))
RANK = 12


class Attention(nn.Module):
    """Attention along one axis: rotary codes over time, or a learned bias between the 19 sites."""

    def __init__(self, d, heads, sites=None):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.b = nn.Parameter(torch.zeros(heads, sites, sites)) if sites else None

    def forward(self, x):
        B, N, D = x.shape
        e = D // self.h
        q, k, v = self.q(x).view(B, N, 3, self.h, e).permute(2, 0, 3, 1, 4)
        q, k = F.normalize(q, dim=-1) * e**0.5, F.normalize(k, dim=-1)
        bias = None
        if self.b is None:
            angle = torch.arange(N, device=x.device)[:, None] / (100 ** (torch.arange(0, e, 2, device=x.device) / e))
            cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)

            def rotate(u):
                a, b = u[..., ::2], u[..., 1::2]
                return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

            q, k = rotate(q), rotate(k)
        else:
            bias = self.b[None].to(q.dtype)
        return self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Attention over time at each site, attention over sites at each time, then a gated feed-forward layer."""

    def __init__(self, d, heads):
        super().__init__()
        self.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.t = Attention(d, heads)
        self.s = Attention(d, heads, SITES)
        self.w = nn.Linear(d, 8 * d // 3 * 2, bias=False)
        self.o = nn.Linear(8 * d // 3, d, bias=False)

    def forward(self, x):
        B, S, P, D = x.shape
        x = x + self.t(self.n[0](x).reshape(B * S, P, D)).view(B, S, P, D)
        x = x + self.s(self.n[1](x).transpose(1, 2).reshape(B * P, S, D)).view(B, P, S, D).transpose(1, 2)
        a, b = self.w(self.n[2](x)).chunk(2, -1)
        return x + self.o(F.silu(a) * b)


class ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


def whitener(cov, mask=None, car=False):
    """Alignment matrix (inverse square root) and amplitude of a recording, from its covariance [..., S, S].

    `mask` marks the channels that exist. With `car` the covariance is re-referenced to the average first, and the
    direction shared by all electrodes, which then carries nothing, is never amplified.
    """
    S = cov.shape[-1]
    C = cov.double()
    m = torch.ones(C.shape[:-1], dtype=torch.bool, device=C.device) if mask is None else mask
    both = (m[..., None] & m[..., None, :]).double()
    C = C * both
    H = None
    if car:
        k = m.double()
        H = torch.diag_embed(k) - k[..., None] * k[..., None, :] / k.sum(-1).clamp(min=1)[..., None, None]
        C = H @ C @ H
    power = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1) / m.sum(-1).clamp(min=1)
    eye = torch.eye(S, device=C.device, dtype=C.dtype)
    values, vectors = torch.linalg.eigh(C + power[..., None, None] * (1e-2 * eye + (~m).double().diag_embed()))
    W = (vectors * values.rsqrt()[..., None, :]) @ vectors.mT * both
    return (W if H is None else W @ H).float(), power.sqrt().float()


def gaussian_nll(mean, log_var, target):
    log_var = log_var.clamp(-6, 4)
    return 0.5 * (log_var + (target - mean) ** 2 * (-log_var).exp())


class ThreeBranch(nn.Module):
    """Defaults are the small encoder. The larger one uses d=256, h=8, trunk=6 (12.7 million parameters)."""

    def __init__(self, d=192, h=6, trunk=5, branch=2, gate=0.25, white=True, streams="ESL", w_s=0.5, w_l=0.5,
                 fine=False, enll=False, car=False):
        super().__init__()
        self.cfg = dict(d=d, h=h, trunk=trunk, branch=branch, gate=gate, white=white, streams=streams, w_s=w_s,
                        w_l=w_l, fine=fine, enll=enll, car=car)
        self.bands = FINE_BANDS if fine else COARSE_BANDS
        nb = len(self.bands)
        self.inp = nn.Linear(PATCH * (2 if white else 1), d)
        self.amp = nn.Linear(1, d)
        self.site = nn.Parameter(torch.randn(SITES, 1, d) * 0.02)
        self.hid = nn.Parameter(torch.randn(d) * 0.02)
        self.abs = nn.Parameter(torch.zeros(d))
        self.trunk = nn.ModuleList(Block(d, h) for _ in range(trunk))
        self.br = nn.ModuleDict({k: nn.Sequential(*[Block(d, h) for _ in range(branch)], nn.LayerNorm(d)) for k in streams})
        self.he = nn.Linear(d, PATCH * (2 if enll else 1))
        self.hs = nn.Linear(d, 2 * nb)
        self.hu = nn.Linear(d, 2 * RANK * len(LOCATION_BANDS))
        self.register_buffer("sm", torch.zeros(SITES, nb))
        self.register_buffer("sv", torch.ones(SITES, nb))

    def views(self, x, W, a, hide=None, mask=None):
        """Scaled and aligned copies. Hidden samples are removed before sites are mixed, so nothing leaks between sites."""
        x = x[..., : x.shape[-1] // PATCH * PATCH]
        seen = torch.ones_like(x) if hide is None else (~hide).repeat_interleave(PATCH, -1).to(x.dtype)
        if mask is not None:
            seen = seen * mask[:, :, None]
        if self.cfg.get("car"):
            x = (x - (x * seen).sum(1, keepdim=True) / seen.sum(1, keepdim=True).clamp(min=1)) * seen
        elif hide is not None:
            x = x * seen
        return (x / a.clamp(min=0.5)[:, None, None]).clamp(-15, 15), (W @ x).clamp(-15, 15)

    def encode(self, x, W, a, mask=None, hide=None):
        """Tokens [batch, site, patch, d] of each branch. x is in microvolts at 200 Hz; W and a come from `whitener`."""
        scaled, aligned = self.views(x, W, a, hide, mask)
        B, S, T = scaled.shape
        P = T // PATCH
        parts = [scaled.view(B, S, P, PATCH)] + ([aligned.view(B, S, P, PATCH)] if self.cfg["white"] else [])
        h = self.inp(torch.cat(parts, -1)) + self.site + self.amp((a.clamp(min=0.5).log()[:, None] - 3)[:, None, None])
        if hide is not None:
            h = torch.where(hide[..., None], self.hid + self.site.to(h.dtype), h)
        if mask is not None:
            h = torch.where(mask[:, :, None, None], h, (self.abs + self.site).to(h.dtype))
        for block in self.trunk:
            h = block(h)
        return {k: m(h if k == "E" else ScaleGradient.apply(h, self.cfg["gate"])) for k, m in self.br.items()}

    @staticmethod
    def second_targets(x, z, bands=COARSE_BANDS):
        """Log band power per second [B, S, n, bands] and between-site covariance per two seconds [B, m, bands, S, S]."""
        B, S, T = x.shape
        n = T // FS
        window = torch.hann_window(FS, device=x.device)
        f = torch.arange(FS // 2 + 1, device=x.device)
        power = torch.fft.rfft(x[..., : n * FS].view(B, S, n, FS) * window).abs() ** 2 / (window**2).sum() / FS
        state = torch.stack([(power[..., (f >= lo) & (f < hi)].mean(-1) + 1e-3).log() for lo, hi in bands], -1)
        m = n // 2
        Z = torch.fft.rfft(z[..., : m * 2 * FS].view(B, S, m, 2 * FS) * torch.hann_window(2 * FS, device=x.device))
        g = torch.arange(FS + 1, device=x.device) / 2
        location = []
        for lo, hi in LOCATION_BANDS:
            q = Z[..., (g >= lo) & (g < hi)].permute(0, 2, 1, 3)
            c = (q @ q.mH).real
            d = torch.diagonal(c, dim1=-2, dim2=-1).clamp(min=1e-6).sqrt()
            location.append(c / d[..., None] / d[..., None, :])
        return state, torch.stack(location, 2)

    def loss(self, x, W, a, mask):
        B, S, T = x.shape
        P = T // PATCH
        spans = P // 8
        hide = torch.rand(B, S, P, device=x.device) < 0.4                       # random patches
        blocks = torch.rand(B, spans, device=x.device).argsort(1) < max(1, round(0.25 * spans))     # and whole two-second spans
        in_block = blocks.repeat_interleave(8, 1)
        hide = hide | F.pad(in_block, (0, P - in_block.shape[1]))[:, None]
        out = self.encode(x, W, a, mask, hide)
        scaled, aligned = self.views(x, W, a, None, mask)
        x = scaled * a[:, None, None] if self.cfg.get("car") else x
        logs = {"E": 0 * x.sum()}
        if "E" in out:
            target = (aligned if self.cfg["white"] else scaled).view(B, S, P, PATCH)
            pred = self.he(out["E"]).float()
            error = gaussian_nll(*pred.chunk(2, -1), target) if self.cfg["enll"] else F.smooth_l1_loss(pred, target, reduction="none")
            valid = hide & mask[:, :, None]
            logs["E"] = (error.mean(-1) * valid).sum() / valid.sum()
        total = 2 * logs["E"]
        if "S" in out or "L" in out:
            state, location = self.second_targets(x, aligned, self.bands)
        if "S" in out:
            n = state.shape[2]
            mean, log_var = self.hs(out["S"][:, :, : n * 4].reshape(B, S, n, 4, -1).mean(3)).float().chunk(2, -1)
            valid = in_block[:, : n * 4].view(B, n, 4).all(2)[:, None] & mask[:, :, None]
            target = (state - self.sm[:, None]) / self.sv[:, None]
            logs["S"] = (gaussian_nll(mean, log_var, target).mean(-1) * valid).sum() / valid.sum().clamp(min=1)
            total = total + self.cfg["w_s"] * logs["S"]
        if "L" in out:
            m = location.shape[1]
            h = out["L"][:, :, : m * 8].reshape(B, S, m, 8, -1).mean(3)
            u, v = self.hu(h).float().view(B, S, m, len(LOCATION_BANDS), 2, RANK).permute(4, 0, 2, 3, 1, 5)
            pred = u @ v.mT
            pred = (pred + pred.mT) / 2
            pairs = (mask[:, :, None] & mask[:, None]) & ~torch.eye(S, dtype=torch.bool, device=x.device)
            valid = blocks[:, :m, None, None, None] & pairs[:, None, None]
            logs["L"] = ((pred - location) ** 2 * valid).sum() / valid.expand_as(location).sum().clamp(min=1)
            total = total + self.cfg["w_l"] * 10 * logs["L"]
        return total, {k: v.detach() for k, v in logs.items()}


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ThreeBranch(**ck["c3"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()
