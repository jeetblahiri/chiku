"""Chiku model zoo. Every model reads the same physics front-end (chiku.physics.Field): the band-limited
potential and surface Laplacian at 19 virtual sites, reconstructed from whatever montage was recorded,
plus per-site observability. They differ only in what they learn and how.

  mae    baseline: channel x 0.5-s patch tokens, transformer, masked raw-patch reconstruction (the
         LaBraM/CBraMod/REVE family's objective). The control every Chiku engine must beat.
  sigma  Chiku-Sigma, field-token transformer. Tokens are (virtual site x 0.25 s) patches of potential,
         Laplacian and whitened innovation; site identity is the site's spherical-harmonic signature
         (so any montage maps onto it); criss-cross attention. Objective: JEPA (EMA-teacher latent
         prediction) at innovation-salient masks plus reconstruction of the *whitened* masked field, so
         the loss is about morphology and phase, never about the power the background statistic already
         gives exactly.
  psi    Chiku-Psi, oscillator field model. Each layer is a bank of learnable damped oscillators (a
         bidirectional complex-diagonal linear state-space model: the linearised neural mass near a Hopf
         bifurcation), shared across sites, with attention across sites; continuous in time, no patches.
         Same objective as Sigma, so Sigma vs Psi isolates the backbone.
  omega  Chiku-Omega, the chronicle. One token per second over a minute of EEG: the exact state statistic
         plus a learned innovation code. A transformer learns state dynamics by masked and future state
         prediction with a heteroscedastic Gaussian likelihood (a state "perplexity" in nats) and by JEPA on
         the learned codes.

All models return embeddings as a dict of blocks: 'global' [B, d], and where meaningful 'sites' [B, 19*d'].
The exact background statistic is added outside the network (chiku.embed).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics import CH19, Field, apply_operator, log_bandpower, position, real_sph, strict_field_masked, whiten, whiten_ar

SCALE = 20.0          # uV -> network units
SIZES = {             # width, depth (t1-t3: the sub-10^6 sizes of the scaling map)
    "t1": (32, 2), "t2": (48, 3), "t3": (64, 4), "xs": (96, 4), "s": (160, 6), "m": (256, 8), "l": (384, 10),
    "xl": (512, 12), "xxl": (768, 12), "x3": (1024, 16),
}


def soft(x, c=15.0):
    return c * torch.tanh(x / c)


def site_signature(L=5):
    return torch.tensor(real_sph(L, np.stack([position(c) for c in CH19])), dtype=torch.float32)   # [19, 35]


def sincos(n, d):
    pos = torch.arange(n).float()[:, None]
    i = torch.arange(d // 2).float()[None]
    ang = pos / (10000 ** (2 * i / d))
    return torch.cat([ang.sin(), ang.cos()], -1)


class MLP(nn.Module):
    def __init__(self, d, r=4):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, r * d), nn.Linear(r * d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.a, self.n2, self.m = nn.LayerNorm(d), Attn(d, h), nn.LayerNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.a(self.n1(x))
        return x + self.m(self.n2(x))


class CrissCross(nn.Module):
    """x [B, S, P, d]: attention along time within each site, then across sites within each time step."""

    def __init__(self, d, h):
        super().__init__()
        self.nt, self.at = nn.LayerNorm(d), Attn(d, h)
        self.ns, self.as_ = nn.LayerNorm(d), Attn(d, h)
        self.nm, self.m = nn.LayerNorm(d), MLP(d)

    def forward(self, x):
        B, S, P, D = x.shape
        y = x.reshape(B * S, P, D)
        y = y + self.at(self.nt(y))
        y = y.view(B, S, P, D).transpose(1, 2).reshape(B * P, S, D)
        y = y + self.as_(self.ns(y))
        y = y.view(B, P, S, D).transpose(1, 2)
        return y + self.m(self.nm(y))


# ------------------------------------------------------------------------------------------------
# shared front-end

class Front(nn.Module):
    """Raw [B, 19, T] (+ channel mask) -> network inputs: potential, Laplacian, innovation [B, 19, 3, T].
    whiten_mode='fft' preserves legacy Phase 1-3 behaviour; 'ar' uses short-support causal AR(10) whitening.
    When strict_mask=True and vis is provided, uses strict_field_masked + strict whiten_ar so perturbing
    any hidden sample causes 0.0 change on every visible potential, Laplacian, and residual sample."""

    def __init__(self, whiten_mode: str = "fft", strict_mask: bool = False):
        super().__init__()
        self.field = Field()
        self.whiten_mode = whiten_mode
        self.strict_mask = strict_mask

    @torch.no_grad()
    def forward(self, x, mask=None, op=None, vis=None):
        if self.strict_mask and vis is not None and op is None:
            f = strict_field_masked(x, mask, vis)
            w = whiten_ar(f["v"], vis=vis, strict=True) if self.whiten_mode == "ar" else whiten(f["v"] * vis.float())
            vis_f = vis.float()
            inp = torch.stack([soft(f["v"] / SCALE) * vis_f, soft(f["lap"] / SCALE) * vis_f, soft(w, 8.0) * vis_f], 2)
            return inp, f
        f = apply_operator(op, x) if op is not None else self.field(x, mask)
        w = whiten_ar(f["v"], vis=vis, strict=self.strict_mask) if self.whiten_mode == "ar" else whiten(f["v"])
        inp = torch.stack([soft(f["v"] / SCALE), soft(f["lap"] / SCALE), soft(w, 8.0)], 2)
        return inp, f


def innovation_energy(inp, patch):
    """Per (site, patch) mean squared whitened signal [B, 19, P]."""
    w = inp[:, :, 2]
    B, S, T = w.shape
    return (w[..., : (T // patch) * patch] ** 2).view(B, S, T // patch, patch).mean(-1)


def make_mask(energy, ratio=0.45, block=(4, 10), n_sites=(2, 4), salience=1.0, gen=None):
    """Token mask [B, S, P] (True = hidden): contiguous time blocks over all sites, placed preferentially
    where the innovation energy is high, plus a few whole sites."""
    B, S, P = energy.shape
    dev = energy.device
    m = torch.zeros(B, S, P, dtype=torch.bool, device=dev)
    w = energy.mean(1).clamp(min=1e-3) ** salience                          # [B, P]
    tm = torch.zeros(B, P, dtype=torch.bool, device=dev)
    for _ in range(6):                                                       # add blocks until ~ratio covered
        L = int(torch.randint(block[0], block[1] + 1, (1,), generator=gen))
        c = torch.multinomial(w, 1, generator=gen).squeeze(1)                # centre per sample
        s = (c - L // 2).clamp(0, P - L)
        idx = s[:, None] + torch.arange(L, device=dev)[None]
        need = (tm.float().mean(1) < ratio * 0.8)[:, None]                   # per sample, no host sync
        tm = tm | (torch.zeros_like(tm).scatter_(1, idx, True) & need)
    m |= tm[:, None, :]
    k = int(torch.randint(n_sites[0], n_sites[1] + 1, (1,), generator=gen))
    sites = torch.rand(B, S, device=dev, generator=gen).argsort(1)[:, :k]
    m.scatter_(1, sites[:, :, None].expand(B, k, P), True)
    return m


def ema_update(teacher, student, tau):
    with torch.no_grad():
        tp, sp = list(teacher.parameters()), [p.detach() for p in student.parameters()]
        torch._foreach_mul_(tp, tau)
        torch._foreach_add_(tp, sp, alpha=1 - tau)


def masked_mean(v, w):
    """Mean of v [..., D] over positions where w [...] is 1, without boolean indexing (no host sync)."""
    w = w.float()
    return (v.float().mean(-1) * w).sum() / w.sum().clamp(min=1)


def var_hinge(z):
    z = z.float().reshape(-1, z.shape[-1])
    return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()


def vicreg_reg(z):
    """Variance hinge plus off-diagonal covariance penalty on window-level embeddings [B, d] (VICReg), so
    windows cannot collapse onto one point while the latent loss looks small."""
    z = z.float()
    v = F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
    zc = z - z.mean(0)
    c = (zc.T @ zc) / max(1, z.shape[0] - 1)
    off = c - torch.diag(torch.diagonal(c))
    return v + (off ** 2).sum() / z.shape[1]


# ------------------------------------------------------------------------------------------------
# MAE baseline

class MAE(nn.Module):
    patch = 100

    def __init__(self, size="m", T=2000):
        super().__init__()
        d, L = SIZES[size]
        self.d, self.P = d, T // self.patch
        self.front = Front()
        self.embed = nn.Linear(self.patch, d)
        self.site = nn.Parameter(torch.randn(19, d) * 0.02)
        self.time = nn.Parameter(torch.randn(self.P, d) * 0.02)
        self.enc = nn.ModuleList([Block(d, max(2, d // 64)) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        dd = max(64, d // 2)
        self.dproj = nn.Linear(d, dd)
        self.mtok = nn.Parameter(torch.zeros(dd))
        self.dpos = nn.Parameter(torch.randn(19 * self.P, dd) * 0.02)
        self.dec = nn.ModuleList([Block(dd, max(2, dd // 64)) for _ in range(2)])
        self.head = nn.Linear(dd, self.patch)

    def tokens(self, inp):
        x = inp[:, :, 0]                                                       # potential only
        B, _, T = x.shape
        P = min(self.P, T // self.patch)
        t = x[..., : P * self.patch].reshape(B, 19, P, self.patch)
        return t, self.embed(t) + self.site[None, :, None] + self.time[None, None, :P]

    def pretrain_loss(self, x, mask, step_frac=0.0):
        inp, _ = self.front(x, mask)
        tgt, tok = self.tokens(inp)
        B, S, P, D = tok.shape
        tok = tok.reshape(B, S * P, D)
        n_keep = int(S * P * 0.5)
        perm = torch.rand(B, S * P, device=x.device).argsort(1)
        keep, hide = perm[:, :n_keep], perm[:, n_keep:]
        h = torch.gather(tok, 1, keep[..., None].expand(-1, -1, D))
        for b in self.enc:
            h = b(h)
        h = self.dproj(self.norm(h))
        full = self.mtok.to(h.dtype).expand(B, S * P, -1).clone()
        full.scatter_(1, keep[..., None].expand(-1, -1, h.shape[-1]), h)
        full = full + self.dpos[None]
        for b in self.dec:
            full = b(full)
        pred = self.head(full)
        tgt = tgt.reshape(B, S * P, -1)
        sel = lambda a: torch.gather(a, 1, hide[..., None].expand(-1, -1, a.shape[-1]))
        loss = F.mse_loss(sel(pred).float(), sel(tgt).float())
        return loss, {"rec": loss.detach()}

    @torch.no_grad()
    def embed_blocks(self, x, mask=None, op=None):
        inp, _ = self.front(x, mask, op)
        _, tok = self.tokens(inp)
        B, S, P, D = tok.shape
        h = tok.reshape(B, S * P, D)
        for b in self.enc:
            h = b(h)
        h = self.norm(h).view(B, S, P, D)
        return {"global": h.mean((1, 2)), "sites": h.mean(2).flatten(1)}


# ------------------------------------------------------------------------------------------------
# Chiku-Sigma and Chiku-Psi share the token grid (19 sites x 40 patches of 0.25 s) and the JEPA objective

class FieldTokens(nn.Module):
    patch = 50

    def __init__(self, d, P):
        super().__init__()
        self.embed = nn.Linear(3 * self.patch, d)
        self.register_buffer("sig", site_signature())
        self.site = nn.Linear(35, d)
        self.obs = nn.Linear(1, d)
        self.register_buffer("time", sincos(P, d))

    def pos(self, obs, P=None):
        P = self.time.shape[0] if P is None else P
        return self.site(self.sig)[None, :, None] + self.obs(obs[..., None])[:, :, None] + self.time[None, None, :P]

    def forward(self, inp, obs):
        B, S, C, T = inp.shape
        P = min(self.time.shape[0], T // self.patch)
        t = inp[..., : P * self.patch].reshape(B, S, C, P, self.patch).permute(0, 1, 3, 2, 4).reshape(B, S, P, -1)
        return self.embed(t) + self.pos(obs, P)


class SigmaEncoder(nn.Module):
    def __init__(self, d, L, T=2000):
        super().__init__()
        self.P = T // FieldTokens.patch
        self.tok = FieldTokens(d, self.P)
        self.blocks = nn.ModuleList([CrissCross(d, max(2, d // 64)) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.mtok = nn.Parameter(torch.zeros(d))

    def forward(self, inp, obs, hide=None):
        h = self.tok(inp, obs)
        if hide is not None:
            h = torch.where(hide[..., None], self.mtok.to(h.dtype) + self.tok.pos(obs).to(h.dtype), h)
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


class HopfSSM(nn.Module):
    """Bidirectional bank of damped oscillators per channel: kernel K(t) = Re sum_n c_n exp((-a_n + i w_n) t)."""

    def __init__(self, d, n=16, fs=20.0):
        super().__init__()
        f = torch.exp(torch.linspace(math.log(0.3), math.log(9.0), n))[None].repeat(d, 1)
        f = f * torch.exp(0.1 * torch.randn(d, n))
        tau = torch.exp(torch.empty(d, n).uniform_(math.log(0.05), math.log(2.0)))
        self.w = nn.Parameter(2 * math.pi * f / fs)                 # rad / sample
        self.log_a = nn.Parameter(torch.log(1.0 / (tau * fs)))       # 1 / samples
        self.c = nn.Parameter(torch.randn(2, d, n, 2) * (0.5 / math.sqrt(n)))
        self.D = nn.Parameter(torch.ones(d))

    def kernel(self, T):
        t = torch.arange(T, device=self.w.device, dtype=torch.float32)
        lam = torch.complex(-torch.exp(self.log_a.float()), self.w.float())     # [d, n]
        V = torch.exp(lam[..., None] * t)                                         # [d, n, T]
        c = torch.view_as_complex(self.c.float().contiguous())                    # [2, d, n]
        return torch.einsum("kdn,dnt->kdt", c, V).real                            # [2, d, T]

    def forward(self, u):                                            # u [B, d, T]
        T = u.shape[-1]
        K = self.kernel(T)
        n = 2 * T
        U = torch.fft.rfft(u.float(), n=n)
        yf = torch.fft.irfft(U * torch.fft.rfft(K[0], n=n), n=n)[..., :T]
        Ub = torch.fft.rfft(u.float().flip(-1), n=n)
        yb = torch.fft.irfft(Ub * torch.fft.rfft(K[1], n=n), n=n)[..., :T].flip(-1)
        return (yf + yb + self.D[:, None] * u.float()).to(u.dtype)


class PsiLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.ssm = nn.LayerNorm(d), HopfSSM(d, fs=20.0)
        self.glu = nn.Linear(d, 2 * d)
        self.ns, self.a = nn.LayerNorm(d), Attn(d, h)
        self.nm, self.m = nn.LayerNorm(d), MLP(d, 2)

    def forward(self, x):                                            # x [B, S, T, d]
        B, S, T, D = x.shape
        y = self.n1(x).reshape(B * S, T, D).transpose(1, 2)
        y = self.ssm(y).transpose(1, 2)
        y = F.glu(self.glu(F.gelu(y)), -1).view(B, S, T, D)
        x = x + y
        z = x.transpose(1, 2).reshape(B * T, S, D)
        z = z + self.a(self.ns(z))
        x = z.view(B, T, S, D).transpose(1, 2)
        return x + self.m(self.nm(x))


class PsiEncoder(nn.Module):
    stride = 10         # 200 Hz -> 20 Hz (the stem convolution is the filterbank for faster rhythms)
    pool = 5            # 20 Hz -> 4 Hz tokens (0.25 s)

    def __init__(self, d, L, T=2000):
        super().__init__()
        self.P = T // (self.stride * self.pool)
        self.stem = nn.Conv1d(3, d, 20, stride=self.stride, padding=5)
        self.register_buffer("sig", site_signature())
        self.site = nn.Linear(35, d)
        self.obs = nn.Linear(1, d)
        self.layers = nn.ModuleList([PsiLayer(d, max(2, d // 64)) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.mtok = nn.Parameter(torch.zeros(d))

    def forward(self, inp, obs, hide=None):
        B, S, C, T = inp.shape
        u = self.stem(inp.reshape(B * S, C, T)).transpose(1, 2)          # [B*S, T', d]
        Tp = self.P * self.pool
        u = u[:, :Tp].reshape(B, S, Tp, -1)
        u = u + self.site(self.sig)[None, :, None] + self.obs(obs[..., None])[:, :, None]
        if hide is not None:
            hm = hide.repeat_interleave(self.pool, dim=2)                 # [B, S, T']
            u = torch.where(hm[..., None], self.mtok.to(u.dtype).expand_as(u), u)
        for l in self.layers:
            u = l(u)
        u = self.norm(u)
        return u.view(B, S, self.P, self.pool, -1).mean(3)                # [B, S, P, d]


class JEPAField(nn.Module):
    """Chiku-Sigma (backbone='sigma') or Chiku-Psi (backbone='psi')."""

    def __init__(self, backbone="sigma", size="m", T=2000):
        super().__init__()
        d, L = SIZES[size]
        Enc = SigmaEncoder if backbone == "sigma" else PsiEncoder
        self.front = Front()
        self.student = Enc(d, L, T)
        self.teacher = Enc(d, L, T)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.pred = nn.ModuleList([CrissCross(d, max(2, d // 64)) for _ in range(2)])
        self.pnorm = nn.LayerNorm(d)
        self.to_lat = nn.Linear(d, d)
        self.to_white = nn.Linear(d, FieldTokens.patch)
        self.P = T // FieldTokens.patch

    def ema(self, tau):
        ema_update(self.teacher, self.student, tau)

    def pretrain_loss(self, x, mask, step_frac=0.0):
        inp, f = self.front(x, mask)
        hide = make_mask(innovation_energy(inp, FieldTokens.patch)[..., : self.P])
        with torch.no_grad():
            tgt = F.layer_norm(self.teacher(inp, f["obs"]).float(), (self.teacher.norm.normalized_shape[0],))
        ctx = self.student(inp, f["obs"], hide)
        h = ctx
        for b in self.pred:
            h = b(h)
        h = self.pnorm(h)
        l_lat = masked_mean(F.smooth_l1_loss(self.to_lat(h).float(), tgt, beta=1.0, reduction="none"), hide)
        B, S, C, T = inp.shape
        wt = inp[:, :, 2, : self.P * FieldTokens.patch].reshape(B, S, self.P, FieldTokens.patch)
        l_white = masked_mean((self.to_white(h).float() - wt.float()) ** 2, hide)
        l_var = vicreg_reg(ctx.mean((1, 2))) + var_hinge(ctx.mean(2))
        loss = l_lat + 0.5 * l_white + 1.0 * l_var
        return loss, {"lat": l_lat.detach(), "white": l_white.detach(), "var": l_var.detach()}

    @torch.no_grad()
    def embed_blocks(self, x, mask=None, op=None, which="teacher"):
        inp, f = self.front(x, mask, op)
        h = getattr(self, which)(inp, f["obs"])
        return {"global": h.mean((1, 2)), "sites": h.mean(2).flatten(1)}


# ------------------------------------------------------------------------------------------------
# Chiku-Omega: the chronicle

class LocalCode(nn.Module):
    """Learned innovation code of a 2-s segment of the whitened field at 19 sites."""

    def __init__(self, d):
        super().__init__()
        self.c1 = nn.Conv1d(19 * 2, d, 20, stride=10)
        self.c2 = nn.Conv1d(d, d, 5, stride=2)
        self.out = nn.Linear(2 * d, d)

    def forward(self, seg):                                          # [N, 38, 400]
        h = F.gelu(self.c2(F.gelu(self.c1(seg))))
        return self.out(torch.cat([h.mean(-1), h.amax(-1)], -1))


class OmegaEncoder(nn.Module):
    def __init__(self, d, L, n_state=342, max_tok=128):
        super().__init__()
        self.state_in = nn.Linear(n_state, d)
        self.code = LocalCode(d)
        self.register_buffer("time", sincos(max_tok, d))
        self.blocks = nn.ModuleList([Block(d, max(2, d // 64)) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.mtok = nn.Parameter(torch.zeros(d))

    def forward(self, state, segs, hide=None):
        B, N, _ = state.shape
        h = self.state_in(state) + self.code(segs.flatten(0, 1)).view(B, N, -1)
        if hide is not None:
            h = torch.where(hide[..., None], self.mtok.to(h.dtype).expand_as(h), h)
        h = h + self.time[None, :N]
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


class Omega(nn.Module):
    seg, hop = 400, 200

    def __init__(self, size="m"):
        super().__init__()
        d, L = SIZES[size]
        self.front = Front()
        self.student, self.teacher = OmegaEncoder(d, L), OmegaEncoder(d, L)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.mu, self.logv = nn.Linear(d, 342), nn.Linear(d, 342)
        self.to_lat = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.register_buffer("s_mean", torch.zeros(342))
        self.register_buffer("s_std", torch.ones(342))
        self.register_buffer("stats_set", torch.zeros(()))

    def ema(self, tau):
        ema_update(self.teacher, self.student, tau)

    @torch.no_grad()
    def init_stats(self, sampler, device, n: int = 1024, batch: int = 32):
        """Fit per-second state mean/std over many training spans instead of a single batch."""
        acc = []
        for _ in range(0, n, batch):
            x, m = sampler(batch)
            _, f = self.front(x.to(device), m.to(device))
            st = torch.cat([log_bandpower(f["v"], self.seg, self.hop, per_segment=True),
                            log_bandpower(f["lap"], self.seg, self.hop, per_segment=True)], 2).flatten(2)
            acc.append(st.cpu())
        st = torch.cat(acc, 0).double()
        self.s_mean.copy_(st.mean((0, 1)).float().to(self.s_mean.device))
        self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3).float().to(self.s_std.device))
        self.stats_set.fill_(1.0)
        self._ready = True

    @torch.no_grad()
    def inputs(self, x, mask, op=None):
        inp, f = self.front(x, mask, op)
        st = torch.cat([log_bandpower(f["v"], self.seg, self.hop, per_segment=True),
                        log_bandpower(f["lap"], self.seg, self.hop, per_segment=True)], 2).flatten(2)  # [B, N, 342]
        if not getattr(self, "_ready", False):
            if not bool(self.stats_set):
                self.s_mean.copy_(st.mean((0, 1)))
                self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3))
                self.stats_set.fill_(1.0)
            self._ready = True
        st = (st - self.s_mean) / self.s_std
        w = torch.stack([inp[:, :, 0], inp[:, :, 2]], 2).flatten(1, 2)                # [B, 38, T]
        segs = w.unfold(-1, self.seg, self.hop).permute(0, 2, 1, 3)                  # [B, N, 38, 400]
        return st, segs

    def pretrain_loss(self, x, mask, step_frac=0.0):
        st, segs = self.inputs(x, mask)
        B, N, _ = st.shape
        dev = x.device
        hide = torch.zeros(B, N, dtype=torch.bool, device=dev)
        fc = torch.rand(B, device=dev) < 0.3                                       # forecast rows
        k = torch.randint(5, 16, (B,), device=dev)
        ar = torch.arange(N, device=dev)[None]
        hide |= fc[:, None] & (ar >= N - k[:, None])
        for _ in range(4):                                                        # masked blocks elsewhere
            L = torch.randint(3, 11, (B,), device=dev)
            s = (torch.rand(B, device=dev) * (N - L)).long()
            hide |= (~fc[:, None]) & (ar >= s[:, None]) & (ar < (s + L)[:, None])
        with torch.no_grad():
            tgt = F.layer_norm(self.teacher(st, segs).float(), (self.teacher.norm.normalized_shape[0],))
        h = self.student(st, segs, hide)
        mu, lv = self.mu(h).float(), self.logv(h).float().clamp(-6, 4)
        nll = 0.5 * (lv + (st - mu) ** 2 * torch.exp(-lv) + math.log(2 * math.pi))
        l_state = masked_mean(nll, hide)
        l_lat = masked_mean(F.smooth_l1_loss(self.to_lat(h).float(), tgt, reduction="none"), hide)
        l_var = vicreg_reg(h.mean(1)) + var_hinge(h)
        loss = l_state + l_lat + 1.0 * l_var
        with torch.no_grad():
            l_fc = masked_mean(nll, hide & fc[:, None])
        return loss, {"state_nll": l_state.detach(), "forecast_nll": l_fc.detach(), "lat": l_lat.detach(),
                      "var": l_var.detach()}

    @torch.no_grad()
    def embed_blocks(self, x, mask=None, op=None, which="teacher"):
        st, segs = self.inputs(x, mask, op)
        h = getattr(self, which)(st, segs)
        return {"global": h.mean(1)}


# ------------------------------------------------------------------------------------------------
# Chiku: the composite. The chronicle (Omega) whose per-second innovation code comes from a field-token
# encoder (Sigma's tokenizer) that is told the segment's exact state and trained through the chronicle's
# state likelihood, plus a local masked-innovation term. Phase 1 showed that an innovation objective on its own
# teaches a network to discard state; here state reaches the embedding directly and the code only has to add
# what the state statistic lacks.

class FieldCode(nn.Module):
    """[M, 19, 3, 400] field segments (potential, Laplacian, whitened) + site observability [M, 19] + the segment's
    standardised state [M, 342] -> field tokens [M, 19, 8, dc]. FiLM from the state after every block, initialised
    to identity, so the code is conditioned on state rather than asked to rediscover it."""

    def __init__(self, dc, Lc, n_state=342):
        super().__init__()
        self.P = Omega.seg // FieldTokens.patch
        self.tok = FieldTokens(dc, self.P)
        self.blocks = nn.ModuleList([CrissCross(dc, max(2, dc // 64)) for _ in range(Lc)])
        self.film = nn.Linear(n_state, 2 * dc * Lc)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm = nn.LayerNorm(dc)
        self.mtok = nn.Parameter(torch.zeros(dc))
        self.Lc, self.dc = Lc, dc

    def forward(self, seg, obs, state, hide=None):
        h = self.tok(seg, obs)
        if hide is not None:
            h = torch.where(hide[..., None], self.mtok.to(h.dtype) + self.tok.pos(obs).to(h.dtype), h)
        g = self.film(state).view(-1, self.Lc, 2, self.dc)
        for i, b in enumerate(self.blocks):
            h = b(h)
            h = h * (1 + g[:, i, 0, None, None].to(h.dtype)) + g[:, i, 1, None, None].to(h.dtype)
        return self.norm(h)


class ChronicleEncoder(nn.Module):
    def __init__(self, d, L, dc, Lc, n_state=342, max_tok=128):
        super().__init__()
        self.state_in = nn.Linear(n_state, d)
        self.code = FieldCode(dc, Lc, n_state)
        self.code_out = nn.Linear(dc, d)
        self.register_buffer("time", sincos(max_tok, d))
        self.blocks = nn.ModuleList([Block(d, max(2, d // 64)) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.mtok = nn.Parameter(torch.zeros(d))

    def forward(self, state, segs, obs, hide=None, local_hide=None):
        """state [B, N, 342], segs [B, N, 19, 3, 400], obs [B, 19] -> chronicle [B, N, d], field tokens [B, N, 19, 8, dc]"""
        B, N, _ = state.shape
        ft = self.code(segs.flatten(0, 1), obs.repeat_interleave(N, 0), state.flatten(0, 1),
                       None if local_hide is None else local_hide.flatten(0, 1))
        h = self.state_in(state) + self.code_out(ft.mean((1, 2))).view(B, N, -1)
        if hide is not None:
            h = torch.where(hide[..., None], self.mtok.to(h.dtype).expand_as(h), h)
        h = h + self.time[None, :N]
        for b in self.blocks:
            h = b(h)
        return self.norm(h), ft.view(B, N, *ft.shape[1:])


class Chiku(Omega):
    def __init__(self, size="m", local_weight=0.5, local_ratio=0.3):
        nn.Module.__init__(self)
        d, L = SIZES[size]
        dc, Lc = max(64, d // 2), 2
        self.front = Front()
        self.student, self.teacher = ChronicleEncoder(d, L, dc, Lc), ChronicleEncoder(d, L, dc, Lc)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.mu, self.logv = nn.Linear(d, 342), nn.Linear(d, 342)
        self.to_lat = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.to_white = nn.Linear(dc, FieldTokens.patch)
        self.register_buffer("s_mean", torch.zeros(342))
        self.register_buffer("s_std", torch.ones(342))
        self.register_buffer("stats_set", torch.zeros(()))
        self.local_weight, self.local_ratio = local_weight, local_ratio

    @torch.no_grad()
    def init_stats(self, sampler, device, n: int = 1024, batch: int = 32):
        """Fit per-second state mean/std over many training spans instead of a single batch."""
        acc = []
        for _ in range(0, n, batch):
            x, m = sampler(batch)
            _, f = self.front(x.to(device), m.to(device))
            st = torch.cat([log_bandpower(f["v"], self.seg, self.hop, per_segment=True),
                            log_bandpower(f["lap"], self.seg, self.hop, per_segment=True)], 2).flatten(2)
            acc.append(st.cpu())
        st = torch.cat(acc, 0).double()
        self.s_mean.copy_(st.mean((0, 1)).float().to(self.s_mean.device))
        self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3).float().to(self.s_std.device))
        self.stats_set.fill_(1.0)
        self._ready = True

    @torch.no_grad()
    def inputs(self, x, mask, op=None):
        inp, f = self.front(x, mask, op)
        st = torch.cat([log_bandpower(f["v"], self.seg, self.hop, per_segment=True),
                        log_bandpower(f["lap"], self.seg, self.hop, per_segment=True)], 2).flatten(2)  # [B, N, 342]
        if not getattr(self, "_ready", False):
            if not bool(self.stats_set):
                self.s_mean.copy_(st.mean((0, 1)))
                self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3))
                self.stats_set.fill_(1.0)
            self._ready = True
        st = (st - self.s_mean) / self.s_std
        segs = inp.unfold(-1, self.seg, self.hop).permute(0, 3, 1, 2, 4)                # [B, N, 19, 3, 400]
        return st, segs, f["obs"]

    def pretrain_loss(self, x, mask, step_frac=0.0):
        st, segs, obs = self.inputs(x, mask)
        B, N, _ = st.shape
        dev = x.device
        hide = torch.zeros(B, N, dtype=torch.bool, device=dev)
        fc = torch.rand(B, device=dev) < 0.3
        k = torch.randint(5, 16, (B,), device=dev)
        ar = torch.arange(N, device=dev)[None]
        hide |= fc[:, None] & (ar >= N - k[:, None])
        for _ in range(4):
            L = torch.randint(3, 11, (B,), device=dev)
            s = (torch.rand(B, device=dev) * (N - L)).long()
            hide |= (~fc[:, None]) & (ar >= s[:, None]) & (ar < (s + L)[:, None])
        P = self.student.code.P
        loc = torch.rand(B, N, 19, P, device=dev) < self.local_ratio                # local field-token masks
        with torch.no_grad():
            th, _ = self.teacher(st, segs, obs)
            tgt = F.layer_norm(th.float(), (th.shape[-1],))
        h, ft = self.student(st, segs, obs, hide, loc)
        mu, lv = self.mu(h).float(), self.logv(h).float().clamp(-6, 4)
        nll = 0.5 * (lv + (st - mu) ** 2 * torch.exp(-lv) + math.log(2 * math.pi))
        l_state = masked_mean(nll, hide)
        l_lat = masked_mean(F.smooth_l1_loss(self.to_lat(h).float(), tgt, reduction="none"), hide)
        wt = segs[:, :, :, 2, : P * FieldTokens.patch].reshape(B, N, 19, P, FieldTokens.patch)
        l_white = masked_mean((self.to_white(ft).float() - wt.float()) ** 2, loc & ~hide[:, :, None, None])
        l_var = vicreg_reg(h.mean(1)) + var_hinge(h)
        loss = l_state + l_lat + self.local_weight * l_white + 1.0 * l_var
        with torch.no_grad():
            l_fc = masked_mean(nll, hide & fc[:, None])
        return loss, {"state_nll": l_state.detach(), "forecast_nll": l_fc.detach(), "lat": l_lat.detach(),
                      "white": l_white.detach(), "var": l_var.detach()}

    @torch.no_grad()
    def embed_blocks(self, x, mask=None, op=None, which="teacher"):
        st, segs, obs = self.inputs(x, mask, op)
        h, ft = getattr(self, which)(st, segs, obs)
        return {"global": h.mean(1), "sites": ft.mean((1, 3)).flatten(1)}


def build(arch, size="m", **kw):
    if arch == "mod":
        from .modular import Modular
        return Modular(size, **kw)
    if kw:
        raise ValueError(f"{arch} takes no model options: {kw}")
    if arch == "mae":
        return MAE(size)
    if arch in ("sigma", "psi"):
        return JEPAField(arch, size)
    if arch == "omega":
        return Omega(size)
    if arch == "chiku":
        return Chiku(size)
    raise ValueError(arch)


def n_params(model) -> int:
    skip = {"teacher"}
    return sum(p.numel() for n, p in model.named_parameters() if n.split(".")[0] not in skip)
