"""Chiku-M: one backbone class x one objective on a shared token grid, so that architecture, objective and target
can be changed one at a time at matched data and compute (the architecture and objective axes of the study).

Tokens: 19 sites x 40 patches of 0.25 s of a 10-s window. Each token sees the patch's potential, surface Laplacian
and whitened innovation from the physics front-end (nothing there is learned). Hidden tokens are replaced by a
learned mask token plus their position before the backbone (SimMIM style), identically for every backbone.

Backbones (tokens [B, S, P, d] -> same shape):
  tf     joint attention over all 760 tokens (the generic transformer class: LaBraM, EEGPT)
  cc     criss-cross: attention along time within a site, then across sites (CBraMod class)
  ssm    per-site bidirectional damped-oscillator state-space filter along time, then attention across sites
         (the S4 / Mamba class, with an oscillatory kernel)
  conv   per-site multi-scale depthwise temporal convolutions and learned site mixing (the CNN class)
  phys   cc conditioned (FiLM after every block) on the window's exact background statistic, so the learned part
         only has to model what the cross-spectrum leaves out (the factorised class). Pair it with the whitened
         target or JEPA: with a raw target the statistic would leak the hidden tokens' power, and the state
         objective would be trivial, so those pairings are refused.

Objectives:
  rec    regress a target for hidden tokens: raw potential, whitened innovation, surface Laplacian, or the
         patch's log-magnitude spectrum; weighting='surprise' weights each token by its innovation energy
  jepa   predict an EMA teacher's layer-normed embedding of hidden tokens, with a VICReg variance/covariance term
  state  heteroscedastic Gaussian NLL of the per-second background statistic (log band power of potential and
         Laplacian, 342 values) of fully hidden seconds
  mix    state + 0.5 rec + jepa
Masking: random (independent tokens), block (time blocks over all sites plus whole sites), salient (block,
placed preferentially where the innovation energy is high).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (SIZES, Block, CrissCross, Front, MLP, Attn, ema_update, innovation_energy, make_mask,
                     masked_mean, sincos, site_signature, var_hinge, vicreg_reg)
from .physics import log_bandpower

BACKBONES = ("tf", "cc", "ssm", "conv", "phys")
OBJECTIVES = ("rec", "rec_nll", "jepa", "state", "state_mse", "dual_nll", "dual_mse", "mix")
TARGETS = ("raw", "white", "lap", "spec")
MASKINGS = ("random", "block", "salient")
INPUT_MODES = ("physics", "raw")
WHITEN_MODES = ("ar", "fft")
SUP_SCOPES = ("default", "sec")


class TokenSSM(nn.Module):
    """Bidirectional bank of damped oscillators along token time (4 Hz): K(t) = Re sum_n c_n exp((-a_n + i w_n) t).
    Initial time constants 0.5-10 s and frequencies 0.02-1.5 Hz: slow state dynamics, since faster rhythms are
    inside each 0.25-s patch."""

    def __init__(self, d, n=8, fs=4.0):
        super().__init__()
        f = torch.exp(torch.linspace(math.log(0.02), math.log(1.5), n))[None].repeat(d, 1)
        f = f * torch.exp(0.1 * torch.randn(d, n))
        tau = torch.exp(torch.empty(d, n).uniform_(math.log(0.5), math.log(10.0)))
        self.w = nn.Parameter(2 * math.pi * f / fs)
        self.log_a = nn.Parameter(torch.log(1.0 / (tau * fs)))
        self.c = nn.Parameter(torch.randn(2, d, n, 2) * (0.5 / math.sqrt(n)))
        self.D = nn.Parameter(torch.ones(d))

    def forward(self, u):                                            # u [B, d, T]
        T = u.shape[-1]
        t = torch.arange(T, device=u.device, dtype=torch.float32)
        lam = torch.complex(-torch.exp(self.log_a.float()), self.w.float())
        K = torch.einsum("kdn,dnt->kdt", torch.view_as_complex(self.c.float().contiguous()),
                         torch.exp(lam[..., None] * t)).real
        n = 2 * T
        yf = torch.fft.irfft(torch.fft.rfft(u.float(), n=n) * torch.fft.rfft(K[0], n=n), n=n)[..., :T]
        yb = torch.fft.irfft(torch.fft.rfft(u.float().flip(-1), n=n) * torch.fft.rfft(K[1], n=n), n=n)[..., :T].flip(-1)
        return (yf + yb + self.D[:, None] * u.float()).to(u.dtype)


class SSMLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.ssm, self.glu = nn.LayerNorm(d), TokenSSM(d), nn.Linear(d, 2 * d)
        self.ns, self.a = nn.LayerNorm(d), Attn(d, h)
        self.nm, self.m = nn.LayerNorm(d), MLP(d)

    def forward(self, x):                                            # [B, S, P, d]
        B, S, P, D = x.shape
        y = self.ssm(self.n1(x).reshape(B * S, P, D).transpose(1, 2)).transpose(1, 2)
        x = x + F.glu(self.glu(F.gelu(y)), -1).view(B, S, P, D)
        z = x.transpose(1, 2).reshape(B * P, S, D)
        z = z + self.a(self.ns(z))
        x = z.view(B, P, S, D).transpose(1, 2)
        return x + self.m(self.nm(x))


class ConvLayer(nn.Module):
    def __init__(self, d, ks=(3, 7, 15), S=19):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.dw = nn.ModuleList([nn.Conv1d(d, d, k, padding=k // 2, groups=d) for k in ks])
        self.mix = nn.Parameter(torch.eye(S))
        self.n2, self.m = nn.LayerNorm(d), MLP(d)

    def forward(self, x):                                            # [B, S, P, d]
        B, S, P, D = x.shape
        y = self.n1(x).reshape(B * S, P, D).transpose(1, 2)
        y = sum(c(y) for c in self.dw).transpose(1, 2).reshape(B, S, P, D)
        x = x + torch.einsum("ts,bspd->btpd", self.mix.to(y.dtype), y)
        return x + self.m(self.n2(x))


class Encoder(nn.Module):
    patch = 50

    def __init__(self, d, L, kind, P, n_cond=342, in_ch=3):
        super().__init__()
        self.kind, self.P, self.in_ch = kind, P, in_ch
        self.embed = nn.Linear(in_ch * self.patch, d)
        self.register_buffer("sig", site_signature())
        self.site = nn.Linear(35, d)
        self.register_buffer("time", sincos(P, d))
        self.mtok = nn.Parameter(torch.zeros(d))
        h = max(2, d // 64)
        if kind == "tf":
            self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        elif kind in ("cc", "phys"):
            self.blocks = nn.ModuleList([CrissCross(d, h) for _ in range(L)])
        elif kind == "ssm":
            self.blocks = nn.ModuleList([SSMLayer(d, h) for _ in range(L)])
        elif kind == "conv":
            self.blocks = nn.ModuleList([ConvLayer(d) for _ in range(L)])
        else:
            raise ValueError(kind)
        if kind == "phys":
            self.film = nn.Linear(n_cond, 2 * d * L)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.norm = nn.LayerNorm(d)

    def pos(self, P: int | None = None):
        P = self.P if P is None else P
        return self.site(self.sig)[None, :, None] + self.time[None, None, :P]       # [1, S, P, d]

    def forward(self, inp, hide=None, cond=None, layers=False):
        B, S, _, T = inp.shape
        P = min(self.P, T // self.patch)
        x_in = inp[:, :, : self.in_ch, : P * self.patch]
        t = x_in.reshape(B, S, self.in_ch, P, self.patch).permute(0, 1, 3, 2, 4).reshape(B, S, P, -1)
        pos = self.pos(P)
        h = self.embed(t) + pos
        if hide is not None:
            h = torch.where(hide[..., None], (self.mtok + pos).to(h.dtype), h)
        g = self.film(cond).view(B, len(self.blocks), 2, -1) if self.kind == "phys" else None
        out = []
        for i, b in enumerate(self.blocks):
            if self.kind == "tf":
                h = b(h.reshape(B, S * P, -1)).view(B, S, P, -1)
            else:
                h = b(h)
            if g is not None:
                h = h * (1 + g[:, i, 0, None, None].to(h.dtype)) + g[:, i, 1, None, None].to(h.dtype)
            if layers:
                out.append(h)
        h = self.norm(h)
        return (h, out) if layers else h


class ContextPredictor(nn.Module):
    """Lightweight contextual JEPA predictor (1 attention block + linear head), avoiding pointwise-MLP collapse."""

    def __init__(self, d, h, kind):
        super().__init__()
        self.is_tf = kind == "tf"
        self.block = Block(d, h) if self.is_tf else CrissCross(d, h)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, S, P, D = x.shape
        y = self.block(x.reshape(B, S * P, D)).view(B, S, P, D) if self.is_tf else self.block(x)
        return self.proj(self.norm(y))


class Modular(nn.Module):
    patch = 50

    def __init__(self, size="m", backbone="tf", objective="rec", target="white", masking="block",
                 weighting="none", ratio=0.5, T=2000, input_mode="physics", whiten_mode="ar",
                 strict_mask: bool = False, sup_scope: str = "default", w_raw: float = 0.5,
                 w_vis: float = 0.0, crop: bool = False, fixed_var: bool = False):
        super().__init__()
        assert backbone in BACKBONES and objective in OBJECTIVES and target in TARGETS and masking in MASKINGS
        assert input_mode in INPUT_MODES and whiten_mode in WHITEN_MODES and sup_scope in SUP_SCOPES
        if backbone == "phys" and (objective in ("state", "state_mse", "dual_nll", "dual_mse", "mix") or (objective in ("rec", "rec_nll") and target != "white")):
            raise ValueError("phys is given the background statistic: pair it with rec(white) or jepa")
        if backbone == "phys" and input_mode == "raw":
            raise ValueError("phys requires input_mode='physics'")
        if objective in ("state", "state_mse", "dual_nll", "dual_mse", "mix") and masking == "random":
            raise ValueError("the state objective needs whole hidden seconds: use block or salient masking")
        d, L = SIZES[size]
        self.d, self.P = d, T // self.patch
        self.cfg = dict(backbone=backbone, objective=objective, target=target, masking=masking,
                        weighting=weighting, ratio=ratio, input_mode=input_mode, whiten_mode=whiten_mode,
                        strict_mask=strict_mask, sup_scope=sup_scope, w_raw=w_raw,
                        w_vis=w_vis, crop=crop, fixed_var=fixed_var)
        self.front = Front(whiten_mode=whiten_mode, strict_mask=strict_mask)
        in_ch = 1 if input_mode == "raw" else 3
        self.enc = Encoder(d, L, backbone, self.P, in_ch=in_ch)
        self.teacher = None
        h = max(2, d // 64)
        if w_vis > 0:                      # a visible token must also encode its own signal
            self.head_vis = nn.Linear(d, 3 * self.patch)
        if objective in ("jepa", "mix"):
            self.teacher = Encoder(d, L, backbone, self.P, in_ch=in_ch)
            self.teacher.load_state_dict(self.enc.state_dict())
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            self.pred = ContextPredictor(d, h, backbone)
        if objective in ("rec", "dual_mse", "mix"):
            self.head = nn.Linear(d, 12 if target == "spec" else self.patch)
        if objective in ("rec_nll", "dual_nll"):
            out_dim = 12 if target == "spec" else self.patch
            self.head = nn.Linear(d, out_dim)
            self.head_logv = nn.Linear(d, out_dim)
        if objective == "state_mse":
            self.mu = nn.Linear(d, 342)
        if objective in ("state", "dual_nll", "dual_mse", "mix"):
            self.mu, self.logv = nn.Linear(d, 342), nn.Linear(d, 342)
        self.register_buffer("s_mean", torch.zeros(342))
        self.register_buffer("s_std", torch.ones(342))
        self.register_buffer("w_mean", torch.zeros(342))
        self.register_buffer("w_std", torch.ones(342))
        self.register_buffer("stats_set", torch.zeros(()))

    # ---- inputs
    @torch.no_grad()
    def _stats(self, f, seg=200):
        return torch.cat([log_bandpower(f["v"], seg, 200, per_segment=True),
                          log_bandpower(f["lap"], seg, 200, per_segment=True)], 2).flatten(2)

    @torch.no_grad()
    def init_stats(self, sampler, device, n: int = 2048, batch: int = 128):
        """Fit normalisation statistics over many training windows before training starts."""
        need_state = self.cfg["objective"] in ("state", "state_mse", "dual_nll", "dual_mse", "mix")
        need_cond = self.cfg["backbone"] == "phys"
        if not (need_state or need_cond):
            return
        acc = []
        for _ in range(0, n, batch):
            x, m = sampler(batch)
            _, f = self.front(x.to(device), m.to(device))
            acc.append(self._stats(f, 200).cpu())
        st = torch.cat(acc, 0).double()                                            # [N, 10, 342]
        if need_state:
            self.s_mean.copy_(st.mean((0, 1)).float().to(self.s_mean.device))
            self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3).float().to(self.s_std.device))
        if need_cond:
            wc = st.mean(1)
            self.w_mean.copy_(wc.mean(0).float().to(self.w_mean.device))
            self.w_std.copy_(wc.std(0).clamp(min=1e-3).float().to(self.w_std.device))
        self.stats_set.fill_(1.0)
        self._ready = True

    @torch.no_grad()
    def _prep(self, x, mask, op=None, hide=None):
        vis = None
        if hide is not None and (self.cfg["whiten_mode"] == "ar" or self.cfg.get("strict_mask", False)):
            # [B, S, P] -> [B, S, T] boolean visible mask so AR whitening / strict Field never read hidden samples
            vis = (~hide).repeat_interleave(self.patch, dim=-1)
            if vis.shape[-1] < x.shape[-1]:
                vis = F.pad(vis, (0, x.shape[-1] - vis.shape[-1]), value=True)
        inp, f = self.front(x, mask, op, vis=vis)
        need_state = self.cfg["objective"] in ("state", "state_mse", "dual_nll", "dual_mse", "mix")
        need_cond = self.cfg["backbone"] == "phys"
        # In strict_mask mode, targets are computed separately on the unmasked path (hide=None)
        compute_st = (need_state and not (self.cfg.get("strict_mask", False) and hide is not None)) or need_cond
        st_raw = self._stats(f, 200) if compute_st else None                       # [B, 10, 342] per second
        if need_cond:
            if hide is not None:
                # Compute window background conditioning ONLY from unmasked tokens (prevents target leakage)
                B, S, P = hide.shape
                n = st_raw.shape[1]
                vis_sec = (~hide[:, :, : n * 4].reshape(B, S, n, 4)).float().mean((1, 3))  # [B, n] visible fraction
                wsum = vis_sec.sum(1, keepdim=True).clamp(min=1e-4)
                wc = (st_raw * vis_sec[..., None]).sum(1) / wsum
            else:
                wc = st_raw.mean(1)
        else:
            wc = None
        st = st_raw if need_state else None
        if (need_state or need_cond) and not getattr(self, "_ready", False) and not bool(self.stats_set):
            if st is not None:
                self.s_mean.copy_(st.mean((0, 1)))
                self.s_std.copy_(st.std((0, 1)).clamp(min=1e-3))
            if wc is not None:
                self.w_mean.copy_(wc.mean(0))
                self.w_std.copy_(wc.std(0).clamp(min=1e-3))
            self.stats_set.fill_(1.0)
        self._ready = True
        st = None if st is None else (st - self.s_mean) / self.s_std
        wc = None if wc is None else (wc - self.w_mean) / self.w_std
        return inp, st, wc

    def _mask(self, energy):
        c = self.cfg
        if c["masking"] == "random":
            return torch.rand(energy.shape, device=energy.device) < c["ratio"]
        P = energy.shape[-1]               # short windows need shorter blocks; 40 patches give the standard (4, 10)
        return make_mask(energy, ratio=0.45, block=(4, max(4, min(10, P // 2))),
                         salience=1.0 if c["masking"] == "salient" else 0.0)

    def _target(self, inp):
        c = self.cfg
        B, S, C, T = inp.shape
        k = {"raw": 0, "lap": 1, "white": 2, "spec": 0}[c["target"]]
        t = inp[:, :, k, : self.P * self.patch].reshape(B, S, self.P, self.patch)
        if c["target"] == "spec":
            t = torch.log(torch.fft.rfft(t.float(), dim=-1).abs()[..., :12] + 1e-3)    # 0-44 Hz in 4-Hz bins
        return t

    # ---- training
    def ema(self, tau):
        if self.teacher is not None:
            ema_update(self.teacher, self.enc, tau)

    def pretrain_loss(self, x, mask, step_frac=0.0):
        if not self.cfg["crop"] or not self.training:           # validation always uses full windows
            return self._pretrain_loss(x, mask, step_frac)
        full = self.P
        self.P = int((8, 16, 24, full)[int(torch.randint(4, (1,)))])      # 2, 4, 6 or 10 s, one length per batch
        try:
            return self._pretrain_loss(x[..., : self.P * self.patch], mask, step_frac)
        finally:
            self.P = full

    def _pretrain_loss(self, x, mask, step_frac=0.0):
        c = self.cfg
        strict = bool(c.get("strict_mask", False))
        need_energy = (c["masking"] == "salient") or (c["weighting"] == "surprise")
        need_teacher = c["objective"] in ("jepa", "mix")
        if need_energy or need_teacher or strict:
            # Separate uncorrupted target path (vis=None): ground-truth waveform/bandpower targets
            inp0, st0, wc0 = self._prep(x, mask)
            energy = innovation_energy(inp0, self.patch)[..., : self.P] if need_energy else torch.ones(
                (x.shape[0], 19, self.P), device=x.device, dtype=torch.float32)
        else:
            inp0, st0, wc0 = None, None, None
            energy = torch.ones((x.shape[0], 19, self.P), device=x.device, dtype=torch.float32)
        hide = self._mask(energy)
        if strict or inp0 is None or c["whiten_mode"] == "ar" or c["backbone"] == "phys":
            inp_vis, st_vis, wc = self._prep(x, mask, hide=hide)
        else:
            inp_vis, st_vis, wc = inp0, st0, wc0
        # Targets always read from the clean unmasked path in strict mode
        inp_tgt = inp0 if strict else inp_vis
        st = st0 if strict else st_vis
        h = self.enc(inp_vis, hide, wc)
        loss, logs = 0.0, {}
        # Optional fully-hidden-second mask [B, S, P] so waveform objectives can match state's exact support
        if c.get("sup_scope", "default") == "sec":
            B_h, S_h, P_h = hide.shape
            n_sec = P_h // 4
            sec_h = hide[:, :, : n_sec * 4].reshape(B_h, S_h, n_sec, 4).all(3).all(1)  # [B, n_sec]
            sup_mask = sec_h[:, None, :].repeat_interleave(4, dim=-1).expand(B_h, S_h, n_sec * 4)
            if P_h > n_sec * 4:
                sup_mask = F.pad(sup_mask, (0, P_h - n_sec * 4), value=False)
        else:
            sup_mask = hide
        if c["objective"] in ("rec", "dual_mse", "mix"):
            err = ((self.head(h).float() - self._target(inp_tgt).float()) ** 2).mean(-1)
            if c["weighting"] == "surprise":
                w = (energy / energy.mean((1, 2), keepdim=True).clamp(min=1e-6)).clamp(max=10.0) * sup_mask
                l_rec = (err * w).sum() / w.sum().clamp(min=1e-6)
            else:
                l_rec = masked_mean(err[..., None], sup_mask)
            w_r = float(c.get("w_raw", 0.5)) if c["objective"] == "dual_mse" else (0.5 if c["objective"] == "mix" else 1.0)
            loss = loss + w_r * l_rec
            logs["rec"] = l_rec.detach()
        if c["objective"] in ("rec_nll", "dual_nll"):
            mu = self.head(h).float()
            lv = self.head_logv(h).float().clamp(-6, 4) * (0 if c["fixed_var"] else 1)
            tgt_w = self._target(inp_tgt).float()
            nll = 0.5 * (lv + (tgt_w - mu) ** 2 * torch.exp(-lv) + math.log(2 * math.pi))
            l_rec = masked_mean(nll, sup_mask)
            w_r = float(c.get("w_raw", 0.5)) if c["objective"] == "dual_nll" else 1.0
            loss = loss + w_r * l_rec
            logs["rec_nll"] = l_rec.detach()
        if c["objective"] in ("jepa", "mix"):
            with torch.no_grad():
                th = self.teacher(inp0, None, wc0)
                tgt = F.layer_norm(th.float(), (th.shape[-1],))
            l_lat = masked_mean(F.smooth_l1_loss(self.pred(h).float(), tgt, reduction="none"), hide)
            tok_sub = h[:, ::2, ::4].reshape(-1, h.shape[-1])
            win_dir = F.normalize(h.mean((1, 2)).float(), dim=-1) * math.sqrt(h.shape[-1])
            l_var = vicreg_reg(tok_sub) + 0.25 * var_hinge(win_dir)
            loss = loss + l_lat + l_var
            logs.update(lat=l_lat.detach(), var=l_var.detach())
        if c["objective"] in ("state", "state_mse", "dual_nll", "dual_mse", "mix"):
            B, S, P, D = h.shape
            n = st.shape[1]
            hs = h[:, :, : n * 4].reshape(B, S, n, 4, D).mean((1, 3))
            sec = hide[:, :, : n * 4].reshape(B, S, n, 4).all(3).all(1)                # [B, n] fully hidden
            if c["objective"] == "state_mse":
                mu = self.mu(hs).float()
                l_state = masked_mean((st - mu) ** 2, sec)
                logs.update(state_mse=l_state.detach(), hidden_seconds=sec.float().sum(1).mean().detach())
            else:
                mu, lv = self.mu(hs).float(), self.logv(hs).float().clamp(-6, 4) * (0 if c["fixed_var"] else 1)
                nll = 0.5 * (lv + (st - mu) ** 2 * torch.exp(-lv) + math.log(2 * math.pi))
                l_state = masked_mean(nll, sec)
                logs.update(state_nll=l_state.detach(), hidden_seconds=sec.float().sum(1).mean().detach())
            loss = loss + l_state
        if c["w_vis"] > 0:
            Bv, Sv, Cv, _ = inp_tgt.shape
            tv = inp_tgt[..., : self.P * self.patch].reshape(Bv, Sv, Cv, self.P, self.patch).permute(0, 1, 3, 2, 4).flatten(3)
            l_vis = masked_mean((self.head_vis(h).float() - tv.float()) ** 2, ~hide)
            loss = loss + c["w_vis"] * l_vis
            logs["vis"] = l_vis.detach()
        return loss, logs

    # ---- token export (for S4 distillation) and embedding
    @torch.no_grad()
    def embed_tokens(self, x, mask=None, op=None):
        inp, _, wc = self._prep(x, mask, op)
        net = self.teacher if self.teacher is not None else self.enc
        return net(inp, None, wc)

    @torch.no_grad()
    def embed_blocks(self, x, mask=None, op=None, layers=False):
        inp, _, wc = self._prep(x, mask, op)
        net = self.teacher if self.teacher is not None else self.enc
        if layers:
            h, hs = net(inp, None, wc, layers=True)
        else:
            h, hs = net(inp, None, wc), None
        g_mean = h.mean((1, 2))
        g_max = h.amax((1, 2))
        s_mean = h.mean(2)
        s_max = h.amax(2)
        out = {
            "global": g_mean,
            "global_max": g_max,
            "peak": torch.cat([g_mean, g_max], -1),
            "sites": s_mean.flatten(1),
            "sites_max": s_max.flatten(1),
            "sites_peak": torch.cat([s_mean, s_max], -1).flatten(1),
        }
        if layers and hs is not None:
            out["layers"] = [v.mean((1, 2)) for v in hs]
            for i, v in enumerate(hs):
                out[f"layer{i}"] = v.mean((1, 2))
        return out
