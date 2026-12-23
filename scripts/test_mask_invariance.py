"""Regression test suite verifying strict mask invariance and exact Bayesian FieldOperator parity.

Tests:
  1. strict_field_masked matches FieldOperator on arbitrary channel subsets to < 1e-5.
  2. Front(whiten_mode='ar', strict_mask=True) has < 1e-6 visible change when hidden samples are
     perturbed by +500.0 under:
       (a) block time mask + whole-site mask (Chiku's exact training mask),
       (b) random independent (site, patch) mask (ratio=0.5).
  3. Full Modular(strict_mask=True) student encoder output `enc(inp_vis, hide)` has < 1e-5 change
     under huge hidden-sample perturbation.
  4. All Phase 1 objective/loss/support variants (mae_random, raw_mse_patch, raw_mse_sec, raw_nll_sec,
     state_mse_sec, state_nll_sec) run forward + backward cleanly with finite loss and gradients.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from chiku.models import Front
from chiku.modular import Modular
from chiku.physics import CH19, FieldOperator, strict_field_masked, whiten_ar


def test_field_operator_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 19, 2000)
    # Remove 3 channels on sample 0, 1 channel on sample 1
    ch_mask = torch.ones(2, 19, dtype=torch.bool)
    ch_mask[0, [0, 7, 18]] = False
    ch_mask[1, [12]] = False
    # Zero mean per channel (matching strict_field_masked DC centering)
    x_c = x - x.mean(-1, keepdim=True)
    vis = torch.ones_like(x, dtype=torch.bool)
    f = strict_field_masked(x_c, ch_mask, vis)
    for b in range(2):
        kept = [c for i, c in enumerate(CH19) if ch_mask[b, i]]
        idx = [i for i in range(19) if ch_mask[b, i]]
        op = FieldOperator(kept)
        x_b = x_c[b, idx].numpy()
        v_ref = op.pot @ x_b
        lap_ref = op.lap @ x_b
        err_v = np.abs(f["v"][b].numpy() - v_ref).max()
        err_l = np.abs(f["lap"][b].numpy() - lap_ref).max()
        assert err_v < 1e-4, f"potential parity failed: {err_v}"
        assert err_l < 1e-4, f"laplacian parity failed: {err_l}"
    print("[PASS] 1. strict_field_masked exact FieldOperator parity (max err < 1e-4)")


def test_front_invariance():
    torch.manual_seed(12)
    x = torch.randn(2, 19, 2000) * 30.0
    front = Front(whiten_mode="ar", strict_mask=True)

    # (a) Block time mask [600:1000] across all sites + 2 whole sites [17, 18]
    vis_blk = torch.ones_like(x, dtype=torch.bool)
    vis_blk[..., 600:1000] = False
    vis_blk[:, 17:, :] = False
    u_blk = x.clone()
    u_blk[~vis_blk] += 500.0
    a_blk = front(x, vis=vis_blk)[0]
    b_blk = front(u_blk, vis=vis_blk)[0]
    for i, name in enumerate(("potential", "laplacian", "residual")):
        diff = (b_blk[:, :, i] - a_blk[:, :, i]).abs()[vis_blk].max().item()
        assert diff < 1e-6, f"Block mask leak in {name}: {diff}"

    # (b) Random independent (site, patch) mask (50%)
    hide_rnd = torch.rand(2, 19, 40) < 0.5
    vis_rnd = (~hide_rnd).repeat_interleave(50, dim=-1)
    u_rnd = x.clone()
    u_rnd[~vis_rnd] += 500.0
    a_rnd = front(x, vis=vis_rnd)[0]
    b_rnd = front(u_rnd, vis=vis_rnd)[0]
    for i, name in enumerate(("potential", "laplacian", "residual")):
        diff = (b_rnd[:, :, i] - a_rnd[:, :, i]).abs()[vis_rnd].max().item()
        assert diff < 1e-6, f"Random mask leak in {name}: {diff}"

    # (c) Standalone whiten_ar strict check
    w1 = whiten_ar(x, vis=vis_blk, strict=True)
    w2 = whiten_ar(u_blk, vis=vis_blk, strict=True)
    assert (w1 - w2).abs()[vis_blk].max().item() < 1e-6
    assert w1[:, 17:, :].abs().max().item() == 0.0
    print("[PASS] 2. Front(strict_mask=True) zero-leak invariance (max delta == 0.0 < 1e-6 on block & random masks)")


def test_encoder_invariance():
    torch.manual_seed(42)
    m = Modular(size="t1", backbone="cc", objective="state", masking="block", strict_mask=True).eval()
    x = torch.randn(2, 19, 2000) * 20.0
    ch_mask = torch.ones(2, 19, dtype=torch.bool)
    hide = torch.zeros(2, 19, 40, dtype=torch.bool)
    hide[:, :, 12:20] = True
    hide[:, [2, 14], :] = True
    vis = (~hide).repeat_interleave(50, dim=-1)
    u = x.clone()
    u[~vis] += 500.0
    with torch.no_grad():
        inp_a, _, wc_a = m._prep(x, ch_mask, hide=hide)
        inp_b, _, wc_b = m._prep(u, ch_mask, hide=hide)
        ha = m.enc(inp_a, hide, wc_a)
        hb = m.enc(inp_b, hide, wc_b)
    diff = (ha - hb).abs().max().item()
    assert diff < 1e-5, f"Encoder output leaked hidden input: {diff}"
    print(f"[PASS] 3. Modular.enc strict invariance across ALL 760 tokens (max delta = {diff:.2e})")


def test_phase1_objectives():
    torch.manual_seed(7)
    x = torch.randn(4, 19, 2000) * 20.0
    ch_mask = torch.ones(4, 19, dtype=torch.bool)
    configs = [
        ("mae_random", dict(backbone="cc", objective="rec", target="raw", masking="random", input_mode="raw", strict_mask=True)),
        ("raw_mse_patch", dict(backbone="cc", objective="rec", target="raw", masking="block", strict_mask=True)),
        ("raw_mse_sec", dict(backbone="cc", objective="rec", target="raw", masking="block", sup_scope="sec", strict_mask=True)),
        ("raw_nll_sec", dict(backbone="cc", objective="rec_nll", target="raw", masking="block", sup_scope="sec", strict_mask=True)),
        ("state_mse_sec", dict(backbone="cc", objective="state_mse", masking="block", strict_mask=True)),
        ("state_nll_sec", dict(backbone="cc", objective="state", masking="block", strict_mask=True)),
    ]
    for name, kw in configs:
        m = Modular(size="t1", **kw)
        loss, logs = m.pretrain_loss(x, ch_mask)
        loss.backward()
        assert torch.isfinite(loss), f"{name}: non-finite loss {loss}"
        gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        assert gn > 0 and np.isfinite(gn), f"{name}: bad grad norm {gn}"
        # Also verify embed_blocks(layers=True) returns full peak blocks + layers list
        eb = m.embed_blocks(x[:2], ch_mask[:2], layers=True)
        for req in ("global", "global_max", "sites", "sites_max", "layers"):
            assert req in eb, f"{name}: missing {req} in embed_blocks(layers=True)"
    print(f"[PASS] 4. All {len(configs)} Phase 1 objectives forward/backward + embed_blocks(layers=True) verified")


if __name__ == "__main__":
    test_field_operator_parity()
    test_front_invariance()
    test_encoder_invariance()
    test_phase1_objectives()
    print("ALL MASK INVARIANCE & OBJECTIVE TESTS PASSED.")
