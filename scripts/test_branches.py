"""Checks of the three-branch encoder on synthetic signals. Runs on a CPU in seconds."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chiku.branches import ThreeBranch, whitener

for car in (False, True):
    torch.manual_seed(0)
    net = ThreeBranch(d=96, h=4, trunk=2, fine=True, enll=True, car=car)
    mask = torch.ones(4, 19, dtype=torch.bool)
    mask[0, 3] = False
    x = torch.randn(4, 19, 19) @ (torch.randn(4, 19, 2000) * 5) * mask[..., None]
    W, a = whitener(x @ x.mT / 2000, mask, car)
    hide = torch.rand(4, 19, 40) < 0.4
    changed = torch.where(hide.repeat_interleave(50, -1), torch.randn_like(x) * 500, x)
    with torch.no_grad():
        before, after = net.encode(x, W, a, mask, hide), net.encode(changed, W, a, mask, hide)
        leak = max((before[k] - after[k]).abs().max().item() for k in before)
        absent = x.clone()
        absent[0, 3] = 999
        missing = (net.encode(absent, W, a, mask)["E"] - net.encode(x, W, a, mask)["E"]).abs().max().item()
        for samples in (200, 300, 800):
            assert net.encode(x[..., :samples], W, a, mask)["L"].shape == (4, 19, samples // 50, 96)
        shift = (net.encode((x + 37) * mask[..., None], W, a, mask)["E"] - net.encode(x, W, a, mask)["E"]).abs().max().item()
    loss, parts = net.loss(x, W, a, mask)
    loss.backward()
    unused = [n for n, p in net.named_parameters() if p.grad is None]
    assert leak == 0 and missing < 1e-4 and not unused and torch.isfinite(loss)
    assert not car or shift < 1e-2, "An average reference should remove a voltage shared by all sites"
    print(f"average reference {car}: leak from hidden samples {leak}, effect of an absent channel {missing:.1e}, loss {loss.item():.3f}")
