"""Synthetic forward pass. Optional local checkpoint, no recordings or network needed."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from chiku.models import build
from chiku.embed import compose
from chiku.physics import Background

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path)
    ck=ap.parse_args().checkpoint
    torch.manual_seed(7)
    torch.set_num_threads(2)
    if ck:
        data=torch.load(ck,weights_only=True,map_location="cpu")
        model=build(data["arch"],data["size"],**data["kw"])
        model.load_state_dict(data["state"],strict=True)
    else:
        model=build("mod","t1",backbone="cc",objective="dual_nll",target="raw",masking="block",strict_mask=True)
    model.eval()
    t=torch.arange(2000)/200.
    x=12*torch.sin(2*torch.pi*10*t+torch.linspace(0,1,19)[:,None])+torch.randn(2,19,2000)
    with torch.no_grad():
        blocks=model.embed_blocks(x)
        if ck:
            blocks.update(Background()(x))
            features=compose(blocks,data["stats"])
        else:
            features=blocks
        for key,v in features.items():
            if not torch.isfinite(v).all() or v.shape[0]!=len(x): raise RuntimeError(key)
            print(key,tuple(v.shape))
    if not ck:
        loss,_=model.pretrain_loss(x,None)
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None for p in model.enc.parameters())
        print("Synthetic dual loss and backward pass succeeded")
if __name__=="__main__":
    main()
