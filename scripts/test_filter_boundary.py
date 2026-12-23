"""Demonstrate why the mask guarantee starts after recording conditioning (Supplement S1)."""
from pathlib import Path
import sys
import json
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_job import load
from chiku.models import Front
from chiku.modular import Modular
from chiku.streaming import _condition_recording


def main():
    torch.set_num_threads(2)
    jobs, _ = load()
    args = jobs["v2_p1b_dual_nll_patch_s_w400k_r0"]
    kwargs = json.loads(args[args.index("--model_kw")+1])
    torch.manual_seed(0)
    x=np.random.default_rng(12).normal(0,20,(19,2000))
    def conditioned(a): return torch.tensor(_condition_recording(a,200.,50.))[None]
    a=conditioned(x)
    xx=x.copy()
    xx[0,999]+=500.
    before=conditioned(xx)
    after=a.clone()
    after[0,0,999]+=500.
    hide=torch.zeros((1,19,40),dtype=torch.bool)
    hide[:,:,12:20]=True
    hide[:,17:]=True
    vis=(~hide).repeat_interleave(50,dim=-1)
    ch=torch.ones(1,19,dtype=torch.bool)
    with torch.no_grad():
        front=Front(whiten_mode='ar',strict_mask=True).eval()
        mod=Modular(size='s',**kwargs).eval()
        def encode(inp):
            vv,_,wc=mod._prep(inp,ch,hide=hide)
            return mod.enc(vv,hide,wc)
        for k,alt in [('post conditioning',after),('pre conditioning',before)]:
            delta=(front(a,vis=vis)[0]-front(alt,vis=vis)[0]).abs()
            diffs = [float((alt-a).abs()[vis].max()),
                     float(delta[vis.unsqueeze(2).expand_as(delta)].max()),
                     float((encode(a)-encode(alt)).abs().max())]
            print(k, "max visible input, visible front, encoder", diffs)
            if alt is after:
                assert max(diffs) < 1e-6
            else:
                assert diffs[0] > 100 and min(diffs[1:]) > 0

if __name__ == "__main__":
    main()
