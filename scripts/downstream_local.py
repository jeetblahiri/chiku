"""Load the LEMON EO/EC bank used by run_phase_a."""
import os
import numpy as np

SCRATCH = os.environ.get("CHIKU_SCRATCH", "results/lemon")
LEMON = os.environ.get("CHIKU_LEMON","inputs/lemon_200hz.npz")

def lemon_bank(per_cond=8):
    os.makedirs(SCRATCH,exist_ok=True)
    f = os.path.join(SCRATCH, "lemon.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["X"], z["y"], z["g"]
    d = np.load(LEMON)
    subs = sorted({k.split("|")[0] for k in d.files if k.endswith("|EO")})
    X, y, g = [], [], []
    for si, s in enumerate(subs):
        for c, lab in (("EO", 0), ("EC", 1)):
            k = f"{s}|{c}"
            if k not in d.files:
                continue
            x = d[k]
            starts = np.linspace(6000, x.shape[1] - 2000, per_cond).astype(int)
            for a in starts:
                X.append(x[:, a:a + 2000])
                y.append(lab)
                g.append(si)
    X, y, g = np.stack(X).astype(np.float32), np.array(y), np.array(g)
    np.savez(f, X=X, y=y, g=g)
    return X, y, g
