"""Compare encoders on equal terms: same participants, recording views, readout, classifier and tuning.

Uses training and validation participants only. Windows of test participants are dropped before anything is computed.
Each source of information becomes one kernel:

  state      log band powers and covariance of the original recording
  event      voltages of the aligned recording in 50-ms bins (250 ms for windows longer than five seconds)
  location   log covariance of the aligned recording in five bands
  encoder    tokens in up to eight time bins per site, on the original and on the aligned recording,
             or one kernel per branch for the three-branch encoder

Every kernel gets a class-balanced ridge classifier tuned on inner participant groups. A small logistic model, fitted to
out-of-fold predictions, combines the kernels. The aligned view uses all of a participant's windows, without labels.

usage: python scripts/equal_terms.py TASK --cache DIR --banks DIR --out scores.json [CHECKPOINT ...] [--published axon pratibha2 ubm]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from chiku import branches
from eval_benchmarks import load_model, load_task, precompute_bg

FS = 200
RIDGE = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LOCATION_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 95))


def robust_covariance(windows, device):
    """Mean covariance of one participant [S, S]. Windows above three times the median power count for less."""
    c = torch.cat([(z := windows[j:j + 256].to(device).double()) @ z.mT for j in range(0, len(windows), 256)])
    power = torch.diagonal(c, dim1=1, dim2=2).sum(1)
    weight = (3 * power.median() / power.clamp(min=1e-9)).clamp(max=1)
    return (c * weight[:, None, None]).sum(0) / weight.sum() / windows.shape[-1]


class Task:
    def __init__(self, name, cache, banks, device):
        d = load_task(name, cache, banks)
        keep = np.where(d["split"] != "test")[0]
        self.name, self.device, self.binary, self.op, self.channels = name, device, d["binary"], d["op"], d["channels"]
        self.X = torch.from_numpy(np.asarray(d["X"][keep], np.float32))
        self.mask = None if d["mask"] is None else torch.from_numpy(np.asarray(d["mask"][keep]))
        self.y, self.person = d["y"][keep], d["pid"][keep]
        self.recording = d["rec"][keep] if name == "tuab" else None       # abnormality is scored per recording
        self.records = {k: d[k][keep] for k in ("pid", "rec", "session") if d.get(k) is not None}
        self.raw = dict(d, X=self.X.numpy(), mask=None if self.mask is None else self.mask.numpy())
        self.N, self.S, self.T = self.X.shape
        self.classes = int(self.y.max()) + 1
        rows = json.loads((ROOT / "study/dev_folds.json").read_text())[name]
        self.folds = np.array([[-1 if c == "-" else int(c) for c in r] for r in rows], np.int8)
        assert self.folds.shape[1] == self.N, "The evaluation bank differs from the one used for the stored folds"
        self.outer = [(np.where(self.folds[0] != f)[0], np.where(self.folds[0] == f)[0]) for f in range(len(self.folds) - 1)]
        target = torch.zeros(self.N, self.classes, device=device, dtype=torch.float64)
        target[range(self.N), self.y] = 1
        self.target = target - 1 / self.classes

    def score(self, i, p):
        if not self.binary:
            return 100 * balanced_accuracy_score(self.y[i], p.argmax(1))
        q, y = p[:, 1], self.y[i]
        if self.recording is not None:
            r = self.recording[i]
            names = np.unique(r)
            q, y = np.array([q[r == a].mean() for a in names]), np.array([y[r == a][0] for a in names])
        return 100 * roc_auc_score(y, q)

    def aligned(self):
        Z = self.X.clone()
        eye = torch.eye(self.S, device=self.device, dtype=torch.float64)
        for p in np.unique(self.person):
            i = np.where(self.person == p)[0]
            c = robust_covariance(self.X[i], self.device)
            power = c.trace() / self.S
            values, vectors = torch.linalg.eigh(c + 1e-3 * power * eye)
            W = (power.sqrt() * (vectors * values.rsqrt()) @ vectors.T).float()
            for j in range(0, len(i), 256):
                Z[i[j:j + 256]] = (W @ self.X[i[j:j + 256]].to(self.device)).cpu()
        return Z


def state_features(t):
    return torch.cat([v.reshape(t.N, -1) for v in precompute_bg(t.raw, torch.device(t.device)).values()], 1).cpu()


def event_features(t, Z):
    q = 10 if t.T <= 1000 else 50
    return Z[..., :t.T // q * q].reshape(t.N, t.S, -1, q).mean(-1).flatten(1)


def location_features(t, Z):
    f = torch.fft.rfftfreq(t.T, 1 / FS)
    upper = torch.triu_indices(t.S, t.S)
    eye = torch.eye(t.S, device=t.device)
    out = [[] for _ in LOCATION_BANDS]
    for i in range(0, t.N, 256):
        spectrum = torch.fft.rfft(Z[i:i + 256].to(t.device))
        for b, (lo, hi) in enumerate(LOCATION_BANDS):
            F = spectrum[..., (f >= lo) & (f < hi)]
            c = torch.einsum("nct,ndt->ncd", F, F.conj()).real.double() / t.T**2
            power = torch.diagonal(c, dim1=1, dim2=2).mean(-1)[:, None, None]
            values, vectors = torch.linalg.eigh(c + (1e-2 * power + 1e-12) * eye)
            logs = (vectors * values.clamp(min=1e-14).log()[:, None]) @ vectors.mT
            out[b].append(logs[:, upper[0], upper[1]].float().cpu())
    return torch.cat([torch.cat(a) for a in out], 1)


def bins(h):
    """Average tokens [n, sites, patches, d] into at most eight time bins and flatten."""
    n, s, p, d = h.shape
    k = min(8, p)
    return h[:, :, :p // k * k].float().reshape(n, s, k, -1, d).mean(3).flatten(1).half().cpu()


@torch.no_grad()
def common_tokens(t, model, Z):
    out = []
    for i in range(0, t.N, 128):
        mask = None if t.mask is None or t.op is not None else t.mask[i:i + 128].to(t.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t.device == "cuda"):
            out.append(bins(model.embed_tokens(Z[i:i + 128].to(t.device), mask, t.op)))
    return torch.cat(out)


@torch.no_grad()
def published_tokens(t, model, spec, Z, device):
    from eegness.encoders.fm import apply_scale
    return torch.cat([bins(model(torch.tensor(apply_scale(Z[i:i + 64].numpy(), spec.scale, None, fs=200.0), device=device, dtype=torch.float32),
                                 return_features=True)["tokens"]) for i in range(0, t.N, 64)])


@torch.no_grad()
def branch_tokens(t, net):
    """Tokens of each branch. The input step projects to 19 sites and removes 50- and 60-Hz mains."""
    Z, mask = t.X, torch.ones(t.N, t.S, dtype=torch.bool) if t.mask is None else t.mask
    if t.op is not None:
        Z, mask = torch.as_tensor(t.op.pot, dtype=torch.float32) @ t.X, torch.ones(t.N, 19, dtype=torch.bool)
    f = torch.fft.rfftfreq(t.T, 1 / FS)
    mains = ((f - 50).abs() < 1.5) | ((f - 60).abs() < 1.5)
    Z = torch.cat([torch.fft.irfft(torch.fft.rfft(Z[i:i + 512]) * ~mains, n=t.T) for i in range(0, t.N, 512)])
    W, a = torch.zeros(t.N, 19, 19), torch.zeros(t.N)
    for p in np.unique(t.person):
        i = np.where(t.person == p)[0]
        W[i], a[i] = branches.whitener(robust_covariance(Z[i], t.device).cpu(), mask[i].any(0), net.cfg["car"])
    out = {}
    for i in range(0, t.N, 128):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t.device == "cuda"):
            h = net.encode(*(v[i:i + 128].to(t.device) for v in (Z, W, a, mask)))
        for k, v in h.items():
            out.setdefault(k, []).append(bins(v))
    return {k: torch.cat(v) for k, v in out.items()}


def ridge(t, K, train, test, strengths):
    a, b = (torch.as_tensor(i, device=t.device) for i in (train, test))
    count = np.bincount(t.y[train], minlength=t.classes)
    root = torch.as_tensor(len(train) / (t.classes * count[t.y[train]]), device=t.device).sqrt()
    Ka, eye = K[a][:, a] * root[:, None] * root, torch.eye(len(a), device=t.device, dtype=torch.float64)
    return [(K[b][:, a] * root @ torch.cholesky_solve(root[:, None] * t.target[a], torch.linalg.cholesky(Ka + s * eye))).cpu().numpy() for s in strengths]


def predict(t, features):
    """For each outer fold: out-of-fold predictions on its training set and predictions on the held-out group."""
    K = torch.zeros(t.N, t.N, device=t.device, dtype=torch.float64)
    for j in range(0, features.shape[1], 2048):
        z = features[:, j:j + 2048].float()
        sd = z.std(0)                                                   # one label-free scaling of all development windows
        sd[sd < 1e-6] = 1
        z = ((z - z.mean(0)) / sd).to(t.device).double()
        K += z @ z.T
    K /= K.diagonal().mean()
    result = []
    for f, (train, held) in enumerate(t.outer):
        inner = [(train[t.folds[1 + f][train] != q], train[t.folds[1 + f][train] == q]) for q in range(3)]
        trial = [ridge(t, K, a, b, RIDGE) for a, b in inner]
        best = int(np.argmax([np.mean([t.score(b, trial[q][s]) for q, (_, b) in enumerate(inner)]) for s in range(len(RIDGE))]))
        oof = np.zeros((t.N, t.classes))
        for q, (_, b) in enumerate(inner):
            oof[b] = trial[q][best]
        result.append((oof[train], ridge(t, K, train, held, [RIDGE[best]])[0]))
    return result


def combine(t, blocks):
    scores = []
    for f, (train, held) in enumerate(t.outer):
        if len(blocks) == 1:
            p = blocks[0][f][1]
        else:
            A, Q = (np.concatenate([b[f][k] for b in blocks], 1) for k in (0, 1))
            scale = A.std(0) + 1e-9
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = LogisticRegression(C=0.1, max_iter=300, tol=1e-4, class_weight="balanced").fit(A / scale, t.y[train]).predict_proba(Q / scale)
        scores.append(t.score(held, p))
    return dict(score=round(float(np.mean(scores)), 2), folds=[round(float(s), 1) for s in scores])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--published", nargs="*", default=[])
    ap.add_argument("--cache", required=True, help="folder with the TUAB and TUSZ arrays")
    ap.add_argument("--banks", required=True, help="folder with the other evaluation banks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = Task(a.task, a.cache, a.banks, device)
    Z = t.aligned()
    B = dict(state=predict(t, state_features(t)), event=predict(t, event_features(t, Z)), location=predict(t, location_features(t, Z)))
    signal = list(B.values())
    R = {k: combine(t, [v]) for k, v in B.items()}
    R["event + location"], R["signal"] = combine(t, signal[1:]), combine(t, signal)
    for path in a.checkpoints + a.published:
        if path in a.published:
            from eval_external_fms import _build_fm_for_task
            where = "mps" if torch.backends.mps.is_available() else device
            model, spec, *_ = _build_fm_for_task(path, t.channels, t.T / FS, where)
            inputs = (t.X, Z)
            if path == "ubm":
                import ubm
                inputs = [torch.from_numpy(ubm.prepare(t.records, z.numpy())) for z in inputs]
            name, views = path, (published_tokens(t, model, spec, z, where) for z in inputs)
        else:
            p = Path(path)
            name = p.parent.name if p.stem == "embed" or p.stem.startswith("u") else p.stem
            if "c3" in torch.load(path, map_location="cpu", weights_only=False):
                blocks = {k: predict(t, F) for k, F in branch_tokens(t, branches.load(path, device)).items()}
                for k, b in blocks.items():
                    R[f"{name} | branch {k}"] = combine(t, [b])
                R[f"{name} | learned"] = combine(t, list(blocks.values()))
                R[f"{name} | with signal"] = combine(t, signal + list(blocks.values()))
                continue
            model = load_model(path, torch.device(device))[0]
            views = [common_tokens(t, model, z) for z in (t.X, Z)]
        original, aligned = (predict(t, v) for v in views)
        for label, blocks in {"original": [original], "aligned": [aligned], "both": [original, aligned],
                              "signal + original": signal + [original], "signal + both": signal + [original, aligned]}.items():
            R[f"{name} | {label}"] = combine(t, blocks)
    Path(a.out).write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(f"{k:58s}{v['score']:7.2f}")


if __name__ == "__main__":
    main()
