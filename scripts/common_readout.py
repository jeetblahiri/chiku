"""Give every encoder the same readouts, from site summaries to the full time course.

  site     mean and maximum over time at each site plus global mean and maximum, 256 components
  time     up to eight time bins per site, 256 components
  detail   the same bins with every component kept

`--hold-out person` leaves out one training or validation participant at a time (BCI-IV-2a in the article).
`--hold-out split` fits on training and scores validation participants (evoked responses in the article).
Windows of test participants are dropped before the encoder runs. `raw`, `raw-filtered` and `raw-field` replace the
encoder by 50-ms voltages of the native channels, the same after the 0.5-45 Hz filter, and the 19-site field.

usage: python scripts/common_readout.py TASK MODEL --cache DIR --banks DIR --hold-out person --out scores.json
       MODEL is a checkpoint, a published encoder (axon, pratibha2, cbramod) or one of the raw options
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
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from chiku.physics import apply_operator, bandlimit
from eval_benchmarks import load_model, load_task

ALL = 10**6


def encoder(name, task, X, mask, device):
    if Path(name).suffix == ".pt":
        model = load_model(name, torch.device("cpu"))[0]
        net = model.enc.to(device).eval()                               # the input step runs on the CPU
        return lambda i: net(model._prep(torch.from_numpy(X[i:i + 32]), None if mask is None else torch.as_tensor(mask[i:i + 32]), task["op"])[0].to(device), None, None)
    from eegness.encoders.fm import apply_scale
    from eval_external_fms import _build_fm_for_task
    model, spec, *_ = _build_fm_for_task(name, task["channels"], X.shape[-1] / 200, device)
    return lambda i: model(torch.tensor(apply_scale(X[i:i + 32], spec.scale, None, fs=200.0), device=device, dtype=torch.float32), return_features=True)["tokens"]


@torch.no_grad()
def readouts(encode, n):
    site, time = [], []
    for i in range(0, n, 32):
        h = encode(i).float()
        N, S, P, D = h.shape
        k = min(8, P)
        site.append(torch.cat([h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], 1).cpu())
        time.append(h[:, :, : P // k * k].reshape(N, S, k, -1, D).mean(3).flatten(1).half().cpu())
    return torch.cat(site), torch.cat(time)


def voltage(name, task, X):
    batches = [torch.from_numpy(X[i:i + 256]) for i in range(0, len(X), 256)]
    if name == "raw-filtered":
        batches = [bandlimit(b) for b in batches]
    elif name == "raw-field":
        batches = [apply_operator(task["op"], b)["v"] for b in batches]
    Z = torch.cat(batches)
    Z = Z[..., : Z.shape[-1] // 10 * 10]
    return Z.reshape(*Z.shape[:-1], -1, 10).mean(-1).flatten(1)


def components(F, train, test):
    """Scores on every principal component, computed exactly from the Gram matrix of the training rows."""
    A, B = F[train].float(), F[test].float()
    mean, sd = A.mean(0), A.std(0)
    sd[sd < 1e-6] = 1
    A, B = (A - mean) / sd, (B - mean) / sd
    values, U = np.linalg.eigh((A @ A.T).double().numpy())
    order = values.argsort()[::-1]
    values, U = np.clip(values[order], 1e-6, None), U[:, order]
    return U * np.sqrt(values), (B @ A.T).double().numpy() @ U / np.sqrt(values)


def fit(A, y, B, C):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=C, max_iter=300, tol=1e-4, class_weight="balanced").fit(A, y).predict_proba(B)


def evaluate(F, y, person, outer, score, ranks, folds, grid):
    def cut(A, B, k):
        scale = np.sqrt((A[:, :k] ** 2).sum(1).mean()) / 16
        return A[:, :k] / scale, B[:, :k] / scale

    result = {k: [] for k in ranks}
    for train, test in outer:
        inner = [(train[a], train[b]) for a, b in GroupKFold(folds).split(train, y[train], person[train])]
        parts = [components(F, a, b) for a, b in inner]
        A, B = components(F, train, test)
        for k in ranks:
            tried = {c: np.mean([score(b, (lambda z: fit(z[0], y[a], z[1], c))(cut(*p, k))) for (a, b), p in zip(inner, parts)]) for c in grid}
            a, b = cut(A, B, k)
            result[k].append(score(test, fit(a, y[train], b, max(tried, key=tried.get))))
    return [dict(score=round(float(np.mean(result[k])), 2), folds=[round(float(v), 2) for v in result[k]]) for k in ranks]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("model")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--hold-out", choices=("person", "split"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    task = load_task(a.task, a.cache, a.banks)
    keep = np.where(task["split"] != "test")[0]
    X, y, person, split = np.asarray(task["X"][keep], np.float32), task["y"][keep], task["pid"][keep], task["split"][keep]
    mask = None if task["mask"] is None or task["op"] is not None else task["mask"][keep]
    score = lambda i, p: 100 * (roc_auc_score(y[i], p[:, 1]) if task["binary"] else balanced_accuracy_score(y[i], p.argmax(1)))
    if a.hold_out == "person":
        outer, folds, grid = [(np.where(person != p)[0], np.where(person == p)[0]) for p in np.unique(person)], 2, (1e-3, 1e-2, 1e-1)
    else:
        outer, folds, grid = [(np.where(split == "train")[0], np.where(split == "val")[0])], 3, (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    args = (y, person, outer, score)
    if a.model.startswith("raw"):
        R = dict(zip(("time", "detail"), evaluate(voltage(a.model, task, X), *args, [256, ALL], folds, grid)))
    else:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        site, time = readouts(encoder(a.model, task, X, mask, device), len(X))
        R = dict(site=evaluate(site, *args, [256], folds, grid)[0])
        R.update(zip(("time", "detail"), evaluate(time, *args, [256, ALL], folds, grid)))
    Path(a.out).write_text(json.dumps(R, indent=1))
    print(a.task, a.model if a.model.startswith("raw") else Path(a.model).name, {k: v["score"] for k, v in R.items()})


if __name__ == "__main__":
    main()
