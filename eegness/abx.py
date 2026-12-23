"""The EEG-ness index eta.

Definition. An EEG window is one realisation of a brain process. Its meaning is the process
(background state, transient events, their location); the particular sample path is not. A
representation f has EEG-ness to the degree that its geometry separates windows by meaning across
independent realisations: the ABX discriminability of EEG meaning, the analogue of the ABX phone
discriminability used to evaluate speech representations.

    P_k(delta) = P[ d(f(X), f(A)) < d(f(X), f(B_delta)) ]          (ties count 1/2)

    X, A     two independent real windows with the same meaning (same patient, same state)
    B_delta  a third real window of that patient and state with one meaning changed by delta,
             delta in natural units (abxbanks): lambda = fraction of the patient's own state change,
             alpha = multiple of a real IED's natural amplitude
    d        Euclidean distance in the model's own embedding space (invariant to rotation,
             translation and isotropic scaling of the embedding)

    Chance is P = 1/2 for any map that ignores the meaning change: a collapsed map (all ties), an
    input-independent or noise-dominated map, or one that only encodes the realisation.

    Estimation. Each anchor also has its null triplet (X, A, B_0): the same three windows with the
    meaning NOT changed, for which P = 1/2 exactly (the roles are random). P_k(delta) is estimated
    as 1/2 + mean[ABX(X, A, B_delta) - ABX(X, A, B_0)], a control-variate estimator: unbiased, and
    free of the sampling noise of each anchor's three-window geometry, which is otherwise shared
    by every level of the ladder.

    eta_k = mean over the fixed log-spaced ladder of delta of (2 P_k(delta) - 1)
            (the area under the chance-corrected psychometric function: 0 at chance, 1 when the
             meaning change is always detected; unbiased, uncensored, shrinks to 0 under noise)
    eta   = (eta_state + eta_event + eta_where) / 3
    The state family averages its two contrasts, vigilance (vepiset wake <-> sleep) and
    reactivity (EEGMMIDB eyes open <-> closed).

Readable thresholds (report cards, not part of eta): delta_75 = where the monotone fit of P_k
crosses 3/4 (the conventional two-alternative threshold, halfway from chance to perfect).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .abxbanks import AMP_LADDER, STATE_LADDER

FAMILIES = ("state", "event", "where")
LADDERS = {"state": STATE_LADDER, "event": AMP_LADDER, "where": AMP_LADDER}
FAMILY_BANKS = {"state": ("vig", "rea"), "event": ("event",), "where": ("event",)}
ID_OFFSET = {"vig": 0, "rea": 10000, "event": 0}     # vepiset patient index; EEGMMIDB subject + 10000
TOL_REL = 1e-5          # float32 storage resolution, relative to the median X-A distance
CRITERION = 0.75


def euclid(A, B):
    return np.linalg.norm(np.asarray(A, np.float64) - np.asarray(B, np.float64), axis=1)


def cosine(A, B):
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return 1.0 - (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)


def triplets(family: str, n_levels: int) -> list[list[tuple[str, str, str, str]]]:
    """Per ladder level, the (X, A, B, B_0) keys: B_0 is B's window with the meaning unchanged.
    X and A swap roles (both orders scored); the event family is scored in both directions (B gains
    the IED; X and A carry it and B does not)."""
    if family == "state":
        return [[("x1", "x2", f"m{j}", "x3"), ("x2", "x1", f"m{j}", "x3")] for j in range(n_levels)]
    if family == "event":
        return [[("b1", "b2", f"e3_{j}", "b3"), ("b2", "b1", f"e3_{j}", "b3"),
                 (f"e1_{j}", f"e2_{j}", "b3", f"e3_{j}"), (f"e2_{j}", f"e1_{j}", "b3", f"e3_{j}")]
                for j in range(n_levels)]
    if family == "where":
        return [[(f"e1_{j}", f"e2_{j}", f"w3_{j}", f"e3_{j}"), (f"e2_{j}", f"e1_{j}", f"w3_{j}", f"e3_{j}")]
                for j in range(n_levels)]
    raise ValueError(family)


def endpoint_triplets() -> list[tuple[str, str, str, str]]:
    """State family endpoint check: the real other-state window as B (natural ABX)."""
    return [("x1", "x2", "xr", "x3"), ("x2", "x1", "xr", "x3")]


def _abx(dxa, dxb, tol):
    d = np.asarray(dxb) - np.asarray(dxa)
    return np.where(d > tol, 1.0, np.where(d < -tol, 0.0, 0.5))


def prepare(Z: dict, metric: str = "euclid") -> dict:
    """Embedding preprocessing. 'euclid' (primary): none. Robustness metrics: 'std_euclid'
    (per-dimension z-score over the bank's unmanipulated windows) and 'cosine' (after centring on
    the same windows)."""
    if metric == "euclid":
        return Z
    nat = [k for k in ("x1", "x2", "x3", "xr", "b1", "b2", "b3", "x0") if k in Z]
    R = np.concatenate([np.asarray(Z[k], np.float64) for k in nat], 0)
    mu, sd = R.mean(0), R.std(0)
    if metric == "std_euclid":
        keep = sd > 1e-8 * (sd.max() + 1e-30)
        return {k: (np.asarray(v, np.float64)[:, keep] - mu[keep]) / sd[keep] for k, v in Z.items()}
    if metric == "cosine":
        return {k: np.asarray(v, np.float64) - mu for k, v in Z.items()}
    raise ValueError(metric)


def _tol(E, dist, family):
    a, b = ("x1", "x2") if family == "state" else ("b1", "b2")
    return TOL_REL * float(np.median(dist(E[a], E[b])))


def outcomes(Z: dict, family: str, n_levels: int, metric: str = "euclid") -> np.ndarray:
    """[n_levels, N] per-anchor control-variate outcomes 1/2 + ABX(X, A, B) - ABX(X, A, B_0),
    averaged over the anchor's triplets; their mean estimates P (1 = B always farther from X than
    A; 1/2 = chance)."""
    E = prepare(Z, metric)
    dist = cosine if metric == "cosine" else euclid
    tol = _tol(E, dist, family)
    return np.stack([np.mean([0.5 + _abx(dist(E[x], E[a]), dist(E[x], E[b]), tol)
                              - _abx(dist(E[x], E[a]), dist(E[x], E[b0]), tol) for x, a, b, b0 in trips], axis=0)
                     for trips in triplets(family, n_levels)])


def raw_outcomes(Z: dict, family: str, n_levels: int, metric: str = "euclid") -> np.ndarray:
    """The plain ABX outcomes (no control variate), for the null check."""
    E = prepare(Z, metric)
    dist = cosine if metric == "cosine" else euclid
    tol = _tol(E, dist, family)
    return np.stack([np.mean([_abx(dist(E[x], E[a]), dist(E[x], E[b]), tol) for x, a, b, _ in trips], axis=0)
                     for trips in triplets(family, n_levels)])


def endpoint_outcomes(Z: dict, metric: str = "euclid") -> np.ndarray:
    E = prepare(Z, metric)
    dist = cosine if metric == "cosine" else euclid
    tol = _tol(E, dist, "state")
    return np.mean([0.5 + _abx(dist(E[x], E[a]), dist(E[x], E[b]), tol) - _abx(dist(E[x], E[a]), dist(E[x], E[b0]), tol)
                    for x, a, b, b0 in endpoint_triplets()], axis=0)


def curve(O: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    if w is None:
        return O.mean(1)
    return (O * w[None]).sum(1) / max(float(w.sum()), 1e-12)


def isotonic(p: np.ndarray) -> np.ndarray:
    blocks: list[list[float]] = []
    for v in p:
        blocks.append([float(v), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([[v] * int(n) for v, n in blocks])


def threshold(levels, P, crit: float = CRITERION) -> float:
    """Ladder value at which the monotone fit of P first reaches crit (log interpolation); the
    first level if already reached there (left-censored), inf if never reached."""
    lv = np.log(np.asarray(levels, np.float64))
    q = isotonic(np.asarray(P, np.float64))
    if q[0] >= crit:
        return float(np.exp(lv[0]))
    above = np.nonzero(q >= crit)[0]
    if len(above) == 0:
        return float("inf")
    j = int(above[0])
    f = (crit - q[j - 1]) / (q[j] - q[j - 1])
    return float(np.exp(lv[j - 1] + f * (lv[j] - lv[j - 1])))


# ---------------------------------------------------------------------------------------------
# Patient bootstrap. One multinomial draw over all patients per replicate; a state anchor gets the
# weight of its patient, an event/where anchor the product of its source and target weights
# (two-way cluster bootstrap). Draws depend only on (patients, seed): differences between
# encoders scored on the same banks are paired.
# ---------------------------------------------------------------------------------------------
def _ids(kind: str, m: dict) -> list[np.ndarray]:
    o = ID_OFFSET[kind]
    if kind == "event":
        return [np.asarray(m["src"]).astype(int) + o, np.asarray(m["tgt"]).astype(int) + o]
    return [np.asarray(m["subject"]).astype(int) + o]


def boot_weights(metas: dict, n_boot: int, seed: int = 0) -> dict[str, np.ndarray]:
    """metas: bank kind ('vig' / 'rea' / 'event') -> meta dict. Returns kind -> [n_boot, N]."""
    ids = np.array(sorted({int(v) for k, m in metas.items() for a in _ids(k, m) for v in np.unique(a)}))
    pos = {int(v): i for i, v in enumerate(ids)}
    rng = np.random.default_rng([seed, 2027])
    C = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=n_boot).astype(np.float64)
    out = {}
    for kind, m in metas.items():
        w = np.ones((n_boot, len(_ids(kind, m)[0])))
        for a in _ids(kind, m):
            w = w * C[:, [pos[int(v)] for v in a]]
        out[kind] = w
    return out


def subset(Z: dict, meta: dict, mask) -> tuple[dict, dict]:
    mask = np.asarray(mask, bool)
    return {k: np.asarray(v)[mask] for k, v in Z.items()}, {k: np.asarray(v)[mask] for k, v in meta.items()}


@dataclass
class Scored:
    eta: float
    families: dict
    P: dict                              # family -> [n_levels]   (state: mean of its contrasts)
    threshold: dict                      # family -> delta_75 (report cards)
    endpoint: dict                       # state contrast -> P with the real other-state window
    contrasts: dict                      # state contrast -> area
    boot: dict = field(default_factory=dict)   # 'eta' / family / contrast -> [n_boot]
    O: dict = field(default_factory=dict)      # (family, bank) -> [n_levels, N] outcomes


def score(Zs: dict, metas: dict, n_boot: int = 2000, seed: int = 0, metric: str = "euclid",
          W: dict | None = None, families=FAMILIES) -> Scored:
    """Zs: bank kind ('vig', 'rea', 'event') -> embedding dict for that bank; metas likewise.
    A family whose banks are partly missing is scored on the banks given."""
    O = {(f, b): outcomes(Zs[b], f, len(LADDERS[f]), metric)
         for f in families for b in FAMILY_BANKS[f] if b in Zs}
    banks = {f: [b for b in FAMILY_BANKS[f] if b in Zs] for f in families}
    P = {f: np.mean([curve(O[(f, b)]) for b in banks[f]], 0) for f in families}
    fam = {f: float((2 * P[f] - 1).mean()) for f in families}
    ps = {f: threshold(LADDERS[f], P[f]) for f in families}
    end = {b: float(endpoint_outcomes(Zs[b], metric).mean()) for b in banks.get("state", [])}
    con = {b: float((2 * curve(O[("state", b)]) - 1).mean()) for b in banks.get("state", [])}
    boot = {}
    if n_boot:
        W = W or boot_weights({b: metas[b] for f in families for b in banks[f]}, n_boot, seed)
        bc = {}
        for (f, b), Ob in O.items():
            w = W[b]
            bc[(f, b)] = (2 * (Ob[None] * w[:, None, :]).sum(2) / np.maximum(w.sum(1, keepdims=True), 1e-12) - 1).mean(1)
        for f in families:
            boot[f] = np.mean([bc[(f, b)] for b in banks[f]], 0)
        for b in banks.get("state", []):
            boot[b] = bc[("state", b)]
        boot["eta"] = np.mean([boot[f] for f in families], 0)
    return Scored(float(np.mean([fam[f] for f in families])), fam, {f: P[f].tolist() for f in families},
                  ps, end, con, boot, O)


def ci(a, q=(0.025, 0.975)) -> list[float]:
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return [float(np.quantile(a, q[0])), float(np.quantile(a, q[1]))] if len(a) else [float("nan")] * 2


# ---------------------------------------------------------------------------------------------
# Diagnostics (not part of eta)
# ---------------------------------------------------------------------------------------------
def information_curve(Z: dict, meta: dict, family: str, max_dim: int = 256) -> list[float]:
    """Linear decodability of the same meaning change at each ladder level: a patient-grouped
    5-fold logistic probe separating B_delta from same-meaning windows (state: x1, x2 vs m_j;
    event: b1, b2 vs e3_j; where: e1_j, e2_j vs w3_j). Embeddings reduced to <= 256 PCs fitted on
    the unmanipulated windows."""
    from . import metrics as M
    n = len(LADDERS[family])
    nat = ["x1", "x2", "x3"] if family == "state" else ["b1", "b2", "b3"]
    R = np.concatenate([np.asarray(Z[k], np.float64) for k in nat], 0)
    mu = R.mean(0)
    _, _, Vt = np.linalg.svd(R - mu, full_matrices=False)
    Vt = Vt[:max_dim]
    proj = lambda k: (np.asarray(Z[k], np.float64) - mu) @ Vt.T
    g = np.asarray(meta["subject"] if family == "state" else meta["tgt"])
    out = []
    for j in range(n):
        if family == "state":
            neg, pos = ["x1", "x2"], [f"m{j}"]
        elif family == "event":
            neg, pos = ["b1", "b2"], [f"e3_{j}"]
        else:
            neg, pos = [f"e1_{j}", f"e2_{j}"], [f"w3_{j}"]
        X = np.concatenate([proj(k) for k in neg + pos], 0)
        y = np.r_[np.zeros(len(neg) * len(g)), np.ones(len(pos) * len(g))]
        out.append(float(M.probe_auroc(X, y, groups=np.tile(g, len(neg) + len(pos)))))
    return out


def add_noise(Z: dict, sd: float, seed: int = 0) -> dict:
    """Validity check V4: isotropic Gaussian noise, sd in units of the RMS distance of the
    unmanipulated windows from their mean, added to every window independently."""
    nat = [k for k in ("x1", "x2", "x3", "xr", "b1", "b2", "b3") if k in Z]
    R = np.concatenate([np.asarray(Z[k], np.float64) for k in nat], 0)
    scale = float(np.sqrt(((R - R.mean(0)) ** 2).sum(1).mean()))
    D = R.shape[1]
    rng = np.random.default_rng([seed, int(round(sd * 1000))])
    return {k: np.asarray(v, np.float64) + sd * scale / np.sqrt(D) * rng.standard_normal(np.shape(v))
            for k, v in Z.items()}
