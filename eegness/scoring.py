"""Score any EEG encoder with eta in one call.

    from eegness import score_encoder
    result = score_encoder(encoder)        # eta, family scores, delta_75 and 95% CIs
    print(result)

`encoder` is anything with encode(x, ch_names, fs) -> {"mean": [B, D]} (eegness/encoders/base.py),
or a plain function f(x) -> [B, D], which is wrapped with FunctionEncoder. It receives float32
windows x [B, 19, 2000]: 10 s of the 19 10-20 channels in eegness.montage.CH_NAMES_1020 order, in
µV at 200 Hz, 0.5 Hz high-passed, line-noise notched and common-average referenced. Resampling,
rescaling and channel mapping to the model's own conventions are the encoder's job;
eegness/encoders/fm.py shows how the 15 models in the paper are adapted.

The banks are the Study 1 banks of the paper (both vepiset halves pooled, and EEGMMIDB), loaded
from the cache or built there on first use. Embeddings are stored as float32, as in the paper,
since the tie tolerance of the index is set relative to float32 resolution. With the default
n_boot and seed, the bootstrap replicates are the paper's, so results are paired with its 15
models and with each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import abx, abxbanks
from .encoders.base import FunctionEncoder, encode_batched

BANKS = ("state_A", "state_B", "event_A", "event_B", "mmi_state")
LADDER_SYMBOL = {"state": "lambda", "event": "alpha", "where": "alpha"}


@dataclass
class EtaResult:
    name: str
    eta: float
    families: dict              # state / event / where -> eta_k
    delta75: dict               # family -> delta_75 (state: lambda, event/where: alpha); inf if never reached
    ci: dict                    # 'eta', each family, 'vig', 'rea' -> 95% two-way cluster bootstrap CI
    contrasts: dict             # the state family's two contrasts: vig (wake/sleep), rea (eyes open/closed)
    P: dict                     # family -> P at each ladder level
    n_boot: int
    seed: int
    boot: dict = field(default_factory=dict, repr=False)    # bootstrap replicates, paired across encoders

    def as_dict(self) -> dict:
        return {"name": self.name, "eta": self.eta, "families": self.families, "delta75": self.delta75,
                "ci": self.ci, "contrasts": self.contrasts, "P": self.P, "n_boot": self.n_boot, "seed": self.seed,
                "ladders": {k: list(v) for k, v in abx.LADDERS.items()}}

    def __str__(self) -> str:
        lines = [f"{self.name}", f"  eta     {self.eta:+.3f}  {_fmt_ci(self.ci.get('eta'))}"]
        for f in abx.FAMILIES:
            lines.append(f"  {f:7s} {self.families[f]:+.3f}  {_fmt_ci(self.ci.get(f))}  "
                         f"{LADDER_SYMBOL[f]}_75 {_fmt_delta75(f, self.delta75[f])}")
        return "\n".join(lines)


def _fmt_ci(c) -> str:
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]" if c else ""


def _fmt_delta75(family: str, v: float) -> str:
    if not np.isfinite(v):
        return "never"
    lo = abx.LADDERS[family][0]
    return f"<={lo:.3g}" if np.isclose(v, lo) else f"{v:.3g}"


def as_encoder(obj, name: str | None = None):
    """An Encoder as is; a plain function f(x) -> [B, D] wrapped with FunctionEncoder."""
    if hasattr(obj, "encode"):
        return obj
    if callable(obj):
        return FunctionEncoder(name or getattr(obj, "__name__", "encoder"), obj)
    raise TypeError(f"expected an object with encode(x, ch_names, fs) or a callable, got {type(obj).__name__}")


def load_banks(names=BANKS) -> dict:
    """The Study 1 banks, from EEGNESS_DATA/eta_banks, built and cached there on first use (which
    needs the vepiset and EEGMMIDB data; see the README)."""
    return {b: abxbanks.make_bank(b) for b in names}


def embed_banks(encoder, banks: dict, batch: int = 32, readout: str = "mean") -> dict:
    """bank name -> key -> [N, D] float32 embeddings, as scripts/embed.py stores them."""
    enc = as_encoder(encoder)
    return {b: {k: encode_batched(enc, bank.get(k), bank.ch_names, bank.fs, batch=batch)[readout].astype(np.float32)
                for k in bank.keys} for b, bank in banks.items()}


def pool(E: dict, banks: dict) -> tuple[dict, dict]:
    """Zs, metas for abx.score: the vepiset halves pooled (A then B) into 'vig' and 'event'; the
    EEGMMIDB bank, which holds exactly the Study 1 subjects of both halves, as 'rea'."""
    Zs, Ms = {}, {}
    for kind, prefix in (("vig", "state"), ("event", "event")):
        parts = [b for b in (f"{prefix}_A", f"{prefix}_B") if b in E]
        if parts:
            Zs[kind] = {k: np.concatenate([E[b][k] for b in parts], 0) for k in E[parts[0]]}
            metas = [banks[b].meta() for b in parts]
            Ms[kind] = {k: np.concatenate([np.asarray(m[k]) for m in metas], 0) for k in metas[0]}
    if "mmi_state" in E:
        Zs["rea"], Ms["rea"] = E["mmi_state"], dict(banks["mmi_state"].meta())
    return Zs, Ms


def score_encoder(encoder, *, banks: dict | None = None, n_boot: int = 2000, seed: int = 0, batch: int = 32,
                  readout: str = "mean", name: str | None = None) -> EtaResult:
    """eta of a frozen encoder on the Study 1 banks.

    encoder  an object with encode(x, ch_names, fs) -> {"mean": [B, D], ...}, or f(x) -> [B, D]
    banks    bank name -> bank (anything with .keys, .get(key), .meta(), .ch_names, .fs); default:
             the cached Study 1 banks (load_banks)
    n_boot   patient-bootstrap replicates for the CIs (0: none); seed fixes the draws
    readout  which output of encode to score
    """
    enc = as_encoder(encoder, name)
    banks = load_banks() if banks is None else banks
    Zs, Ms = pool(embed_banks(enc, banks, batch, readout), banks)
    s = abx.score(Zs, Ms, n_boot=n_boot, seed=seed)
    return EtaResult(name=name or getattr(enc, "name", type(enc).__name__), eta=s.eta, families=s.families,
                     delta75=s.threshold, ci={k: abx.ci(v) for k, v in s.boot.items()}, contrasts=s.contrasts,
                     P=s.P, n_boot=n_boot, seed=seed, boot=s.boot)


def delta(a: EtaResult, b: EtaResult, key: str = "eta") -> tuple[float, list[float]]:
    """a - b with its paired bootstrap CI (e.g. pretrained minus random-init twin: delta eta).
    Both results must come from the same banks, n_boot and seed."""
    if (a.n_boot, a.seed) != (b.n_boot, b.seed):
        raise ValueError("delta needs results scored with the same n_boot and seed")
    d = (a.eta - b.eta) if key == "eta" else (a.families[key] - b.families[key])
    return float(d), (abx.ci(a.boot[key] - b.boot[key]) if a.n_boot else [float("nan")] * 2)
