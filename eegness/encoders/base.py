"""Common encoder interface. Every representation under test -- analytic reference, random-init
twin, or pretrained foundation model -- is wrapped so that

    out = enc.encode(x[B, C, T] µV @ fs, ch_names)   ->  dict of readouts

returns at least out["mean"] [B, D] (the literature-standard pooled embedding). Token-level
models additionally return out["max"] [B, D] (max over tokens) and optionally out["tokens"]
[B, N, D] for attentive probes. Analytic encoders return the same vector under every key.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Encoder(Protocol):
    name: str
    readouts: tuple[str, ...]

    def encode(self, x: np.ndarray, ch_names: list[str], fs: float) -> dict[str, np.ndarray]:
        ...


class FunctionEncoder:
    """Wrap a feature function f(x[B,C,T]) -> [B, D] as an Encoder with a single readout."""

    readouts = ("mean",)

    def __init__(self, name: str, fn):
        self.name, self.fn = name, fn

    def encode(self, x, ch_names, fs):
        z = np.asarray(self.fn(x), dtype=np.float64)
        return {"mean": z.reshape(len(x), -1)}


def encode_batched(enc, x: np.ndarray, ch_names, fs, batch: int = 64) -> dict[str, np.ndarray]:
    outs: dict[str, list] = {}
    for i in range(0, len(x), batch):
        o = enc.encode(x[i:i + batch], ch_names, fs)
        for k, v in o.items():
            if k == "tokens":
                continue
            outs.setdefault(k, []).append(np.asarray(v))
    return {k: np.concatenate(v, 0) for k, v in outs.items()}
