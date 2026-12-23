"""Signal operators used by the banks: common average reference and event insertion.

All functions take x[..., C, T] (µV, float) and return an array of the same shape.
"""
from __future__ import annotations
import numpy as np


def car(x: np.ndarray) -> np.ndarray:
    """Common average reference: P = I - 11^T/C (exactly removes any common reference signal)."""
    return x - x.mean(axis=-2, keepdims=True)


def insert_event(x: np.ndarray, ev: np.ndarray, t0: int) -> np.ndarray:
    """Add an event waveform ev[C, L] (already tapered) starting at sample t0."""
    out = np.array(x, dtype=np.float64, copy=True)
    L = ev.shape[-1]
    t1 = min(out.shape[-1], t0 + L)
    out[..., :, t0:t1] += ev[..., : t1 - t0]
    return out
