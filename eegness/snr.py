"""Background RMS: the reference for an inserted IED's signal-to-noise ratio.
"""
from __future__ import annotations
import numpy as np


def background_rms(x: np.ndarray) -> float:
    """Median channel RMS of a (CAR) window -- the reference for event SNR."""
    xc = x - x.mean(axis=-2, keepdims=True)
    return float(np.median(np.sqrt(np.mean(xc ** 2, axis=-1))))
