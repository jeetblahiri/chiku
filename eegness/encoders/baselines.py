"""RandomConvEncoder: a randomly initialised local convolutional token encoder, one of the reference feature sets.
"""
from __future__ import annotations
import numpy as np
from ..features import car


class RandomConvEncoder:
    """Random-init 1-D conv token encoder (receptive field ~0.7 s, stride 0.1 s @ 200 Hz).
    Input is CAR'd and scaled by a fixed 1/50 µV (no per-window z-scoring, so amplitude is kept).
    Readouts: 'mean' (average over tokens), 'max' (max over tokens)."""

    readouts = ("mean", "max")

    def __init__(self, n_ch: int = 19, width: int = 128, seed: int = 0, device: str = "cpu"):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        self.name = f"randconv_s{seed}"
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, 64, kernel_size=25, stride=5, padding=12), nn.GELU(),
            nn.Conv1d(64, width, kernel_size=9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=9, stride=2, padding=4), nn.GELU(),
        ).to(device).eval()
        self.device = device

    def tokens(self, x: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            t = torch.as_tensor(car(x) / 50.0, dtype=torch.float32, device=self.device)
            h = self.net(t)                         # [B, D, N]
        return h.permute(0, 2, 1).cpu().numpy()     # [B, N, D]

    def encode(self, x, ch_names, fs):
        tok = self.tokens(np.asarray(x))
        return {"mean": tok.mean(1), "max": tok.max(1)}
