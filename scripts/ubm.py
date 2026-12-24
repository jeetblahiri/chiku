"""Meta's Universal Brain Model as a published encoder for the frozen comparisons.

Set UBM_WEIGHTS to a folder with config.json and model.safetensors from facebook/universal-brain-base (revision
821039809dcd, weights under CC BY-NC 4.0) and install universal-brain 0.1.1, which needs an environment of its own.

The model expects 0.1-75 Hz, notches at 50 and 60 Hz, robust scaling of each channel over a recording, clipping at 20 and
electrode positions in MNI coordinates. Evaluation banks hold separate windows, so `prepare` filters each window with
reflected padding, removes its mean in place of the 0.1-Hz high-pass, and takes the median and interquartile range of each
channel over all windows of a recording (of a session or participant where the bank does not name recordings).
"""
import os
from types import SimpleNamespace

import mne
import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def prepare(task, X=None):
    """Windows [N, C, T] in microvolts to the input scale of the model. Uses no labels."""
    X = np.asarray(task["X"] if X is None else X)
    record = next(task[k] for k in ("rec", "session", "pid") if task.get(k) is not None)
    record = np.char.add(np.char.add(np.asarray(task["pid"]).astype(str), "/"), np.asarray(record).astype(str))
    low = butter(4, 75, "low", fs=200, output="sos")
    out = np.empty(X.shape, np.float32)
    for r in np.unique(record):
        i = np.where(record == r)[0]
        x = np.asarray(X[i], np.float64)
        x -= x.mean(-1, keepdims=True)
        for f in (50, 60):
            x = filtfilt(*iirnotch(f, 30, 200), x)
        x = sosfiltfilt(low, x)
        q = np.percentile(x.transpose(1, 0, 2).reshape(x.shape[1], -1), (25, 50, 75), axis=1)[..., None]
        width = q[2] - q[0]
        width[width < 1e-9] = 1                                          # a flat channel stays at zero
        out[i] = np.clip((x - q[1]) / width, -20, 20)
    return out


def positions(channels):
    """MNI305 positions in metres. A bipolar channel sits midway between its electrodes."""
    from neuralset.extractors.channels import fsaverage_head_to_mni
    montage = mne.channels.make_standard_montage("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005")
    head = mne.create_info([c for c in montage.ch_names], 200, "eeg").set_montage(montage)
    place = {c["ch_name"].upper(): c["loc"][:3] for c in head["chs"]}
    alias = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    p = np.array([np.mean([place[alias.get(e.upper(), e.upper())] for e in c.split("-")], 0) for c in channels])
    return torch.as_tensor(mne.transforms.apply_trans(fsaverage_head_to_mni(), p), dtype=torch.float32)


class Encoder(torch.nn.Module):
    """Tokens [N, channels, half-second patches, 768] from prepared windows."""

    def __init__(self, channels, device):
        super().__init__()
        from universal_brain import load_encoder
        self.net = load_encoder(os.environ["UBM_WEIGHTS"], device="eeg", progress=False).to(device).eval()
        self.where, self.embed_dim = positions(channels).to(device), 768

    @torch.no_grad()
    def forward(self, x, return_features=True):
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type != "cpu"):
            h = self.net(x, self.where.expand(len(x), -1, -1))
        return dict(tokens=h.float().reshape(len(x), x.shape[1], -1, h.shape[-1]))


def build(channels, seconds, device):
    model = Encoder(channels, device)
    return model, SimpleNamespace(cls="UBM", scale="uv", fs=200, chunk_s=None, fwd_ch_names=False), seconds, sum(p.numel() for p in model.parameters())
