"""Open-source EEG foundation models loaded straight from their public checkpoints (braindecode
model zoo on the Hugging Face Hub; safetensors only). No benchmark harness is involved: every
model sees the same 19-channel 10-20 windows in µV at 200 Hz and is adapted by a fixed,
documented input spec (sampling rate, amplitude convention, channel mapping).

Protocol:
  * channels  -- the 19 standard 10-20 electrodes with MNE standard_1020 positions. Models that
                 accept arbitrary named/positioned channels get them natively; fixed-montage
                 models get braindecode's ChannelLayer ('spline') onto their pretraining montage
                 (a fixed linear map; for BIOT it forms the TCP bipolar derivations).
  * time      -- the 10-s window resampled to the model's pretraining rate; models whose
                 positional encodings are bounded process consecutive native-length chunks and
                 their embeddings are averaged (= mean pooling over a longer token sequence).
  * amplitude -- each model's published convention (µV/100, mV, per-channel p95 or z-score);
                 'assumed' marks conventions we could not confirm in the original code.
  * readout   -- braindecode's standard mean-pooled embedding: model(x, return_features=True)
                 ["embedding"], i.e. the frozen representation a linear probe would see.
  * twin      -- the same architecture and config, randomly initialised (seeded): the floor
                 that separates what pretraining learned from what the architecture imposes.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..montage import CH_NAMES_1020


@dataclass
class FMSpec:
    cls: str
    repo: str
    fs: float
    scale: str                       # uv | uv100 | mv | p95 | zscore | zclip15 | bank_maxabs | clip500_uv100
    strategy: str = "native"         # native | spline
    filename: str | None = None
    kwargs: dict = field(default_factory=dict)
    chunk_s: float | None = None     # native window if the model cannot take 10 s at once
    year: int = 0
    objective: str = ""
    assumed: tuple = ()              # which parts of the spec are assumptions ('fs', 'scale')
    bench: str | None = None         # name in EEG-FM-Bench / AdaBrain-Bench tables
    fwd_ch_names: bool = False       # pass upper-case channel names to forward (LaBraM)
    build_s: float | None = None     # window the checkpoint's head was saved for (load only)


ROSTER: dict[str, FMSpec] = {
    "bendr": FMSpec("BENDR", "braindecode/braindecode-bendr", 250, "bank_maxabs", "spline",
                    year=2021, objective="contrastive (wav2vec 2.0-style)", assumed=("scale",), bench="BENDR"),
    "biot": FMSpec("BIOT", "braindecode/biot-pretrained-six-datasets-18chs", 200, "p95", "spline",
                   year=2023, objective="contrastive + supervised (STFT tokens)", bench="BIOT"),
    "labram": FMSpec("Labram", "braindecode/labram-pretrained", 200, "uv100", "native", fwd_ch_names=True,
                     year=2024, objective="masked VQ-token prediction", bench="LaBraM"),
    "eegpt": FMSpec("EEGPT", "braindecode/eegpt-pretrained", 256, "mv", "native", chunk_s=4.0,
                    year=2024, objective="dual self-supervised (alignment + masked recon.)",
                    assumed=("scale",), bench="EEGPT"),
    "signaljepa": FMSpec("SignalJEPA", "braindecode/signal-jepa", 128, "uv", "native",
                         year=2024, objective="JEPA (latent prediction)"),
    "cbramod": FMSpec("CBraMod", "braindecode/cbramod-pretrained", 200, "uv100", "native",
                      year=2025, objective="masked patch reconstruction", bench="CBraMod"),
    "codebrain": FMSpec("CodeBrain", "braindecode/codebrain-pretrained", 200, "uv100", "spline", build_s=30.0,
                        year=2025, objective="tokenizer + masked code prediction", assumed=("scale",)),
    "reve": FMSpec("REVE", "brain-bzh/reve-base", 200, "zclip15", "native",
                   year=2025, objective="masked autoencoding (4D pos. enc.)", bench="REVE"),
    "luna": FMSpec("LUNA", "PulpBio/LUNA", 256, "zscore", "native", filename="LUNA_base.safetensors",
                   kwargs=dict(embed_dim=64, num_queries=4, depth=8),
                   year=2025, objective="masked reconstruction (topology-agnostic)", assumed=("fs", "scale")),
    "brainomni": FMSpec("BrainOmni", "braindecode/brainomni-tiny-pretrained", 256, "zscore", "native",
                        year=2025, objective="tokenizer + masked token prediction (EEG+MEG)", assumed=("scale",)),
    "eegdino": FMSpec("EEGDINO", "braindecode/eegdino-small-pretrained", 200, "uv100", "native",
                      year=2025, objective="hierarchical self-distillation (DINO)"),
    "steegformer": FMSpec("STEEGFormer", "braindecode/STEEGFormer-small", 128, "zscore", "native",
                          year=2025, objective="masked autoencoding", assumed=("fs", "scale")),
    "neurorvq": FMSpec("NeuroRVQ", "braindecode/neurorvq-eeg-pretrained", 200, "clip500_uv100", "native",
                       year=2025, objective="multi-scale RVQ tokens + masked prediction", assumed=("scale",)),
    "pratibha2": FMSpec("Pratibha2", "braindecode/pratibha2-pretrained", 200, "uv", "native",
                        year=2026, objective="masked modelling (per-window z-score inside)"),
    "axon": FMSpec("AXON", "MannasAI/axon-eeg", 200, "uv", "native",
                   year=2026, objective="masked modelling (per-window z-score inside)"),
}


# ---------------------------------------------------------------------------------------------
# Input adaptation
# ---------------------------------------------------------------------------------------------
def chs_info_1020(names=CH_NAMES_1020, sfreq: float = 200.0):
    import mne
    info = mne.create_info(list(names), sfreq, "eeg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info.set_montage("standard_1020")
    return info["chs"]


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-9:
        return x
    from scipy.signal import resample_poly
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=-1)


def apply_scale(x: np.ndarray, mode: str, ref_maxabs: float | None = None, fs: float = 200.0) -> np.ndarray:
    """x [B, C, T] in µV -> the model's input units."""
    x = np.asarray(x, dtype=np.float64)
    if mode == "uv":
        return x
    if mode == "uv100":
        return x / 100.0
    if mode == "mv":
        return x / 1000.0
    if mode == "clip500_uv100":
        return np.clip(x, -500, 500) / 100.0
    if mode == "bank_maxabs":                      # dn3-style dataset-level scaling to ~[-1, 1]
        return x / float(ref_maxabs)
    if mode == "p95":                              # BIOT: per-channel 95th percentile of |x|
        return x / (np.quantile(np.abs(x), 0.95, axis=-1, keepdims=True) + 1e-8)
    if mode in ("zscore", "zclip15"):
        z = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
        return np.clip(z, -15, 15) if mode == "zclip15" else z
    raise ValueError(mode)


# ---------------------------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------------------------
def pick_device(pref: str | None = None) -> str:
    import torch
    if pref:
        return pref
    return "mps" if torch.backends.mps.is_available() else "cpu"


class FMEncoder:
    """A frozen EEG foundation model (or its random-init twin) as an eta Encoder."""

    readouts = ("mean",)

    def __init__(self, name: str, pretrained: bool = True, seed: int = 0, win_s: float = 10.0,
                 fs_in: float = 200.0, device: str | None = None, scale: str | None = None,
                 ref_maxabs: float | None = None):
        import torch
        import braindecode.models as bm
        self.spec = ROSTER[name]
        # every load is seeded; EEGPT encodes the montage directly (no randomly initialised channel
        # adapter); BENDR is read from its trained conv encoder (4-chunk mean), not from the untrained
        # start-token slot.
        self.name = f"{name}{'' if pretrained else f'_ri{seed}'}{'' if scale is None else f'_{scale}'}"
        self.pretrained, self.seed, self.fs_in = pretrained, seed, fs_in
        self.scale = scale or self.spec.scale
        self.ref_maxabs = ref_maxabs
        self.device = pick_device(device)
        self.chunk_s = self.spec.chunk_s or win_s
        n_times = int(round((self.spec.build_s or self.chunk_s) * self.spec.fs))
        Cls = getattr(bm, self.spec.cls)
        kw = dict(chs_info=chs_info_1020(sfreq=self.spec.fs), n_times=n_times, sfreq=self.spec.fs,
                  **self.spec.kwargs)
        if self.spec.strategy != "native":
            kw["channel_strategy"] = self.spec.strategy
        if self.spec.filename:
            kw["filename"] = self.spec.filename
        torch.manual_seed(0)
        np.random.seed(0)
        if self.spec.cls == "EEGPT":
            kw["chan_proj_type"] = "none"
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            model = Cls.from_pretrained(self.spec.repo, **kw)
        self.load_warnings = [str(w.message)[:300] for w in wlist]
        prov = model.__dict__.get("_pretrained_provenance", {})
        loaded = prov.get("loaded") or set()
        body = [n for n, _ in model.named_parameters() if not n.startswith("final_layer.")]
        self.frac_loaded = float(np.mean([n in loaded for n in body])) if body else float("nan")
        self.commit = prov.get("commit")
        if not pretrained:                         # same architecture/config, fresh seeded init
            torch.manual_seed(seed)
            np.random.seed(seed)
            cfg = model.get_config()
            model = Cls.from_config(cfg) if hasattr(Cls, "from_config") else Cls(**cfg)
        self.model = model.to(self.device).eval()
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))

    def _forward(self, xb: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            t = torch.as_tensor(xb, dtype=torch.float32, device=self.device)
            kw = {"ch_names": [c.upper() for c in CH_NAMES_1020]} if self.spec.fwd_ch_names else {}
            if self.spec.cls == "BENDR":
                return self._bendr_enc4(t)
            out = self.model(t, return_features=True, **kw)
            if isinstance(out, dict):
                z = out.get("embedding")
                if z is None:
                    f = out["features"]
                    z = f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)
            else:
                z = out
            d_tok = getattr(self.model, "embed_dim", None)
            if z.ndim == 2 and isinstance(d_tok, int) and z.shape[1] > 16 * d_tok and z.shape[1] % d_tok == 0:
                z = z.reshape(z.shape[0], -1, d_tok).mean(1)       # flattened tokens -> mean pool
            return z.float().cpu().numpy()

    def _bendr_enc4(self, t):
        import torch
        for lay in ("channel_layer", "channel_tokenizer"):      # 19 -> BENDR's 20 channels
            if getattr(self.model, lay, None) is not None:
                y = getattr(self.model, lay)(t)
                t = y[0] if isinstance(y, tuple) else y
        enc = self.model.encoder(t)
        z = torch.cat([c.mean(2) for c in torch.tensor_split(enc, 4, dim=2)], 1)
        return z.float().cpu().numpy()

    def encode(self, x: np.ndarray, ch_names, fs: float) -> dict[str, np.ndarray]:
        x = apply_scale(np.asarray(x), self.scale, self.ref_maxabs, fs)
        x = resample(x, fs, self.spec.fs)
        L = int(round(self.chunk_s * self.spec.fs))
        n_chunks = max(1, x.shape[-1] // L)
        zs = [self._forward(x[..., k * L:(k + 1) * L]) for k in range(n_chunks)]
        return {"mean": np.mean(zs, axis=0)}
