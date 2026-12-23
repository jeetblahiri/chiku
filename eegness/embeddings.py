"""Loading eta embeddings by encoder and patient half (A, B or both)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import abxbanks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eta"


@lru_cache(maxsize=None)
def meta(bank: str) -> dict:
    z = np.load(OUT / f"emb_{bank}" / "meta.npz")
    return {k: z[k] for k in z.files}


def emb(bank: str, enc: str) -> dict | None:
    f = OUT / f"emb_{bank}" / f"{enc}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files if k != "_meta"}


def encoders(bank: str = "event_A") -> list[str]:
    return sorted(p.stem for p in (OUT / f"emb_{bank}").glob("*.npz") if p.stem != "meta")


def inputs(enc: str, half: str) -> tuple[dict, dict] | None:
    """Zs, metas for abx.score: 'vig' (vepiset wake/sleep), 'rea' (EEGMMIDB eyes), 'event'."""
    halves = ["A", "B"] if half == "AB" else [half]
    Zs, Ms = {}, {}
    for kind, bank in (("vig", "state"), ("event", "event")):
        parts = [(emb(f"{bank}_{h}", enc), meta(f"{bank}_{h}")) for h in halves]
        if any(p[0] is None for p in parts):
            return None
        Zs[kind] = {k: np.concatenate([p[0][k] for p in parts], 0) for k in parts[0][0]}
        Ms[kind] = {k: np.concatenate([p[1][k] for p in parts], 0) for k in parts[0][1]}
    Z, M = emb("mmi_state", enc), meta("mmi_state")
    if Z is None:
        return None
    keep = set().union(*[abxbanks.mmi_halves()["AB".index(h)] for h in halves])
    mask = np.isin(M["subject"], list(keep))
    Zs["rea"] = {k: v[mask] for k, v in Z.items()}
    Ms["rea"] = {k: v[mask] for k, v in M.items()}
    return Zs, Ms


def natural(enc: str) -> tuple[np.ndarray, dict] | None:
    """vepiset natural windows (IEDBank: IED-positive and IED-negative 10-s windows),
    embedded by scripts/embed.py --ieds."""
    f = OUT / "emb_ieds" / f"{enc}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    m = np.load(OUT / "emb_ieds" / "meta.npz")
    return z["x0"], {k: m[k] for k in m.files}


def natural_mmi(enc: str):
    Z = emb("mmi_nat", enc)
    return None if Z is None else (Z["x0"], meta("mmi_nat"))
