"""Local NeuralBench adapter. Data directories are preserved."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from chiku.models import SCALE, soft  # noqa: E402
from chiku.physics import CH19, FieldOperator, _SPHERE_CENTRE, degrees, position, real_sph, whiten_ar  # noqa: E402
from chiku.train import build  # noqa: E402


CHIKU_NB_OVERRIDES = {
    "data.neuro.frequency": 200.0,
    "data.neuro.filter": [0.5, 45.0],
    "data.neuro.notch_filter": [50.0, 60.0],
    "data.neuro.baseline": None,
    "data.neuro.scaler": None,
    "data.neuro.scale_factor": 1.0e6,   # Volts -> microvolts (exact Chiku pretraining scale)
    "data.neuro.clamp": 3000.0,
    "trainer_config.precision": "bf16-mixed",
}


class ChikuNeuralBenchModel(nn.Module):
    """NeuralBench-compatible wrapper around a pretrained Chiku Modular encoder."""

    def __init__(self, ckpt_path: str):
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch, size, kw = ck["arch"], ck["size"], ck.get("kw", {})
        self.chiku_cfg = dict(arch=arch, size=size, **kw)
        self.input_mode = kw.get("input_mode", "physics")
        base = build(arch, size, **kw)
        state = {k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}
        base.load_state_dict(state, strict=False)
        # Keep only the trainable encoder; discard pretraining prediction heads & EMA teacher
        self.enc = base.enc
        self.d = base.d
        self.max_T = 2000

        # Precompute fixed virtual-site spherical harmonic matrices (L=5, 19 canonical sites)
        L = 5
        deg = degrees(L)
        lam = (deg * (deg + 1)) ** (-1.0)
        Yfull = real_sph(L, np.stack([position(c) for c in CH19]))
        Pf = np.eye(19) - 1.0 / 19.0
        lam = lam / np.mean(np.diag(Pf @ Yfull @ np.diag(lam) @ Yfull.T @ Pf))
        self.register_buffer("lam", torch.tensor(lam, dtype=torch.float32))
        self.register_buffer("Yv", torch.tensor(Yfull, dtype=torch.float32))
        self.register_buffer("Yv_lap", torch.tensor(Yfull @ np.diag(-deg * (deg + 1)) / 6.0, dtype=torch.float32))
        self.register_buffer("sphere_centre", torch.tensor(_SPHERE_CENTRE, dtype=torch.float32))
        self._op_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _build_field_mats(
        self,
        ch_names: list[str] | tuple[str, ...] | None,
        channel_positions: torch.Tensor | None,
        valid_mask: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pot [19, C], lap [19, C]) linear projection matrices on `device`."""
        C = len(valid_mask)
        # 1. Try canonical/bipolar ch_names first (handles bipolar derivations cleanly)
        if ch_names is not None and len(ch_names) == C:
            v_idx = [i for i in range(C) if valid_mask[i]]
            key = "names:" + "|".join(f"{i}:{ch_names[i]}" for i in v_idx)
            if key in self._op_cache:
                pot_np, lap_np = self._op_cache[key]
                return torch.from_numpy(pot_np).to(device), torch.from_numpy(lap_np).to(device)
            resolved_idx, resolved_names = [], []
            for i in v_idx:
                nm = str(ch_names[i])
                try:
                    if "-" in nm:
                        a, b = nm.split("-", 1)
                        position(a)
                        position(b)
                        resolved_names.append(f"{a}-{b}")
                    else:
                        position(nm)
                        resolved_names.append(nm)
                    resolved_idx.append(i)
                except Exception:
                    pass
            if len(resolved_idx) >= max(1, int(0.5 * len(v_idx))):
                op = FieldOperator(resolved_names, sites=CH19, L=5)
                pot_full = np.zeros((19, C), dtype=np.float32)
                lap_full = np.zeros((19, C), dtype=np.float32)
                pot_full[:, resolved_idx] = op.pot.astype(np.float32)
                lap_full[:, resolved_idx] = op.lap.astype(np.float32)
                self._op_cache[key] = (pot_full, lap_full)
                return torch.from_numpy(pot_full).to(device), torch.from_numpy(lap_full).to(device)

        # 2. Fallback: arbitrary 3D channel_positions [C, 3] projected directly to unit sphere
        pos_np = channel_positions[0].detach().cpu().float().numpy()  # [C, 3]
        finite = np.isfinite(pos_np).all(axis=1)
        norms = np.linalg.norm(pos_np, axis=1)
        # Exclude NeuralBench invalid-position sentinels (0 or huge/NaN)
        use = valid_mask & finite & (norms > 1e-6) & (norms < 1e3)
        if not use.any():
            k_use = min(C, 19)
            op = FieldOperator(CH19[:k_use], sites=CH19, L=5)
            pot_full = np.zeros((19, C), dtype=np.float32)
            lap_full = np.zeros((19, C), dtype=np.float32)
            pot_full[:, :k_use] = op.pot.astype(np.float32)
            lap_full[:, :k_use] = op.lap.astype(np.float32)
            return torch.from_numpy(pot_full).to(device), torch.from_numpy(lap_full).to(device)

        p_use = pos_np[use]
        med_norm = float(np.median(np.linalg.norm(p_use, axis=1)))
        if 0.03 < med_norm < 0.25:
            p_use = p_use - _SPHERE_CENTRE[None, :]
        qkey = "pos:" + hashlib.md5(np.round(p_use, 4).tobytes() + use.tobytes()).hexdigest()
        if qkey in self._op_cache:
            pot_np, lap_np = self._op_cache[qkey]
            return torch.from_numpy(pot_np).to(device), torch.from_numpy(lap_np).to(device)

        Y = real_sph(5, p_use)
        M = (np.eye(len(p_use)) - 1.0 / len(p_use)) @ Y if len(p_use) > 1 else Y
        lam = self.lam.detach().cpu().numpy()
        Lam = np.diag(lam)
        G = M @ Lam @ M.T + 0.02 * np.eye(len(M))
        Kmat = Lam @ M.T @ np.linalg.inv(G)
        Yv = self.Yv.detach().cpu().numpy()
        Yv_lap = self.Yv_lap.detach().cpu().numpy()
        pot_full = np.zeros((19, C), dtype=np.float32)
        lap_full = np.zeros((19, C), dtype=np.float32)
        pot_full[:, use] = (Yv @ Kmat).astype(np.float32)
        lap_full[:, use] = (Yv_lap @ Kmat).astype(np.float32)
        self._op_cache[qkey] = (pot_full, lap_full)
        return torch.from_numpy(pot_full).to(device), torch.from_numpy(lap_full).to(device)

    def _encode_chunk(self, x_chunk: torch.Tensor, pot: torch.Tensor, lap: torch.Tensor) -> torch.Tensor:
        """x_chunk: [B, C, T_c] (50 <= T_c <= 2000) -> tokens [B, 19, P, d]."""
        with torch.no_grad():
            xf = x_chunk.float()
            v = torch.einsum("vc,bct->bvt", pot, xf)
            lp = torch.einsum("vc,bct->bvt", lap, xf)
            w = whiten_ar(v, vis=None, strict=True)
            inp = torch.stack([soft(v / SCALE), soft(lp / SCALE), soft(w, 8.0)], dim=2)
        return self.enc(inp)  # [B, 19, P, d]

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        ch_names: list[str] | tuple[str, ...] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        B, C, T = x.shape
        x = torch.nan_to_num(x, nan=0.0, posinf=3000.0, neginf=-3000.0)
        with torch.no_grad():
            ch_active = (x.abs().amax(dim=(0, 2)) > 1e-8).detach().cpu().numpy()
            if not ch_active.any():
                ch_active = np.ones(C, dtype=bool)
            pot, lap = self._build_field_mats(ch_names, channel_positions, ch_active, x.device)

        if T < 50:
            x = F.pad(x, (0, 50 - T))
            T = 50

        if T <= self.max_T:
            rem = T % 50
            if rem != 0:
                x = F.pad(x, (0, 50 - rem))
            h = self._encode_chunk(x, pot, lap)             # [B, 19, P, d]
            return h.reshape(B, -1, self.d)                 # [B, 19 * P, d]

        # Long windows (> 10 s, e.g., 30-s sleep epochs): chunk into non-overlapping 10-s segments
        # and concatenate along temporal patches so attentive pooling sees every transient event.
        n_chunks = math.ceil(T / self.max_T)
        pad_len = n_chunks * self.max_T - T
        if pad_len > 0:
            x = F.pad(x, (0, pad_len))
        hs = []
        for k in range(n_chunks):
            xc = x[:, :, k * self.max_T : (k + 1) * self.max_T]
            hs.append(self._encode_chunk(xc, pot, lap))     # [B, 19, 40, d]
        h = torch.cat(hs, dim=2)                            # [B, 19, 40 * n_chunks, d]
        return h.reshape(B, -1, self.d)


def _group_tasks(tasks: list[str]) -> list[list[str]]:
    """Group tasks that share a dataset (or pre-staged datasets) so each is downloaded once."""
    shared = {
        "audiovisual_stimulus": "prestaged_pair",
        "dementia_diagnosis": "prestaged_pair",
        "age": "getzmann2024",
        "sex": "getzmann2024",
        "sleep_stage": "kemp2000",
        "sleep_onset": "kemp2000",
    }
    groups: list[list[str]] = []
    seen: set[str] = set()
    for t in tasks:
        if t in seen:
            continue
        if t in shared:
            grp = [x for x in tasks if shared.get(x) == shared[t] and x not in seen]
            groups.append(grp)
            seen.update(grp)
        else:
            groups.append([t])
            seen.add(t)
    return groups


def _save(out_path: str, res: dict) -> None:
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, out_path)


def _summarize_recs(recs: list[dict]) -> str:
    if not recs:
        return "empty"
    keys = [k for k in recs[0] if k.startswith("test/") and isinstance(recs[0][k], (int, float))]
    preferred = [k for k in ["test/full/bal_acc", "test/bal_acc", "test/pearsonr", "test/f1_score_macro", "test/auroc"] if k in keys]
    if not preferred:
        preferred = keys[:3]
    parts = []
    for k in preferred[:2]:
        vals = [r[k] for r in recs if isinstance(r.get(k), (int, float))]
        if vals:
            mu = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            parts.append(f"{k}={mu:.4f}±{se:.4f}(n={len(vals)})")
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--wrappers", nargs="+", default=["lpft_no-agg_attentive", "frozen_no-agg_attentive"])
    ap.add_argument("--sweep_tasks", nargs="*", default=[], help="Tasks on which to run official capability sweeps")
    ap.add_argument("--sweep_axes", nargs="+", default=["train_qty", "snr", "channels"])
    ap.add_argument("--sweep_ckpts", nargs="*", default=[], help="Checkpoints for capability sweeps (defaults to first ckpt)")
    ap.add_argument("--sweep_wrapper", default="frozen_no-agg_attentive")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--nb_data_dir", default="work/nb_data")
    ap.add_argument("--nb_cache_dir", default="work/nb_cache")
    ap.add_argument("--nb_save_dir", default="work/nb_save")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from neuralbench import check_model, evaluate_model

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"models": {}, "sweeps": {}}
    if "models" not in res:
        # Migrate flat format cleanly if needed
        res = {"models": res, "sweeps": {}}

    # Verify check_model once on first checkpoint across all requested tasks
    m0 = ChikuNeuralBenchModel(a.ckpts[0])
    print(f"\n=== check_model on {os.path.basename(os.path.dirname(a.ckpts[0]))} across {len(a.tasks)} tasks ===", flush=True)
    df_chk = check_model(m0, "eeg", a.tasks, overrides=CHIKU_NB_OVERRIDES)
    bad = df_chk[df_chk["status"] != "ok"]
    print(f"Checked {len(df_chk)} (task, width, len) combos; failures={len(bad)}", flush=True)
    if len(bad) > 0:
        print(bad.to_string(), flush=True)
        sys.exit(1)
    del m0
    if a.check_only:
        print("CHECK_ONLY PASSED 100%!", flush=True)
        return

    sweep_task_set = set(a.sweep_tasks)
    sweep_ckpt_set = set(a.sweep_ckpts) if a.sweep_ckpts else {a.ckpts[0]}
    groups = _group_tasks(a.tasks)
    print(f"Task groups ({len(groups)}): {groups}", flush=True)

    for grp in groups:
        print(f"\n============================================================", flush=True)
        print(f"DATASET GROUP: {grp}", flush=True)
        print(f"============================================================", flush=True)
        # Check if everything in this group is already completed
        all_done = True
        for task in grp:
            for ckpt in a.ckpts:
                mname = os.path.basename(os.path.dirname(ckpt))
                for wr in a.wrappers:
                    entry = res["models"].get(mname, {}).get(wr, {}).get(task)
                    if not entry or "error" in entry or len(entry.get("records", [])) < 3:
                        all_done = False
                if task in sweep_task_set and ckpt in sweep_ckpt_set:
                    for ax in a.sweep_axes:
                        sentry = res["sweeps"].get(mname, {}).get(a.sweep_wrapper, {}).get(task, {}).get(ax)
                        if not sentry or "error" in sentry or not sentry.get("records"):
                            all_done = False
        if all_done:
            print(f"  [GROUP ALREADY 100% DONE] {grp}", flush=True)
            continue

        # Track whether this dataset group is already downloaded & cache-warmed on disk
        # (eliminates repeated 4-minute MOABB/NEMAR HTTP checks across models & sweeps!)
        grp_ready = any(
            (res["models"].get(os.path.basename(os.path.dirname(c)), {}).get(w, {}).get(t) or {}).get("records")
            for t in grp for c in a.ckpts for w in a.wrappers
        ) and os.path.isdir(a.nb_data_dir) and bool(os.listdir(a.nb_data_dir))
        if grp_ready:
            print(f"  [FAST REUSE] Dataset already downloaded & prepared on disk for {grp}", flush=True)

        # 1. Core 3-seed benchmark evaluations (official NeuralBench grid seeds [33, 34, 35])
        for task in grp:
            for ci, ckpt in enumerate(a.ckpts):
                mname = os.path.basename(os.path.dirname(ckpt))
                res["models"].setdefault(mname, {})
                for wr in a.wrappers:
                    res["models"][mname].setdefault(wr, {})
                    prev = res["models"][mname][wr].get(task)
                    if prev and "error" not in prev and len(prev.get("records", [])) >= 3:
                        seeds_seen = {r.get("seed") for r in prev["records"]}
                        if len(seeds_seen) >= 3:
                            print(f"  [skip done 3-seed] {mname} | {wr} | {task}", flush=True)
                            continue
                    t0 = time.time()
                    need_dl = not grp_ready
                    print(f"\n>>> [BENCH 3-SEED] {mname} | {wr} | {task} (dl={need_dl})", flush=True)
                    try:
                        model = ChikuNeuralBenchModel(ckpt)
                        df = evaluate_model(
                            model,
                            device="eeg",
                            task=task,
                            name=mname,
                            overrides=dict(CHIKU_NB_OVERRIDES),
                            downstream_wrapper=wr,
                            grid=True,
                            download=need_dl,
                            prepare=need_dl,
                            cluster=None,
                        )
                        recs = json.loads(df.to_json(orient="records"))
                        res["models"][mname][wr][task] = {
                            "elapsed_s": round(time.time() - t0, 1),
                            "n_seeds": len({r.get("seed") for r in recs}),
                            "records": recs,
                        }
                        grp_ready = True
                        print(f"  DONE {mname} | {wr} | {task} in {time.time()-t0:.1f}s -> {_summarize_recs(recs)}", flush=True)
                    except Exception as e:
                        res["models"][mname][wr][task] = {
                            "elapsed_s": round(time.time() - t0, 1),
                            "error": f"{type(e).__name__}: {e}",
                        }
                        print(f"  ERR {mname} | {wr} | {task}: {type(e).__name__}: {e}", flush=True)
                    finally:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    _save(a.out, res)

            # 2. Official NeuralBench Capability Robustness Sweeps (if requested for this task)
            if task in sweep_task_set:
                for ckpt in a.ckpts:
                    if ckpt not in sweep_ckpt_set:
                        continue
                    mname = os.path.basename(os.path.dirname(ckpt))
                    res["sweeps"].setdefault(mname, {}).setdefault(a.sweep_wrapper, {}).setdefault(task, {})
                    for ax in a.sweep_axes:
                        prev = res["sweeps"][mname][a.sweep_wrapper][task].get(ax)
                        if prev and "error" not in prev and prev.get("records"):
                            print(f"  [skip done sweep] {mname} | {task} | {ax}", flush=True)
                            continue
                        t0 = time.time()
                        need_dl = not grp_ready
                        print(f"\n>>> [CAPABILITY SWEEP] {mname} | {a.sweep_wrapper} | {task} | {ax} (dl={need_dl})", flush=True)
                        try:
                            model = ChikuNeuralBenchModel(ckpt)
                            df = evaluate_model(
                                model,
                                device="eeg",
                                task=task,
                                name=mname,
                                overrides=dict(CHIKU_NB_OVERRIDES),
                                downstream_wrapper=a.sweep_wrapper,
                                sweep=[ax],
                                download=need_dl,
                                prepare=need_dl,
                                cluster=None,
                            )
                            recs = json.loads(df.to_json(orient="records"))
                            res["sweeps"][mname][a.sweep_wrapper][task][ax] = {
                                "elapsed_s": round(time.time() - t0, 1),
                                "n_records": len(recs),
                                "records": recs,
                            }
                            grp_ready = True
                            print(f"  DONE SWEEP {mname} | {task} | {ax} in {time.time()-t0:.1f}s (n={len(recs)})", flush=True)
                        except Exception as e:
                            res["sweeps"][mname][a.sweep_wrapper][task][ax] = {
                                "elapsed_s": round(time.time() - t0, 1),
                                "error": f"{type(e).__name__}: {e}",
                            }
                            print(f"  ERR SWEEP {mname} | {task} | {ax}: {type(e).__name__}: {e}", flush=True)
                        finally:
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        _save(a.out, res)



if __name__ == "__main__":
    main()
