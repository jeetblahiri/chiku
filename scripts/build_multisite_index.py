"""Build a restricted multi-site index from local data. Keep both outputs private."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pyedflib

mne.set_log_level("ERROR")

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CH19_UP = [c.upper() for c in CH19]
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8", "FP1": "FP1", "FP2": "FP2"}

# Standard EGI HydroCel GSN 128/129 -> 10-20 canonical mapping (Luu & Ferree 2005)
EGI129_TO_1020 = {
    "E22": "FP1", "E9": "FP2", "E33": "F7", "E24": "F3", "E11": "FZ", "E124": "F4", "E122": "F8",
    "E45": "T7", "E36": "C3", "E129": "CZ", "CZ": "CZ", "E104": "C4", "E108": "T8",
    "E58": "P7", "E52": "P3", "E62": "PZ", "E92": "P4", "E96": "P8", "E70": "O1", "E83": "O2",
}

UUID_TAIL = re.compile(r"[_-]?[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}$")
TUH_ROOT = "inputs/tuh"
FMD_ROOT = "inputs/restricted"


def canon(label: str) -> str:
    n = label.strip()
    if n.upper().startswith("EEG "):
        n = n[4:]
    n = n.split("-")[0].strip().upper()
    if n in EGI129_TO_1020:
        return EGI129_TO_1020[n]
    return ALIAS.get(n, n)


def quick_fingerprint(path: str, block: int = 1 << 16) -> str:
    """Fast content fingerprint: file size + SHA-256 of first, middle, and last 64 KB."""
    size = os.path.getsize(path)
    h = hashlib.sha256()
    h.update(str(size).encode())
    with open(path, "rb", buffering=0) as fh:
        for off in sorted({0, max(0, size // 2 - block // 2), max(0, size - block)}):
            fh.seek(off)
            h.update(fh.read(block))
    return f"{size}:{h.hexdigest()[:24]}"


def anonymized_pid(site: str, subsite: str, path: str) -> str:
    """Create opaque subject ID that groups ALL recordings of the same patient together without leaking PHI."""
    stem = Path(path).stem
    if site == "tuh":
        # Standard TUH 8-char anonymized subject ID (groups across tuab/tusz/tuep/tuar)
        return f"tuh:{stem[:8]}"
    if site == "openneuro":
        m = re.search(r"(sub-[^/\\]+)", path)
        sid = m.group(1) if m else stem
        return f"openneuro:{subsite}_{sid}"
    if subsite in ("max", "max_nl"):
        m = re.search(r"PATIENT\s*(\d+)", stem, re.I)
        ident = m.group(1) if m else re.sub(r"\W+", "", stem).upper()
        site_grp = "max"
    elif subsite in ("ihbas_new", "ihbas_old", "ihbas_icmr", "ihbas_nl", "mim_ihbas"):
        ident = UUID_TAIL.sub("", stem)
        ident = re.sub(r"^[~\s]+", "", ident)
        ident = re.sub(r"\W+", "", ident).upper()
        site_grp = subsite if subsite != "ihbas_nl" else "ihbas"
    else:
        ident = re.sub(r"\W+", "", stem).upper()
        site_grp = subsite
    digest = hashlib.sha256(f"chiku_v2_salt:{site_grp}:{ident}".encode()).hexdigest()[:16]
    return f"{site_grp}:{digest}"


def _probe_file(args):
    site, subsite, notch_hz, path = args
    ext = Path(path).suffix.lower()
    if not os.path.exists(path) or os.path.getsize(path) < 4096:
        return None
    fp = quick_fingerprint(path)
    dur, fs, ch_map, reader = 0.0, 0.0, {}, ""

    if ext == ".edf":
        # Try fast pyedflib first, fall back to MNE for hospital EDFs with quirky header strings
        try:
            r = pyedflib.EdfReader(path)
            dur = float(r.file_duration)
            labs = r.getSignalLabels()
            fss = r.getSampleFrequencies()
            r.close()
            hits = {}
            for i, lab in enumerate(labs):
                c = canon(lab)
                if c in CH19_UP and c not in hits:
                    hits[c] = (i, float(fss[i]))
            if hits:
                fs = max({v[1] for v in hits.values()}, key=lambda f: sum(v[1] == f for v in hits.values()))
                ch_map = {c: idx for c, (idx, f) in hits.items() if abs(f - fs) < 1e-3}
                reader = "pyedflib"
        except Exception:
            pass
        if len(ch_map) < 16 or dur < 60.0:
            try:
                raw = mne.io.read_raw_edf(path, preload=False)
                fs = float(raw.info["sfreq"])
                dur = float(raw.n_times) / fs
                ch_map = {}
                for i, lab in enumerate(raw.ch_names):
                    c = canon(lab)
                    if c in CH19_UP and c not in ch_map:
                        ch_map[c] = i
                raw.close()
                reader = "mne_edf"
            except Exception:
                return None
    elif ext == ".set":
        try:
            raw = mne.io.read_raw_eeglab(path, preload=False)
            fs = float(raw.info["sfreq"])
            dur = float(raw.n_times) / fs
            ch_map = {}
            for i, lab in enumerate(raw.ch_names):
                c = canon(lab)
                if c in CH19_UP and c not in ch_map:
                    ch_map[c] = i
            raw.close()
            reader = "mne_set"
        except Exception:
            return None
    else:
        return None

    if len(ch_map) < 16 or dur < 60.0 or fs < 100.0:
        return None

    ch_idx = [ch_map.get(c, -1) for c in CH19_UP]
    mask = [i >= 0 for i in ch_idx]
    # Skip first 30 s on long clinical recordings (> 120 s) to avoid setup artefacts, keep all valid 10-s blocks
    start_s = 30.0 if dur >= 120.0 else 0.0
    usable_s = max(0.0, dur - start_s - 3.0)
    n_blocks = int(usable_s // 10.0)
    if n_blocks < 3:
        return None
    return {
        "site": site,
        "subsite": subsite,
        "path": path,
        "reader": reader,
        "fp": fp,
        "pid": anonymized_pid(site, subsite, path),
        "tuh_stem": Path(path).stem if site == "tuh" else "",
        "fs": fs,
        "notch": notch_hz,
        "dur": round(dur, 2),
        "start_s": start_s,
        "n_blocks": n_blocks,
        "ch_idx": ch_idx,
        "mask": mask,
    }


def collect_candidates(cache_dir: str, bench_dir: str):
    # Held-out TUH patient IDs (TUAB-eval + TUSZ-dev/eval + ALL 38 TUSL patients)
    tuab_m = np.load(os.path.join(cache_dir, "tuab_meta.npz"), allow_pickle=False)
    tusz_m = np.load(os.path.join(cache_dir, "tusz_meta.npz"), allow_pickle=False)
    tusl_z = np.load(os.path.join(bench_dir, "tusl.npz"), allow_pickle=False)
    tuab_eval = set(tuab_m["pid"][tuab_m["split"].astype(str) != "train"].astype(str))
    tusz_eval = set(tusz_m["pid"][tusz_m["split"].astype(str) != "train"].astype(str))
    tusl_all = set(tusl_z["pid"].astype(str))
    # Also scan raw tusl directory in case any EDF wasn't in tusl.npz
    tusl_raw = {os.path.basename(f)[:8] for f in glob.glob(f"{TUH_ROOT}/tuh_eeg_slowing/v2.0.1/**/*.edf", recursive=True)}
    heldout_tuh = tuab_eval | tusz_eval | tusl_all | tusl_raw

    cands = []
    # 1. Public TUH (UNCAPPED, strictly excluding heldout_tuh and TUEV)
    tuh_sources = [
        ("tuh", "tuab", 60.0, sorted(glob.glob(f"{TUH_ROOT}/tuh_eeg_abnormal/v3.0.1/edf/train/*/01_tcp_ar/*.edf"))),
        ("tuh", "tusz", 60.0, sorted(glob.glob(f"{TUH_ROOT}/tuh_eeg_seizure/v2.0.3/edf/train/*/*/*/*.edf"))),
        ("tuh", "tuep", 60.0, sorted(glob.glob(f"{TUH_ROOT}/tuh_eeg_epilepsy/v3.0.0/**/*.edf", recursive=True))),
        ("tuh", "tuar", 60.0, sorted(glob.glob(f"{TUH_ROOT}/tuh_eeg_artifact/v3.0.1/**/*.edf", recursive=True))),
    ]
    seen_tuh_stems = set()
    for site, sub, notch, fs in tuh_sources:
        for f in fs:
            pid = os.path.basename(f)[:8]
            stem = Path(f).stem
            if pid in heldout_tuh or stem in seen_tuh_stems:
                continue
            seen_tuh_stems.add(stem)
            cands.append((site, sub, notch, f))

    # 2. Internal Clinical Hospitals (IHBAS + Max + Medicade — India 50 Hz mains)
    # Ordered primary folders FIRST so content-fingerprint dedup prefers primary folders over copies
    clin_sources = [
        ("clinical_in", site, 50.0, os.path.join(FMD_ROOT, site))
        for site in ("max","ihbas_new","ihbas_old","ihbas_icmr","max_nl","ihbas_nl","medicade","mim_ihbas")
    ]
    for site, sub, notch, root in clin_sources:
        if not os.path.exists(root):
            continue
        fs = sorted(set(glob.glob(f"{root}/**/*.edf", recursive=True) + glob.glob(f"{root}/**/*.EDF", recursive=True)))
        for f in fs:
            cands.append((site, sub, notch, f))

    # 3. Public OpenNeuro Cognitive Scalp EEG
    on_sources = [
        ("openneuro", "ds004306", 50.0, "inputs/openneuro/ds004306", "*.set"),
        ("openneuro", "ds003766", 50.0, "inputs/openneuro/ds003766", "*.set"),
        ("openneuro", "ds003774", 50.0, "inputs/openneuro/ds003774", "*.set"),
    ]
    for site, sub, notch, root, pat in on_sources:
        if not os.path.exists(root):
            continue
        for f in sorted(glob.glob(f"{root}/**/{pat}", recursive=True)):
            cands.append((site, sub, notch, f))

    return cands, heldout_tuh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="work/cache")
    ap.add_argument("--bench", default="work/cache/bench")
    ap.add_argument("--out_private", default="work/multisite/index_private.json")
    ap.add_argument("--out_manifest", default="work/multisite/multisite_manifest.json")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()

    t0 = time.time()
    cands, heldout_tuh = collect_candidates(a.cache, a.bench)
    print(f"Scanning {len(cands)} candidate scalp EEG files across all server sources...", flush=True)

    raw_recs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, rec in enumerate(ex.map(_probe_file, cands, chunksize=24), 1):
            if rec is not None:
                raw_recs.append(rec)
            if i % 2000 == 0:
                print(f"  scanned {i}/{len(cands)} -> valid so far: {len(raw_recs)}", flush=True)

    # Strict content-fingerprint deduplication across ALL sources (catches copied files across folders!)
    seen_fp = {}
    kept = []
    dup_by_subsite = Counter()
    for r in raw_recs:
        fp = r["fp"]
        if fp in seen_fp:
            dup_by_subsite[r["subsite"]] += 1
            continue
        seen_fp[fp] = r["subsite"]
        kept.append(r)

    # Double-check ZERO TUH eval overlap
    tuh_pids_kept = {r["pid"].split(":", 1)[1] for r in kept if r["site"] == "tuh"}
    assert len(tuh_pids_kept & heldout_tuh) == 0, "FATAL: held-out TUH patient leaked!"

    # Stratified immutable subject-disjoint train/val split (3% val per subsite, fixed seed 20261216)
    rng = np.random.default_rng(20261216)
    pids_by_site = {}
    for r in kept:
        pids_by_site.setdefault(r["site"], set()).add(r["pid"])
    val_pids = set()
    for site, pset in sorted(pids_by_site.items()):
        plist = sorted(pset)
        perm = rng.permutation(plist)
        n_val = max(1, int(round(0.03 * len(plist))))
        val_pids.update(perm[:n_val].tolist())
    for r in kept:
        r["split"] = "val" if r["pid"] in val_pids else "train"

    os.makedirs(os.path.dirname(os.path.abspath(a.out_private)), exist_ok=True)
    with open(a.out_private, "w") as fh:
        json.dump({"version": "chiku_v2_multisite", "recs": kept}, fh)
    os.chmod(a.out_private, 0o600)

    # Compute anonymized public manifest (ZERO paths, ZERO raw filenames!)
    h_idx = hashlib.sha256(open(a.out_private, "rb").read()).hexdigest()
    by_sub = {}
    by_site = {}
    for r in kept:
        hrs = r["n_blocks"] * 10.0 / 3600.0
        for grp, key in ((by_sub, r["subsite"]), (by_site, r["site"])):
            s = grp.setdefault(key, {"recs": 0, "train_recs": 0, "val_recs": 0, "hours": 0.0,
                                     "train_hours": 0.0, "pids": set(), "train_pids": set()})
            s["recs"] += 1
            s["hours"] += hrs
            s["pids"].add(r["pid"])
            if r["split"] == "train":
                s["train_recs"] += 1
                s["train_hours"] += hrs
                s["train_pids"].add(r["pid"])
            else:
                s["val_recs"] += 1

    def _clean(d):
        return {k: {"recs": v["recs"], "train_recs": v["train_recs"], "val_recs": v["val_recs"],
                    "patients": len(v["pids"]), "train_patients": len(v["train_pids"]),
                    "hours": round(v["hours"], 2), "train_hours": round(v["train_hours"], 2)}
                for k, v in sorted(d.items())}

    tot_train_h = sum(r["n_blocks"] * 10.0 / 3600.0 for r in kept if r["split"] == "train")
    tot_all_h = sum(r["n_blocks"] * 10.0 / 3600.0 for r in kept)
    manifest = {
        "version": "chiku_v2_multisite_dedup",
        "elapsed_s": round(time.time() - t0, 1),
        "candidates_scanned": len(cands),
        "valid_before_dedup": len(raw_recs),
        "exact_duplicates_removed": int(sum(dup_by_subsite.values())),
        "duplicates_removed_by_subsite": dict(dup_by_subsite),
        "total_recs": len(kept),
        "total_patients": len({r["pid"] for r in kept}),
        "train_patients": len({r["pid"] for r in kept if r["split"] == "train"}),
        "val_patients": len(val_pids),
        "total_usable_hours": round(tot_all_h, 2),
        "train_usable_hours": round(tot_train_h, 2),
        "heldout_tuh_patients_excluded": len(heldout_tuh),
        "overlap_heldout_tuh": 0,
        "excluded_eval_benchmarks": [
            "TUAB-eval", "TUSZ-dev", "TUSZ-eval", "TUSL-all", "TUEV",
            "Siena", "CHB-MIT", "BCI-IV-2a", "PhysioMI/EEGMMIDB", "Sleep-EDF", "ERP-CORE", "LEMON"
        ],
        "by_site": _clean(by_site),
        "by_subsite": _clean(by_sub),
        "index_private_sha256": h_idx,
    }
    json.dump(manifest, open(a.out_manifest, "w"), indent=2)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
