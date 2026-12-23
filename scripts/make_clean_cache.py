"""Exclude evaluation participants from the public pretraining pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="work/cache")
    ap.add_argument("--dst", default="work/cache_clean")
    ap.add_argument("--bench", default="work/cache/bench")
    a = ap.parse_args()

    os.makedirs(a.dst, exist_ok=True)
    meta = json.load(open(os.path.join(a.src, "pre_index.json")))
    cur = np.load(os.path.join(a.src, "curate.npz"), allow_pickle=False)

    # Collect ALL held-out patient IDs across TUAB-eval, TUSZ-dev/eval, and ALL TUSL patients
    tuab_m = np.load(os.path.join(a.src, "tuab_meta.npz"), allow_pickle=False)
    tusz_m = np.load(os.path.join(a.src, "tusz_meta.npz"), allow_pickle=False)
    tusl_z = np.load(os.path.join(a.bench, "tusl.npz"), allow_pickle=False)

    tuab_eval = set(tuab_m["pid"][tuab_m["split"].astype(str) != "train"].astype(str))
    tusz_eval = set(tusz_m["pid"][tusz_m["split"].astype(str) != "train"].astype(str))
    tusl_all = set(tusl_z["pid"].astype(str))
    excluded = tuab_eval | tusz_eval | tusl_all

    recs_old = meta["recs"]
    assert len(cur["paths"]) == len(recs_old), "curate.npz / pre_index.json length mismatch"

    keep_rec_idx = []
    block_slices = []
    for i, r in enumerate(recs_old):
        assert str(cur["paths"][i]) == r["path"]
        if r["pid"] in excluded or r.get("src") == "tusl":
            continue
        keep_rec_idx.append(i)
        s0, nb = int(cur["first"][i]), int(cur["nb"][i])
        block_slices.append((s0, s0 + nb))

    recs_new = [recs_old[i] for i in keep_rec_idx]
    kept_pids = {r["pid"] for r in recs_new}

    # Hard zero-overlap assertions
    assert len(kept_pids & tuab_eval) == 0, "TUAB-eval leak!"
    assert len(kept_pids & tusz_eval) == 0, "TUSZ-dev/eval leak!"
    assert len(kept_pids & tusl_all) == 0, "TUSL leak!"
    assert all(r.get("src") != "tusl" for r in recs_new), "TUSL src remained!"

    # Rebuild curate.npz arrays cleanly for the kept recordings
    new_cur = {}
    n_blocks_old = len(cur["good"])
    n_recs_old = len(recs_old)
    idx_arr = np.array(keep_rec_idx, dtype=np.int64)
    blk_idx = np.concatenate([np.arange(a0, b0, dtype=np.int64) for a0, b0 in block_slices])

    nb_new = cur["nb"][idx_arr]
    first_new = np.concatenate([[0], np.cumsum(nb_new)[:-1]]).astype(cur["first"].dtype)

    for k in cur.files:
        arr = cur[k]
        if k == "first":
            new_cur[k] = first_new
        elif k == "nb":
            new_cur[k] = nb_new
        elif arr.ndim > 0 and arr.shape[0] == n_recs_old:
            new_cur[k] = arr[idx_arr]
        elif arr.ndim > 0 and arr.shape[0] == n_blocks_old:
            new_cur[k] = arr[blk_idx]
        else:
            new_cur[k] = arr

    assert int(new_cur["nb"].sum()) == len(new_cur["good"])
    assert np.array_equal(new_cur["first"], np.cumsum(new_cur["nb"]) - new_cur["nb"])

    # Save filtered pre_index.json and curate.npz
    meta_new = dict(meta)
    meta_new["recs"] = recs_new
    meta_new["heldout_pids"] = sorted(set(meta.get("heldout_pids", [])) | excluded)
    meta_new["excluded_tusl_pids"] = sorted(tusl_all)

    pre_idx_path = os.path.join(a.dst, "pre_index.json")
    cur_path = os.path.join(a.dst, "curate.npz")
    json.dump(meta_new, open(pre_idx_path, "w"))
    np.savez(cur_path, **new_cur)

    # Symlink immutable raw memmap and downstream caches
    for fname in ("pre.f16", "tuab_X.npy", "tuab_meta.npz", "tusz_X.npy", "tusz_meta.npz", "bench"):
        src_p = os.path.join(a.src, fname)
        dst_p = os.path.join(a.dst, fname)
        if os.path.exists(src_p) and not os.path.lexists(dst_p):
            os.symlink(os.path.abspath(src_p), dst_p)

    # Compute clean statistics and write manifest
    good_tot = int(new_cur["good"].sum())
    clean_tot = int((new_cur["good"] & ~new_cur["art"]).sum())
    manifest = {
        "version": "v2_clean_no_tusl",
        "source_cache": a.src,
        "recs_before": n_recs_old,
        "recs_after": len(recs_new),
        "recs_removed": n_recs_old - len(recs_new),
        "patients_before": len({r["pid"] for r in recs_old}),
        "patients_after": len(kept_pids),
        "tusl_patients_excluded": len(tusl_all),
        "tuab_eval_patients_excluded": len(tuab_eval),
        "tusz_deveval_patients_excluded": len(tusz_eval),
        "overlap_tuab_eval": len(kept_pids & tuab_eval),
        "overlap_tusz_deveval": len(kept_pids & tusz_eval),
        "overlap_tusl_all": len(kept_pids & tusl_all),
        "good_blocks": good_tot,
        "good_hours": round(good_tot * 10.0 / 3600.0, 2),
        "clean_blocks": clean_tot,
        "clean_hours": round(clean_tot * 10.0 / 3600.0, 2),
        "pre_index_sha256": sha256_file(pre_idx_path),
        "curate_npz_sha256": sha256_file(cur_path),
    }
    man_path = os.path.join(a.dst, "patient_manifest.json")
    json.dump(manifest, open(man_path, "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
