"""Write the wide-band window cache used to pretrain the three-branch encoder.

It differs from the streaming loader in three ways: a passband of 0.3-95 Hz, filters applied to spans of up to six
minutes so that slow shifts inside a window survive, and one stored covariance per recording for the alignment step.
Input is the private index of build_multisite_index.py. The cache keeps running numbers in place of paths and
identifiers. Recordings, index and cache must stay on authorized storage.

usage: python scripts/build_wide_cache.py INDEX.json CACHE [--windows 280000] [--workers 18]
"""
import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chiku.streaming import _fast_artefact_flags

FS, WINDOW, SITES = 200, 2000, 19
SHARE = {"clinical_in": 0.42, "tuh": 0.40, "openneuro": 0.18}
UNIT = {"mv": 1e3, "v": 1e6}


def read_span(r, start, stop):
    """Microvolts [19, samples]. Sites without a channel stay at zero."""
    index = r["ch_idx"]
    if r["reader"] == "pyedflib":
        import pyedflib
        f = pyedflib.EdfReader(r["path"])
        lengths = f.getNSamples()
        stop = min(stop, min(lengths[i] for i in index if i >= 0))
        x = np.zeros((SITES, stop - start), np.float32)
        for j, c in enumerate(index):
            if c >= 0:
                x[j] = f.readSignal(c, start=start, n=stop - start) * UNIT.get(f.getPhysicalDimension(c).strip().lower(), 1.0)
        f.close()
        return x
    import mne
    mne.set_log_level("ERROR")
    reader = mne.io.read_raw_eeglab if r["reader"] == "mne_set" else mne.io.read_raw_edf
    f = reader(r["path"], preload=False)
    stop = min(stop, f.n_times)
    used = sorted({i for i in index if i >= 0})
    data = dict(zip(used, f.get_data(picks=np.array(used), start=start, stop=stop) * 1e6))
    x = np.zeros((SITES, stop - start), np.float32)
    for j, i in enumerate(index):
        if i >= 0:
            x[j] = data[i]
    return x


def windows(job):
    """Clean ten-second windows from one random span of a recording, its channel mask and its mean covariance."""
    number, r, seed, quota = job
    rng = np.random.default_rng(seed)
    try:
        fs, mask = float(r["fs"]), np.asarray(r["mask"], bool)
        blocks = min(int(r["n_blocks"]), 36)
        first = r["start_s"] + 10 * int(rng.integers(0, int(r["n_blocks"]) - blocks + 1))
        start = max(0, int((first - 4) * fs))                          # four seconds of padding for the filters
        x = np.nan_to_num(read_span(r, start, int((first + 10 * blocks + 4) * fs)))
        if x.shape[1] < 30 * fs:
            return number, "short"
        x = sosfiltfilt(butter(2, 0.3, "high", fs=fs, output="sos"), x)
        x = sosfiltfilt(butter(4, min(95.0, 0.45 * fs), "low", fs=fs, output="sos"), x)
        mains = float(r["notch"])
        if fs > 2 * mains + 5:
            x = filtfilt(*iirnotch(mains, 30.0, fs), x)
        ratio = Fraction(FS, int(round(fs))).limit_denominator(1000)
        if ratio != 1:
            x = resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)
        x = x[:, int(round((first - start / fs) * FS)):]
        n = x.shape[1] // WINDOW
        b = x[:, : n * WINDOW].reshape(SITES, n, WINDOW).transpose(1, 0, 2).astype(np.float32)
        rms = np.sqrt((b**2).mean(-1))[:, mask]
        b = b[((rms > 0.5) & (rms < 250)).all(1)]
        if len(b) >= 3:
            b = b[~_fast_artefact_flags(b, mask)]
        if len(b) < 3:
            return number, "rejected"
        if len(b) > quota:
            b = b[np.sort(rng.choice(len(b), quota, replace=False))]
        z = b.astype(np.float64)
        return number, (np.clip(b, -3000, 3000).astype(np.float16), mask, (np.einsum("nct,ndt->cd", z, z) / (len(b) * WINDOW)).astype(np.float32))
    except Exception as error:                                         # one unreadable file must not end the build
        return number, type(error).__name__


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("cache", type=Path)
    ap.add_argument("--windows", type=int, default=280000)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    a.cache.mkdir(parents=True)                                        # refuses to overwrite a cache
    recordings, rng, jobs = json.loads(Path(a.index).read_text())["recs"], np.random.default_rng(0), []
    for source, share in SHARE.items():                                # no source or long recording should dominate
        rs = [r for r in recordings if r["site"] == source]
        if not rs:
            print("no recordings from", source)
            continue
        visits = max(1, min(8, int(np.ceil(a.windows * share / (24 * len(rs))))))
        quota = int(min(24, max(4, np.ceil(a.windows * share / (len(rs) * visits * 0.75)))))
        jobs += [(r, int(rng.integers(2**31)), quota) for r in rs for _ in range(visits)]
    rng.shuffle(jobs)
    X = np.lib.format.open_memmap(a.cache / "X.npy", "w+", np.float16, (a.windows, SITES, WINDOW))
    n, record, cov, masks, source, split, person, people, failed = 0, [], [], [], [], [], [], {}, Counter()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=400) as pool:
        for number, result in pool.imap_unordered(windows, [(i, *j) for i, j in enumerate(jobs)]):
            if isinstance(result, str):
                failed[result] += 1
                continue
            r, (b, mask, c) = jobs[number][0], result
            b = b[: a.windows - n]
            X[n:n + len(b)] = b
            record += [len(cov)] * len(b)
            n += len(b)
            cov.append(c)
            masks.append(mask)
            source.append(r["site"])
            split.append(r["split"])
            person.append(people.setdefault(r["pid"], len(people)))
            if n >= a.windows:
                pool.terminate()
                break
    np.savez(a.cache / "meta.npz", n=n, rec=np.array(record, np.int32), cov=np.stack(cov), mask=np.stack(masks),
             site=np.array(source), pid=np.array(person), split=np.array(split))
    print(n, "windows from", len(cov), "recordings of", len(people), "people; skipped", dict(failed))


if __name__ == "__main__":
    main()
