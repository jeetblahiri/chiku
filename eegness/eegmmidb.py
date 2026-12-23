"""PhysioNet EEG Motor Movement/Imagery DB (Schalk et al. 2004; Goldberger et al. 2000), baseline runs
R01 (eyes open) and R02 (eyes closed): 19 standard 10-20 channels, 0.5 Hz high-pass, 60 Hz notch,
resampled 160 -> 200 Hz, common average reference, µV.
"""
from __future__ import annotations
from pathlib import Path
from . import operators as ops
from .montage import CH_NAMES_1020


FS = 200


def load_eegmmidb(subjects=range(1, 21), path=Path.home() / "mne_data"):
    """{subject: {'EO': [C, T], 'EC': [C, T]}} in µV at 200 Hz, CAR'd."""
    import mne
    from mne.datasets import eegbci
    mne.set_log_level("ERROR")
    out = {}
    for s in subjects:
        out[s] = {}
        for run, cond in ((1, "EO"), (2, "EC")):
            f = eegbci.load_data(s, [run], path=str(path), update_path=False)[0]
            raw = mne.io.read_raw_edf(f, preload=True)
            eegbci.standardize(raw)
            raw.pick(CH_NAMES_1020)
            raw.filter(0.5, None, fir_design="firwin")
            raw.notch_filter(60.0)
            raw.resample(FS)
            x = raw.get_data() * 1e6
            out[s][cond] = ops.car(x)
    return out
