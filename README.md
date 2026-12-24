# Chiku

Code for the paper **Beyond Scaling: How Architecture, Training Dynamics, and Readout Shape EEG Foundation Models** by Jeet Bandhu Lahiri, Durga Sankari S, Sandeep Singh and Siddharth Panwar. The paper describes the method, the experiments and the results.

## Contents

| Folder | What the code does |
| --- | --- |
| [`chiku/`](chiku) | The encoders, the scalp projection, the training loop and the readouts |
| [`scripts/`](scripts) | Data preparation, training and evaluation programs |
| [`study/`](study) | Named training runs and their settings |
| [`analysis/`](analysis) | Aggregate results, and the code that builds the tables and figures from them |
| [`eegness/`](eegness) | The EEG-ness scorer |

## Properties

- **Input:** ten-second EEG windows in microvolts at 200 Hz, shaped `[batch, channels, 2000]`.
- **Channels:** 19 sites of the 10-20 system by default. Other referential or bipolar montages are projected onto these sites with `FieldOperator`.
- **Output:** one vector for each site and each 250-ms patch, shaped `[batch, 19, 40, width]`. `embed_blocks` returns averages and maxima over the scalp or at each site.
- **Masking:** with `strict_mask=True`, samples hidden during pretraining cannot affect the visible input. `make smoke` tests this.
- **Configuration:** the size, backbone, target, mask, loss and optimizer are options of one training program.

| Size | Width | Layers | Encoder parameters |
| --- | --- | --- | --- |
| `t2` | 48 | 3 | 122,448 |
| `s` | 160 | 6 | 2,506,240 |
| `m` | 256 | 8 | 8,476,160 |
| `l` | 384 | 10 | 23,738,880 |

## Install and check

Use Python 3.12.

```bash
git clone https://github.com/jeetblahiri/chiku.git
cd chiku
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

make check       # recompute the main statistics from the stored results
make smoke       # run the encoders on synthetic EEG
make analysis    # rebuild the tables and figures
```

These commands need no recordings and no GPU.

## Use an encoder

```python
import torch
from chiku.models import build
from chiku.physics import FieldOperator

model = build("mod", "s", backbone="cc", objective="dual_nll", target="raw",
              masking="block", strict_mask=True).eval()

x = torch.randn(2, 19, 2000)                  # two windows at the 19 standard sites
tokens = model.embed_tokens(x)                # [2, 19, 40, 160]
features = model.embed_blocks(x)["sites"]     # [2, 3040], one average per site

montage = FieldOperator(["Fp1-F7", "F7-T3", "T3-T5", "T5-O1"])
tokens = model.embed_tokens(torch.randn(2, 4, 2000), op=montage)
```

This model has random weights. To embed EEG with a checkpoint of your own, start from [`scripts/demo.py`](scripts/demo.py):

```bash
python scripts/demo.py --checkpoint /path/to/embed.pt
```

## Run the experiments

Training and evaluation need the datasets, a GPU and the packages in `requirements-experiments.txt`. After preparing the data as described in [REPRODUCING.md](REPRODUCING.md), launch a run by its name in the `study/jobs_v2_*.txt` files:

```bash
python scripts/run_job.py v2_tuh_dual_m_muon_w800k_r0 --dry-run    # print the full command
python scripts/run_job.py v2_tuh_dual_m_muon_w800k_r0              # train
```

| Task | Program |
| --- | --- |
| Prepare the TUH recordings | [`scripts/prep_tuh.py`](scripts/prep_tuh.py) |
| Prepare the other evaluation datasets | [`scripts/prep_benchmarks.py`](scripts/prep_benchmarks.py), [`scripts/prep_biomed_v2.py`](scripts/prep_biomed_v2.py) |
| Train an encoder | [`scripts/run_job.py`](scripts/run_job.py), [`chiku/train.py`](chiku/train.py) |
| Train the three-branch encoder | [`scripts/train_branches.py`](scripts/train_branches.py) |
| Evaluate a checkpoint on the ten tasks | [`scripts/eval_benchmarks.py`](scripts/eval_benchmarks.py) |
| Evaluate published encoders | [`scripts/eval_external_readouts_v2.py`](scripts/eval_external_readouts_v2.py) |
| Compare encoders with the same readout and folds | [`scripts/equal_terms.py`](scripts/equal_terms.py), [`scripts/common_readout.py`](scripts/common_readout.py) |
| Compute EEG-ness | [`scripts/score_eta.py`](scripts/score_eta.py) |

## Data and weights

The repository contains no recordings, participant identifiers or weights. The public datasets are available from their providers. The hospital recordings are restricted and cannot be shared.

## Citation and license

Citation details are in [CITATION.cff](CITATION.cff). The code in `eegness/` has its own [MIT license](eegness/LICENSE).
