# Chiku

Code and results for **Beyond Scaling: How Architecture, Training Dynamics, and Readout Shape EEG Foundation Models**

Jeet Bandhu Lahiri (IIT Mandi), Durga Sankari S, Sandeep Singh and Siddharth Panwar (Mannas AI)

Chiku is a family of compact encoders for EEG. Its design comes from a controlled study of prediction targets, architectures, scale, optimizers, training schedules and readouts, which asked how three kinds of information survive to the final classifier: the state of the brain, brief events, and where on the scalp something happens.

| Model | Parameters | What to expect |
| --- | --- | --- |
| Chiku-L | 23.7M | With the same readout for every encoder, scored higher than AXON, PRATIBHA-2 and UBM base on abnormality, seizures in TUSZ and sleep staging, with about a quarter of their parameters |
| Chiku-S, distilled | 2.5M | Matches Chiku-L on the average of ten tasks |
| Chiku-t2, distilled | 122K | Keeps most of the average and encodes ten seconds of EEG in about 3 ms on an Apple Silicon processor. Weaker on slowing |

The larger encoders were stronger on motor imagery and evoked responses. This repository holds the encoders, the training and evaluation code, and the aggregate result of every run.

## What we recommend

| Decision | Recommendation |
| --- | --- |
| Target | Predict band power for state and the waveform for events. Predict both when tasks are mixed, with a learned error variance. |
| Mask | Hide whole seconds at every site when the target is band power. |
| Optimizer and budget | Use Muon. Train for longer before making the model larger, and compare runs at the end of their schedules. |
| Small models | Distill them from a large teacher. |
| Readout | Keep scalp sites, and keep time for evoked responses and movement. |
| Evaluation | Give every encoder the same readout, and include simple signal features as a baseline. |

The article gives the evidence, the size of each effect and its limits.

## Start here

Use Python 3.12. The first command needs only the standard library.

```bash
make check                      # inventory, matched contrasts and stored summaries
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make analysis                   # rebuild the tables and figures of the article and supplement
make smoke                      # run the encoders on synthetic EEG and test the masks
```

To embed EEG with a local checkpoint, use `python scripts/demo.py --checkpoint /path/to/embed.pt`.

## Find an experiment

| Question | Start here |
| --- | --- |
| How does Chiku encode EEG? | [Backbone and targets](chiku/modular.py), [readouts](chiku/embed.py) |
| What is the three-branch encoder? | [Model](chiku/branches.py), [training](scripts/train_branches.py), [settings](study/stage3.json) |
| Which settings did each run use? | [Study manifests](study), [launcher](scripts/run_job.py) |
| How large is the effect of one design choice? | [Paired comparisons](analysis/atlas.py) |
| Does validation loss predict transfer? | [Trajectories](analysis/trajectories.py), [matched comparisons](analysis/alignment.py) |
| How do encoders compare on equal terms? | [Signal features, views and folds](scripts/equal_terms.py), [common readouts](scripts/common_readout.py) |
| How were the scores obtained? | [Reproduction guide](REPRODUCING.md), [aggregate results](analysis/inputs) |

## Data and weights

Training and evaluation need recordings that you must obtain from their custodians. The repository contains no recordings, participant identifiers, individual predictions or weights. Part of the multi-site archive is restricted hospital data and cannot be shared. The encoders trained on public TUH data can be rebuilt from the manifests.

The companion EEG-ness implementation is covered by its [MIT license](eegness/LICENSE). See [citation metadata](CITATION.cff) for attribution.
