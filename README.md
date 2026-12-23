# Chiku · A Longitudinal Study of EEG Foundation Models

Jeet Bandhu Lahiri (IIT Mandi), Durga Sankari S, Sandeep Singh and Siddharth Panwar (Mannas AI)

Chiku predicts masked EEG waveforms and spectral power. This repository accompanies a study of how architecture, data supply, training duration and readout affect transfer.

## Run the analyses

Use Python 3.12. The first command needs only the standard library. It checks the run inventory, matched contrasts, task scores and stored summaries.

```bash
make check
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make analysis
make smoke
```

`make analysis` rebuilds plots, generated tables and diagnostic comparisons from aggregate data. `make smoke` runs the encoder on synthetic EEG and checks mask isolation and filter boundaries. For a local encoder, use `python scripts/demo.py --checkpoint /path/to/embed.pt`.

## Find an experiment

| Question | Start here |
| --- | --- |
| How does Chiku encode EEG? | [Backbone and targets](chiku/modular.py), [readouts](chiku/embed.py) |
| Which training settings were used? | [Study manifests](study), [launcher](scripts/run_job.py) |
| Does validation loss predict transfer? | [Trajectories](analysis/trajectories.py), [matched comparisons](analysis/alignment.py) |
| Does state sensitivity predict task scores? | [Held-out series analysis](analysis/alignment.py) |
| How do global and spatial readouts compare? | [Frozen probes](scripts/frozen_pooling.py), [aggregate comparisons](analysis/pooling.py) |
| How were scores obtained? | [Reproduction guide](REPRODUCING.md), [aggregate inputs](analysis/inputs) |

Training and evaluation require independently authorized recordings and model weights. The public repository excludes individual predictions, recordings, indices and weights. The companion EEG-ness implementation is covered by its [MIT license](eegness/LICENSE). See [citation metadata](CITATION.cff) for attribution.
