# Reproducing the Chiku study

## What can be checked from this release?

Run commands from the repository root. Python 3.12 with its standard library suffices for `python analysis/reproduce.py`. This script recomputes the central statistics from the supplied aggregates. It does not train a model or regenerate patient-level evidence. The CPU checks used Python 3.12, PyTorch 2.15, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2 and MNE 1.13.2. The dependency files list installation ranges. They do not lock the original GPU environment.

| Input in `analysis/inputs/` | Unit of observation and interpretation |
| --- | --- |
| `runs.csv` | 427 run IDs, including 18 untrained controls. The FLOP target is a budget. The FLOP column gives the estimated work. Hours and IDs describe eligible pools. |
| `eta.csv` | 4,728 combinations of run, readout and diagnostic split. Each score averages state, event and location. The learned peak readout has development scores for 427 runs and test scores for 164. |
| `transfer.csv` | 12,084 run, task and readout scores in percentage points. The metric column distinguishes recording AUROC, window or trial AUROC and balanced accuracy. External rows carry an `ext_` prefix. |
| `cv_matched.csv` | Three inner folds throughout. Includes 93 follow-up scores, 18 existing scores with the same tuning rule and three for UBM base. |
| `spatial.csv` | 1,080 six-task measurements for 36 encoders at matched rank. Includes the three independent site-shuffle repetitions. |
| `bootstrap_stats_v3.json` | Patient-resampled differences for 14 contrasts on four cohorts and one nested TUSZ evaluation subset. |
| `v3_mechanisms.json` | Seed-level gradient ratios and the original, phase-randomized and time-shifted P300 conditions. |
| `neuralbench.csv` | 216 fixed task-seed rows and 180 sweep records. Balanced accuracy is a fraction. For dementia the score comes from the full evaluation field. |
| `neuralbench_external.json` | Equal-task sensitivity analysis. The primary scores use the official scores and categories in `neuralbench_meta.json`. |
| `validation.csv` | Periodic validation measurements. Only runs with at least two checks contribute trajectories. |
| `exploratory.csv` | Summaries of the 613 first-stage runs, 520 trained and 93 untrained. |
| `stage3_transfer.csv` | Third stage: cross-validated scores of every model, feature set and task, with the score of each fold. |
| `stage3_eta.csv`, `stage3_designs.csv` | EEG-ness of third-stage checkpoints, and validation scores of the single changes to the common encoder. |
| `validation_readouts.csv`, `bci_equal_readout.csv`, `raw_channels.csv` | Common readouts on validation participants, on nine held-out people for BCI-IV-2a, and raw voltage at each preprocessing step. |
| `tracking.csv` | Six paired runs tested at eight checkpoints each. |
| `local_comparators.csv` | Our NeuralBench runs of AXON and PRATIBHA-2, one row per seed. |
| `frozen/` | Aggregate probe scores, validation scores and selected regularization for the matched pooling experiments. |

The overall transfer mean weights TUAB, TUSZ, Siena, Sleep-EDF, BCI-IV-2a, PhysioMI, TUSL and the three ERP CORE tasks equally. Within each contrast, pair by seed index at fixed corpus, size, draws and other design factors. The multi-site stream can deliver different windows even with the same seed. The task average is descriptive. Calculate the sign after averaging the three paired differences, retaining the unrounded scores.

`global` uses a single mean. `global_peak` adds the global maximum. `learned_peak` is the site readout of the article: site-wise means and maxima over time plus pooled features. `chiku_peak` adds the 942 spectral features. `global_peak_analytic` excludes the site summaries. See `chiku/embed.py`. Signal scoring uses the same representation before supervised standardization, possible PCA and logistic regression.

## Preparing new runs

Install `requirements-experiments.txt` in a suitable environment for the training device. Large runs were designed for a GPU. Additional packages and authorized weights are needed for individual external models. Allocate separate directories for every new experiment. Some evaluation programs resume by result key, and others replace their outputs. Keep raw data, banks, predictions, logs and model files private.

Use the original releases under `inputs/`, preserving directory structure and labels.

| Stage | Paths relative to `inputs/` |
| --- | --- |
| TUH | `tuh/tuh_eeg_abnormal/v3.0.1`, `tuh/tuh_eeg_seizure/v2.0.3`, `tuh/tuh_eeg_slowing/v2.0.1`, `tuh/tuh_eeg_epilepsy/v3.0.0`, `tuh/tuh_eeg_artifact/v3.0.1` |
| Other downstream tasks | `bcic2a`, `siena`, `eegmmidb`, `sleep_edf/sleep-cassette`, `erpcore/osfstorage/ERP_CORE_BIDS_Raw_Files` |
| Multi-site additions | `openneuro/ds003766`, `openneuro/ds003774`, `openneuro/ds004306` and authorized hospital files under `restricted/` as specified in `scripts/build_multisite_index.py` |

Obtain access from the database custodians. Distribution of the original Indian hospital archives is restricted. The public TUH arm can be trained separately. Build it in a new workspace.

```sh
mkdir -p work/cache/bench results/bench_cache_v2 results/benchmarks_v2/preds results/eta_v2
python scripts/prep_tuh.py pretrain work/cache
python scripts/prep_tuh.py downstream work/cache
python scripts/curate_cache.py work/cache
python scripts/prep_benchmarks.py --tasks tusl
python scripts/make_clean_cache.py
```

The preparer already removes held-out IDs upstream. Intermediate file counts can differ from the historical pre-filter inventory. Compare the final manifest and cohort coverage with Section S1 of the supplement. The historical exclusion union had 382 identifiers. Check that TUAB evaluation, TUSZ development and evaluation, and all TUSL identifiers have zero overlap. The public filtered training pool had 660.50 hours across 2,307 identifiers. The W control used 899.12 hours across 2,349 identifiers under different filtering. The launcher checks the three overlap fields before running a public job. A zero overlap alone cannot detect a missing dataset.

For the restricted arm, run `python scripts/build_multisite_index.py` only with local authorization. The index contains sensitive paths. Confirm all contributing sources and counts. A missing archive changes the training population. Sampling is asynchronous, and hardware, scheduling and linear algebra libraries can affect results.

## From a manifest row to evaluation

```sh
RUN=v2_tuh_dual_m_muon_w800k_r0
python scripts/run_job.py "$RUN" --dry-run
python scripts/run_job.py "$RUN"
CKPT="results/runs_v2/$RUN/embed.pt"
python scripts/prep_benchmarks.py
python scripts/prep_biomed_v2.py
python scripts/eval_benchmarks.py "$CKPT" --bench_v2 results/bench_cache_v2 \
  --tasks tuab tusz siena sleepedf bcic2a physiomi tusl erpcore_p3 erpcore_lrp erpcore_n2pc \
  --readouts global global_peak global_analytic global_peak_analytic learned_peak chiku_peak \
  --cv --out results/benchmarks_v2/example.json --preds_dir results/benchmarks_v2/preds
```

`study/jobs_v2_*.txt` contains JSON values and flags separated by spaces. Use the launcher to preserve the JSON. `v2_ms_chiku` and `v2_tuh_dual` denote dual prediction. `v2_ms_state` and `v2_tuh_chiku` denote spectral prediction. W uses joint attention. Inspect the flags for the target, mask and supervision interval. Distillation requires the multi-site L AdamW 1.6M teacher at seed 0 before launching a student. The launcher rejects existing run directories.

The EEG-ness scorer uses `EEGNESS_DATA` (default ``/eeg_data`). Supply the companion banks under `eta_banks/` or stage VEPiSet MAT files and its index at `vepiset/MAT_Files` and `vepiset/zip_index.tsv` and arrange the EEGMMIDB resting data in the MNE EEGBCI data tree. See `eegness/vepiset.py` and `eegness/eegmmidb.py` for the precise layouts. Generate each split independently.

```sh
for split in dev test
do
  python scripts/score_eta.py "$CKPT" --split "$split" \
    --readouts global global_peak global_peak_analytic learned_peak chiku_peak \
    --out "results/eta_v2/$split.json"
done
```

## Additional experiments and checks

* `scripts/run_v3_mechanisms.py` loads the phase-screen checkpoints, TUSZ and the ERP CORE P3 bank. The phase operation applies the same random angle across channels at each frequency within a trial. The second control is a circular shift of 20 samples at 200 Hz.
* `scripts/eval_baselines_v2.py` and `scripts/eval_external_readouts_v2.py` evaluate baselines. For the latter supply `--cache work/cache --bench work/cache/bench --bench_v2 results/bench_cache_v2 --stats_ckpt "$CKPT" --out results/benchmarks_v2/external_readouts_v2.json --preds_dir results/benchmarks_v2/preds` plus the upstream model dependencies. Use the same reference statistics when repeating a comparison.
* The final small-cohort comparison uses `scripts/confirm_cv.py`. The earlier `scripts/matched_cv.py` is retained for the original analytic calibration and development checks only.
* `python analysis/check_predictions.py results/benchmarks_v2/preds` checks row alignment and cached fixed-split scores. With the complete private prediction collection and `work/cache/tusz_meta.npz`, `python scripts/run_bootstrap_v3.py` runs 10,000 paired participant resamples per comparison. Its output excludes the auxiliary five-seed t3 test because the cached scores differed from the training-run summaries. This exclusion concerns the bootstrap only. The primary collection has 1,110 prediction sets, including ten EEGNet ensembles whose predictions differ in definition from mean seed scores.
* `python scripts/eval_continuous_seizure.py --dataset siena --bank_cache work/siena.npz --ckpts "$CKPT" --out results/benchmarks_v2/continuous_siena.json` runs the retrospective seizure analysis. The reported operating points were chosen on pooled evaluation predictions.
* `scripts/run_phase_a.py --out results/benchmarks_v2/phase_a_v2_full.json` uses a separately prepared LEMON bank at `CHIKU_LEMON` with keys of the form `ID|EO` and `ID|EC`. See `scripts/downstream_local.py`. Montage, PhysioMI and hardware checks have dedicated scripts with command-line help.
* In a separate NeuralBench 0.5.0 installation with the original datasets, use the command below. Set `L`, `M`, `T3` and `TUH` to the four embedding paths identified in `analysis/inputs/neuralbench.csv`. The first checkpoint is the L model for the sweeps. For t3 P3, the full three-seed grid was rerun under NeuralBench 0.5.0 and MOABB 1.7.2. The model digest and balanced accuracies for seeds 33 and 34 matched the original records. Seed 35 completed the grid. No value was imputed.

```sh
python scripts/eval_neuralbench_chiku.py --ckpts "$L" "$M" "$T3" "$TUH" \
  --tasks audiovisual_stimulus dementia_diagnosis mental_arithmetic p3 n170 mismatch_negativity perception_imagination ssvep lrp \
  --wrappers lpft_no-agg_attentive frozen_no-agg_attentive \
  --sweep_tasks dementia_diagnosis mental_arithmetic p3 \
  --out results/benchmarks_v2/neuralbench_eeg_v2_official.json
```

## Grouped validation and spatial controls

Full experiment replication needs the models and independently obtained datasets. The final checks ran with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), NumPy 2.4.3, scikit-learn 1.8.0 and an NVIDIA H200. For the Chiku transfer experiments prepare the same inputs as above, then stage the five NPZ tasks alongside the TUAB and TUSZ arrays. For example, from the repository root in a clean workspace run

```sh
mkdir -p work/followup_cache results/followup
cp work/cache/bench/{siena,bcic2a,tusl,sleepedf,physiomi}.npz work/followup_cache/
cp work/cache/{tuab,tusz}_{X.npy,meta.npz} work/followup_cache/
python scripts/confirm_cv.py --cache work/followup_cache --out results/followup/cv
python scripts/spatial_control.py --cache work/followup_cache --out results/followup/whitened
```

The copy commands use Bash brace expansion. Both programs use `study/followup.json` and expect checkpoints under `results/runs_v2/`. With the original checkpoint files, verify the 63 inputs with `shasum -a 256 -c study/checkpoint_hashes.txt`. Newly trained weights will have different digests. Both scripts resume from per-run and per-task JSON files. Always specify fresh output folders after changing the analysis. The CV command can be divided into shards with `--shards 2 --shard 0` and `--shards 2 --shard 1`. The seed count is three per full-size family and five for each distilled family. The spectral-feature row uses the training statistics of Chiku-L, seed 0. Every internal small-cohort probe uses the same three grouped inner folds as the original external probes. The grouped scores in the supplement pool all out-of-fold predictions before averaging seeds. For TUSL, use the pooled score because participants can lack one or more classes. The additional per-person diagnostic may produce scikit-learn warnings about classes absent from individual participants. This diagnostic is excluded from the published scores.

The spatial control compares the six pairs of spectral and dual encoders, using three seed pairs per change, six tasks and five readouts per checkpoint and task. The shuffled readouts use 1101, 1102 and 1103 as permutation seeds. The shuffle is independent per window and shared across the mean and maximum for a site. Standardization, the 128-component projection and whitening are all fitted on training rows. The L2 logistic probe uses scikit-learn, the same four candidate penalties as the other probes, and an iteration check. A preliminary unwhitened test produced convergence warnings. All reported controls use the whitened procedure. The analysis is exploratory.

To rerun the completed P3 cell, configure NeuralBench in an isolated environment with the library's CACHE_DIR, SAVE_DIR and DATA_DIR pointing to new private directories. Set `NEURALBENCH_CONFIG` to the absolute path of your NeuralBench JSON configuration before starting Python. Use absolute paths inside that file. The script passes the model and task settings to NeuralBench. The storage directories come from this configuration. Use `neuralbench==0.5.0` and `moabb==1.7.2`. This run used the Kappenman2021ErpP3 study and no capability sweeps.

```sh
python scripts/eval_neuralbench_chiku.py \
  --ckpts results/runs_v2/v2_msd4_distill_t3_w400k_r0/embed.pt \
  --tasks p3 --wrappers lpft_no-agg_attentive --out results/followup/p3.json
```


## Frozen transfer and loss alignment

`make analysis` rebuilds `tables/`, `figures/` and `derived/` for the article and its supplement from the aggregate files, in under a minute. Tables whose values come from a single evaluation script are stored as typeset results in `analysis/fixed_tables/` and copied. Some descriptive cells are transcribed in `table_fields.json`.

`analysis/alignment.py` pairs short and long runs by seed, width and optimizer, and holds out each of five experiment series to predict task scores. Its input comprises 87 configurations with full task coverage. The spectral budget probes form a separate evaluation. Each uses a completed encoder from an independent schedule. The training loop removes its recovery state at completion.

For new probes, prepare authorized weights and banks outside Git. Set DEVICE to mps, cuda or cpu. For the external models, install the experiment requirements and obtain the corresponding Braindecode checkpoints. These Bash commands recreate the comparisons.

```bash
DEVICE=mps
BASE=(--device "$DEVICE" --cache work/cache/bench --runs results/runs_v2 --out work/frozen)
python scripts/frozen_pooling.py "${BASE[@]}" --task bcic2a cbramod v2_ms_{chiku_s,chiku_m,chiku_l,W_m}_muon_w1600k_r{0,1,2}
python scripts/frozen_pooling.py "${BASE[@]}" --task bcic2a --batch 16 pratibha2 axon
python scripts/frozen_pooling.py "${BASE[@]}" --task tusl v2_msf_state_s_c{0.25,1,4}_r{0,1,2}
python scripts/frozen_pooling.py "${BASE[@]}" --task bcic2a --batch 48 v2_msf_state_s_c{0.25,1,4}_r{0,1,2}
python scripts/frozen_pooling.py --device "$DEVICE" --cache results/bench_cache_v2 --runs results/runs_v2 --out work/frozen --task erpcore_p3 --batch 48 v2_ms_chiku_{s,m,l}_muon_w1600k_r{0,1,2}
python analysis/pooling.py --input work/frozen
```

The script skips existing scores. Use a new directory to change settings. Training folds fit scaling, PCA and class-balanced logistic regression. Numerical backends can affect PCA, so retain hardware and library information alongside regenerated scores.

## Third stage

None of these experiments used the test participants of any task.

**Changes to the common encoder.** `study/stage3.json` lists the options of every run in the screen, with the command that launches them.

**Three-branch encoder.** The model is in `chiku/branches.py`. Build the wide-band cache from the restricted index, then train with one of the ten settings in `study/stage3.json`:

```sh
python scripts/build_wide_cache.py work/multisite/index_private.json work/wide
python scripts/train_branches.py work/wide results/branches/a4 '{"samples": 1600000, "d": 256, "h": 8, "trunk": 6, "fine": true, "enll": true, "gate": 0.5, "w_s": 1.0}'
```

**Comparison on equal terms.** One command per task gives signal features and each encoder the same folds, views, readout and tuning. `study/dev_folds.json` holds the participant groups used in the article, as group numbers without identifiers. They apply only to banks with the same windows in the same order, and the script checks the count.

```sh
python scripts/equal_terms.py bcic2a --cache work/cache/bench --banks work/cache/bench --out work/equal_bcic2a.json \
  results/runs_v2/v2_ms_chiku_l_muon_w1600k_r0/embed.pt results/branches/a4/u12500.pt --published axon pratibha2
```

We checked this script against the stored scores with the original checkpoints. On a CPU the signal features and single-view scores tested reproduce to two decimals. The article used half precision on a GPU, and with full precision on a CPU the branch scores differed by up to 0.3 points on BCI-IV-2a and up to 1.7 on TUSL, which has 263 windows.

**Common readouts.** `scripts/common_readout.py` gives the values behind the figure on readouts and the motor-imagery table of the article:

```sh
python scripts/common_readout.py bcic2a axon --cache work/cache/bench --banks work/cache/bench --hold-out everyone --out work/bci_axon.json
python scripts/common_readout.py erpcore_p3 raw-field --cache results/bench_cache_v2 --banks results/bench_cache_v2 --hold-out split --out work/p3_field.json
```

`--hold-out everyone` rotates through all nine participants of BCI-IV-2a, as in the table of the article. `--hold-out person` stays within the training and validation participants and was used during development.

**Universal Brain Model.** `scripts/ubm.py` prepares the input and loads the base version released by Meta. Its package needs an environment of its own, and its weights carry a CC BY-NC 4.0 license that limits them to noncommercial use. Download `config.json` and `model.safetensors` from `facebook/universal-brain-base` at revision `821039809dcd`, then name `ubm` wherever a script accepts a published encoder:

```sh
python3.12 -m venv work/ubm_env
work/ubm_env/bin/pip install universal-brain==0.1.1 scikit-learn
export UBM_WEIGHTS=/path/to/universal-brain-base
work/ubm_env/bin/python scripts/equal_terms.py bcic2a --cache work/cache/bench --banks work/cache/bench --out work/equal_ubm.json --published ubm
```

Pretraining of this model included, without labels, Siena, PhysioMI, BCI-IV-2a and ERP CORE, and TUH participants outside TUAB. On BCI-IV-2a and TUSL an Apple GPU and an H200 gave scores within 0.05 points of each other. The larger version on NeuralBench is a different model whose weights are not public.

**Training followed over time.** Add `--snapshots 0 50 100 200 400 800 1200 1600` to `chiku.train` to save the encoder during a run, and `"fixed_var": true` to `--model_kw` for the control with fixed variance.
