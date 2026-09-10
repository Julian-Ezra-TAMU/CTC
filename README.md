# CTC: Causal Temporal Classifier for Lab Test Abnormality Prediction

Code for reproducing the results in the submission. Given a patient's
heterogeneous EHR event stream up to the moment a lab is drawn, the model
predicts whether the result will be **low / normal / high**.

Each clinical event (a lab result, medication, vital sign, procedure, or
demographic fact) is encoded as a single `(code, numeric value, timestamp)`
triplet. A masked query triplet for the target lab is appended to the end of
the sequence, and a compact causal transformer (~2M parameters) predicts its
severity class. Two context lengths are evaluated: a 610-event full-attention
variant and a 2,048-event variant using hybrid windowed attention.

This repository also includes the five baselines evaluated in the paper
(Naive, Naive-mean, XGBoost, GenHPF, LabTOP, and a zero-shot Qwen2.5-VL
vision-language baseline) and the analysis/figure scripts used to produce the
paper's tables and plots.

> **Naming note.** This paper's contribution is **CTC** (`TSClassifierModel`
> in `core/models/ts_model.py`). **LabTOP** is a *baseline* method from prior
> work, not our model. The top-level source directory is named `CTC/` to
> match; some internal paths, filenames, and the conda environment still
> say `labtop` because this codebase started from the LabTOP baseline's
> repository — those are historical artifacts of that origin, not a claim
> about which method this paper proposes.
>
> **Two LabTOP reproductions exist in this repo** and only one is the
> version whose numbers appear in `tab:main_results` — resolve this before
> the final submission:
> - `labtop_gpt2_train.py` / `labtop_gpt2_evaluate.py` train `LabTOPModel`
>   (`core/models/labtop_gpt2_model.py`): a pure text-tokenized GPT-2, each
>   event serialized as a structured text string, no adapter — this matches
>   the architecture described in the current draft's Baselines section.
> - `labtop_baseline_train.py` / `labtop_baseline_evaluate.py` train
>   `LabTOP_TSModel` (`core/models/ctc_encoder.py`): a GPT-2 backbone with a
>   separate time-series-adapter module injecting a TS embedding at a
>   special token, matching the *Related Work* section's description of
>   LabTOP instead.
>
> Confirm which checkpoint produced the reported LabTOP row and archive (or
> clearly mark as an ablation) the other, so a reviewer running the code
> can't reproduce a different LabTOP number than the one in the table.

## Repository layout

```
CTC/src/
├── core/
│   ├── data/
│   │   ├── ts_collate.py        # collates raw event lists into padded batches
│   │   │                        # for the classifier (severity labels, masks, RoPE times)
│   │   ├── reference_ranges.py  # clinical low/high reference ranges per analyte
│   │   ├── dataset.py           # dataset classes used by core/utils/helpers.py
│   │   └── collate.py           # collator for the LabTOP-baseline pipeline (below)
│   ├── models/
│   │   ├── ts_model.py          # TSClassifierModel: the CTC architecture (this paper)
│   │   ├── ctc_encoder.py       # shared triplet encoder + time-aware RoPE used by CTC,
│   │   │                        # plus LabTOP_TSModel: a GPT-2 + time-series-adapter
│   │   │                        # variant of the LabTOP baseline
│   │   ├── labtop_baseline_trainer.py    # trainer for LabTOP_TSModel
│   │   ├── labtop_baseline_inference.py  # inference for LabTOP_TSModel
│   │   ├── labtop_gpt2_model.py    # LabTOPModel: pure text-tokenized GPT-2 variant
│   │   │                           # of the LabTOP baseline (each event as a
│   │   │                           # structured text string, no TS adapter)
│   │   ├── labtop_gpt2_trainer.py   # trainer for LabTOPModel
│   │   ├── labtop_gpt2_inference.py # inference for LabTOPModel
│   │   └── genhpf_model.py      # GenHPF baseline (bidirectional triplet transformer)
│   └── utils/
│       ├── ehr_processor.py     # raw MIMIC-IV / eICU-CRD / HiRID -> event-sequence extraction
│       ├── feature.py           # per-dataset schema definitions (tables, code maps)
│       └── helpers.py           # tokenizer / time utilities used by ehr_processor.py
├── config/                      # Hydra configs for the preprocessing pipeline
└── scripts/                     # all entry points; see below
```

Everything under `CTC/src/scripts/` is a standalone entry point invoked as
`python scripts/<name>.py [args]` from `CTC/src/`. They fall into a few
groups:

| Purpose | Scripts |
|---|---|
| Raw data → event sequences | `preprocess.py` |
| Event sequences → model-ready datasets | `make_hf_datasets.py`, `make_ts_dataset.py`, `make_ts_dataset_balanced.py`, `rebuild_datasets_with_outlier_filter.py`, `cap_longest.py` |
| Train CTC | `ts_clf_train.py` (single run), `ts_clf_train_multi.py` (multi-seed sweep) |
| Evaluate CTC | `ts_clf_evaluate.py`, `ts_clf_tune_thresholds.py`, `ts_per_lab_eval.py`, `ts_ablation_eval.py`, `ts_skip_analysis.py` |
| Baselines | `ts_baselines.py` (Naive, Naive-µ, XGBoost), `xgb_featurized.py` (featurized XGBoost), `genhpf_clf_train.py` (GenHPF), **two** LabTOP reproductions — see note below — plus `labtop_clf_metrics.py` (thresholds whichever LabTOP run's generated values into low/normal/high against the same reference ranges used everywhere else), `make_qwen_prompts.py` + `qwen_inference.py` + `merge_qwen_shards.py` (zero-shot Qwen2.5-VL) |
| Distributed-eval merging | `merge_shards.py`, `merge_eval_shards.py` |
| Analysis used in the paper | `run_inference.py` (rich per-example inference dump), `probe_interactions.py` (lab-to-lab perturbation analysis), `analysis_experiments.py`, `attention_feature_importance.py`, `codraw_frequency.py`, `horizon_experiment.py` / `horizon_matrix.py` (prediction-horizon sweep) |
| Tables & figures | `make_per_lab_table.py`, `make_ts_per_lab_table.py`, `make_baseline_per_lab_table.py`, `plot_attn_heatmap.py`, `plot_probe_heatmap.py`, `plot_pipeline_detail.py`, `plot_counterfactual.py` |
| Cluster launch example | `train_eicu_clf.sh` |

Scripts from an earlier regression-based prototype (a GPT-style autoregressive
value predictor, superseded by the classification formulation used in the
paper) were moved to `archive/` rather than deleted, to preserve history
without cluttering the reviewed codebase. `archive/` is git-ignored and not
part of this submission.

## Setup

```bash
conda env create -f environment.yml   # creates the "labtop" env, Python 3.10
conda activate labtop
```

No paths are hardcoded. Every script that reads or writes data resolves two
environment variables, falling back to relative paths if unset:

```bash
export DATA_ROOT=/path/to/your/data       # default: ./data
export OUTPUT_ROOT=/path/to/your/output   # default: ./output
```

`DATA_ROOT` is expected to contain a `mimic/` and/or `eicu/` subdirectory (the
preprocessed layout `preprocess.py` produces); `OUTPUT_ROOT` is where
checkpoints, metrics, and intermediate JSON/parquet files are written, under
an `OUTPUT_ROOT/labtop/...` subtree. Individual scripts also expose `--data`,
`--ckpt`, `--out`, etc. (run any script with `-h`) to override specific paths
without touching the environment variables. The Hydra-based scripts
(`preprocess.py`, `labtop_gpt2_train.py`, `labtop_gpt2_evaluate.py`,
`labtop_baseline_train.py`) instead take `data_path=...` / `dest_path=...` on
the command line, or read the same variables through `${oc.env:VAR,default}`
in their configs (`config/config.yaml`, `config/data/*.yaml`,
`config/our_config.yaml`); raw source paths use dataset-specific variables
(`MIMIC_RAW_PATH`, `EICU_RAW_PATH`, `HIRID_RAW_PATH`) the same way.

Raw data access requires credentialed access to
[MIMIC-IV](https://physionet.org/content/mimiciv/3.1/),
[eICU-CRD](https://physionet.org/content/eicu-crd/2.0/), and, for the
ablation in the appendix, [HiRID](https://physionet.org/content/hirid/1.1.1/).

## Pipeline

All commands are run from `CTC/src/`.

**1. Raw EHR → event sequences** (Hydra-configured; see `config/data/*.yaml`):

```bash
python scripts/preprocess.py data=mimiciv data_path=<raw_mimic_path> dest_path=<out_path>
python scripts/preprocess.py data=eicu    data_path=<raw_eicu_path>  dest_path=<out_path>
```

**2. Event sequences → classifier-ready datasets** (per-draw triplet sequences
with masked target queries, at a given context length):

```bash
python scripts/make_hf_datasets.py --data mimic
python scripts/make_ts_dataset.py  --data mimic --max-seq-len 2048 --truncate
```

**3. Train CTC:**

```bash
# CTC-610, full causal attention
python scripts/ts_clf_train.py --data mimic --max-seq-len 610

# CTC-2048, hybrid windowed attention
python scripts/ts_clf_train.py --data mimic --max-seq-len 2048 \
    --window-size 512 --full-attn-every-n 2
```

Run with `--data eicu` for the eICU-CRD cohort. `ts_clf_train_multi.py` wraps
the same training loop across multiple seeds for the variance-reported
results in the paper.

**4. Evaluate:**

```bash
python scripts/ts_clf_evaluate.py  --ckpt <path/to/best_model.pt> --data mimic
python scripts/ts_per_lab_eval.py  --ckpt <path/to/best_model.pt> --data mimic
```

`ts_ablation_eval.py` reproduces the long-context subpopulation comparison
(Table on patients with ≥1,750 events); `ts_skip_analysis.py` and
`horizon_experiment.py` reproduce the two additional robustness analyses
described in the paper.

**5. Baselines** — each baseline has its own training/eval script listed in
the table above; all share the same train/val/test splits and severity
labels via `core/data/ts_collate.py` and `core/data/reference_ranges.py`.

**6. Figures** — `plot_attn_heatmap.py`, `plot_probe_heatmap.py`,
`plot_pipeline_detail.py`, and `plot_counterfactual.py` are self-contained
(they take a checkpoint or a hardcoded illustrative example and write
`.png`/`.pdf` directly); run with `-h` for options.

## Citation

Citation withheld for double-blind review.
