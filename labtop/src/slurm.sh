
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
# export WANDB_MODE=offline

# ── LabTOP sharded inference ──────────────────────────────────────────
# Decide NUM_SHARDS upfront (e.g. 8). Submit one job per shard_idx.
# Each job saves results_shard00N.json inside data_path independently.
# After all shards finish:
#   python scripts/merge_shards.py --dir <data_path> --num_shards 8

# ── MIMIC-IV evaluation ───────────────────────────────────────────────
# python scripts/labtop_gpt2_evaluate.py \
#     data=mimiciv \
#     test.model_path=${OUTPUT_ROOT:-./output}/labtop/trained_models/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     test.shard_idx=0 \
#     test.num_shards=8

# ── eICU evaluation ───────────────────────────────────────────────────
# python scripts/labtop_gpt2_evaluate.py \
#     data=eicu \
#     test.model_path=${OUTPUT_ROOT:-./output}/labtop/trained_models/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=${DATA_ROOT:-./data}/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime \
#     test.shard_idx=0 \
#     test.num_shards=8

# ── CTC (our model) evaluation ──────────────────────────────────────────
# python scripts/ts_clf_evaluate.py
# python scripts/ts_per_lab_eval.py


# # ==============================
# # ENV
# # ==============================
# export CUDA_VISIBLE_DEVICES=0
# export TOKENIZERS_PARALLELISM=false

# # Optional (if no internet)
# # export TRANSFORMERS_OFFLINE=1

# # ==============================
# # RUN
# # ==============================
# accelerate launch --num_processes=1 \
#   scripts/labtop_baseline_train.py \
#   paths.data_path=${DATA_ROOT:-./data}/eicu \
#   exp.data_name=eicu \
#   exp.name=eicu_labtop \
#   train.batch_size=1 \
#   train.lr=1e-4 \
#   train.seed=42

# accelerate launch --config_file two_gpu.yaml \
#   scripts/labtop_baseline_train.py \
#   paths.data_path=${DATA_ROOT:-./data}/mimic \
#   exp.data_name=mimiciv \
#   exp.name=mimic_labtop \
#   train.batch_size=64 \
#   train.lr=1e-4 \
#   train.seed=42

# accelerate launch --num_processes=1 \
#   scripts/labtop_baseline_evaluate.py

# python scripts/real_test.py && \
# python scripts/make_ts_dataset.py --test-only

#python scripts/ts_train.py

# python scripts/ts_train.py
#python scripts/ts_evaluate.py

#python scripts/ts_reg_train.py

#python scripts/ts_thresh_train.py

#python scripts/ts_clf_evaluate.py
# python scripts/ts_thresh_train.py && \
# python scripts/compare_models.py
# ==============================
# DATASET GENERATION (tokenizer-based, 4096-token crop)
# ==============================
#python scripts/make_hf_datasets.py --data mimic         # MIMIC: all three splits + fresh stats
#python scripts/make_hf_datasets.py --data eicu --no-stats         # eICU:  all three splits + fresh stats
#python scripts/make_hf_datasets.py --data eicu --stats  # eICU:  stats only
# python scripts/make_hf_datasets.py --data eicu --no-stats --train  # reuse stats, train only

# ==============================
# DATASET GENERATION (8192-token crop, through LabTOP preprocess)
# Step 1: preprocess at 8192 (creates train/valid/test_dataset_8192 in the LabTOP data dir)
# Step 2: make_hf_datasets → updated_8192/{train_hf, val_hf, test_hf, event_code_stats.json}
# Step 3: make_ts_dataset  → updated_8192/{ts_train/val/test_dataset}
# ==============================

# eICU — Step 1 (run once, CPU-heavy):
# python scripts/preprocess.py \
#     data=eicu data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/ \
#     dest_path=${DATA_ROOT:-./data}/eicu/ \
#     max_seq_len=8192 \
#     limit_num_tokens=8192

# eICU — Step 2:
# python scripts/make_hf_datasets.py --data eicu --src-seq-len 8192

# eICU — Step 3:
# python scripts/make_ts_dataset.py --data eicu --src-seq-len 8192

# MIMIC-IV — Step 1 (run once, CPU-heavy):
# python scripts/preprocess.py \
#     data=mimiciv data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     dest_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     max_seq_len=8192 \
#     limit_num_tokens=8192

# MIMIC-IV — Step 2:
# python scripts/make_hf_datasets.py --data mimic --src-seq-len 8192

# MIMIC-IV — Step 3:
# python scripts/make_ts_dataset.py --data mimic --src-seq-len 8192

# ==============================
# FULL-STAY DATASET GENERATION (H5-based, no context-window crop)
# Computes stats from H5 training data → event_code_stats_full.json
# Builds train/val/test with full ICU history → ts_{train,val,test}_dataset_full
# Only reference-range labs (44 MIMIC / 40 eICU) appear as prediction targets.
# Run one dataset at a time (CPU-heavy).
# ==============================

# eICU — all splits (stats + train + val + test):
# python scripts/make_hf_datasets.py --data eicu --from-h5

# eICU — reuse existing stats, regenerate all splits:
# python scripts/make_hf_datasets.py --data eicu --from-h5 --no-stats

# eICU — individual splits (reuse stats):
# python scripts/make_hf_datasets.py --data eicu --from-h5 --no-stats --train
# python scripts/make_hf_datasets.py --data eicu --from-h5 --no-stats --val
# python scripts/make_hf_datasets.py --data eicu --from-h5 --no-stats --test

# MIMIC — all splits + fresh stats (run this after normalize_name fix):
# python scripts/make_hf_datasets.py --data mimic --from-h5

# MIMIC — individual splits (reuse existing stats):
# python scripts/make_hf_datasets.py --data mimic --from-h5 --no-stats --train
# python scripts/make_hf_datasets.py --data mimic --from-h5 --no-stats --val
# python scripts/make_hf_datasets.py --data mimic --from-h5 --no-stats --test

# python scripts/make_ts_dataset.py --data eicu
# python scripts/make_ts_dataset.py --data mimic   # unchanged behaviour

# ==============================
# LABTOP PREPROCESSING (with outlier filtering)
# Rebuilds train + valid datasets only; HDF5 is skipped if it already exists.
# Run one at a time (each is CPU-heavy, ~8 workers).
# ==============================

# eICU — 4096 (original)
# python scripts/preprocess.py \
#     data=eicu \
#     data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/ \
#     dest_path=${DATA_ROOT:-./data}/eicu/ \
#     max_seq_len=4096

# eICU — 8192 (double context)
# python scripts/preprocess.py \
#     data=eicu \
#     data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/ \
#     dest_path=${DATA_ROOT:-./data}/eicu/ \
#     max_seq_len=8192 \
#     limit_num_tokens=8192

# MIMIC-IV — 4096 (original)
# python scripts/preprocess.py \
#     data=mimiciv \
#     data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     dest_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     max_seq_len=4096

# MIMIC-IV — 8192 (double context)
# python scripts/preprocess.py \
#     data=mimiciv \
#     data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     dest_path=${DATA_ROOT:-./data}/mimic/3.1/ \
#     max_seq_len=8192 \
#     limit_num_tokens=8192

# ==============================
# HIRID PREPROCESSING
# ==============================
# python scripts/preprocess.py \
#     data=hirid \
#     data_name=hirid \
#     data_path=${HIRID_RAW_PATH:-./raw/hirid} \
#     dest_path=${DATA_ROOT:-./data}/hirid \
#     max_seq_len=4096

# ==============================
# LABTOP BASELINE (GPT-2, text-tokenized) TRAINING (outlier-filtered datasets)
# See README.md: this is the labtop_gpt2_* pipeline, not our model (CTC).
# Run one seed at a time. Change train.seed=0|20|42 as needed.
# ==============================

#eICU — seed 0
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=eicu \
#     data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime \
#     train.seed=0

# eICU — seed 20
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=eicu \
#     data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime \
#     train.seed=20

# eICU — seed 42
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=eicu \
#     data_name=eicu \
#     data_path=${DATA_ROOT:-./data}/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime \
#     train.seed=42

# MIMIC-IV — seed 0
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=mimiciv \
#     data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     train.seed=0

# MIMIC-IV — seed 20
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=mimiciv \
#     data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     train.seed=20

# MIMIC-IV — seed 42
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=mimiciv \
#     data_name=mimiciv \
#     data_path=${DATA_ROOT:-./data}/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     train.seed=42

# HiRID — seed 0
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=hirid \
#     data_name=hirid \
#     data_path=${DATA_ROOT:-./data}/hirid/hirid_observation_tables_pharma_records_numeric_datetime \
#     train.seed=0

# HiRID — seed 20
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=hirid \
#     data_name=hirid \
#     data_path=${DATA_ROOT:-./data}/hirid/hirid_observation_tables_pharma_records_numeric_datetime \
#     train.seed=20

# HiRID — seed 42
# accelerate launch --config_file two_gpu.yaml scripts/labtop_gpt2_train.py \
#     data=hirid \
#     data_name=hirid \
#     data_path=${DATA_ROOT:-./data}/hirid/hirid_observation_tables_pharma_records_numeric_datetime \
#     train.seed=42

# ==============================
# CLASSIFICATION TRAINING (cropped 4096-token dataset)
# Single-GPU: python scripts/ts_clf_train.py
# Multi-GPU:  accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py
# ==============================

# eICU — seed 0
# python scripts/ts_clf_train.py --data eicu --seed 0
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 0

# eICU — seed 20
# python scripts/ts_clf_train.py --data eicu --seed 20
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 20

# eICU — seed 42
# python scripts/ts_clf_train.py --data eicu --seed 42
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 42

# MIMIC-IV — seed 0
# python scripts/ts_clf_train.py --data mimic --seed 0
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 0

# MIMIC-IV — seed 20
# python scripts/ts_clf_train.py --data mimic --seed 20
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 20

# MIMIC-IV — seed 42
# python scripts/ts_clf_train.py --data mimic --seed 42
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 42

# ==============================
# CLASSIFICATION TRAINING (full-stay dataset, --full flag)
# Uses ts_*_dataset_full and event_code_stats_full.json
#
# eICU: reg dataset max=310 tokens → --max-seq-len 620 (2x) + full attention (no OOM)
#   620² × B=256 × H=2 × 4B ≈ 1.2 GB — fine
# MIMIC: reg dataset max is larger; use --window-size 256 for memory safety
#
# Single-GPU: CUDA_VISIBLE_DEVICES=X python scripts/ts_clf_train.py
# Multi-GPU:  accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py
# ==============================

# eICU — seed 0  (full attention, 2x reg max-seq-len)
# python scripts/ts_clf_train.py --data eicu --seed 0 --full --max-seq-len 620
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 0 --full --max-seq-len 610 --batch-size 256

# eICU — seed 20
# CUDA_VISIBLE_DEVICES=2 python scripts/ts_clf_train.py --data eicu --seed 20 --full --max-seq-len 620
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 20 --full --max-seq-len 620

# eICU — seed 42
# CUDA_VISIBLE_DEVICES=2 python scripts/ts_clf_train.py --data eicu --seed 42 --full --max-seq-len 620
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 42 --full --max-seq-len 620

# MIMIC-IV — seed 0  (window attention for longer sequences)
# CUDA_VISIBLE_DEVICES=2 python scripts/ts_clf_train.py --data mimic --seed 0 --full --window-size 256
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 0 --full --window-size 256

# MIMIC-IV — seed 20
# CUDA_VISIBLE_DEVICES=2 python scripts/ts_clf_train.py --data mimic --seed 20 --full --window-size 256
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 20 --full --window-size 256

# MIMIC-IV — seed 42
# CUDA_VISIBLE_DEVICES=2 python scripts/ts_clf_train.py --data mimic --seed 42 --full --window-size 256
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data mimic --seed 42 --full --window-size 256

# ==============================
# ABLATION: No-RoPE (causal attention without TimeAwareRoPE)
# ==============================

# eICU — seed 0
# python scripts/ts_clf_train.py --data eicu --seed 0 --no-rope

# eICU — seed 20
# python scripts/ts_clf_train.py --data eicu --seed 20 --no-rope

# eICU — seed 42
# python scripts/ts_clf_train.py --data eicu --seed 42 --no-rope

# MIMIC-IV — seed 0
# python scripts/ts_clf_train.py --data mimic --seed 0 --no-rope

# MIMIC-IV — seed 20
# python scripts/ts_clf_train.py --data mimic --seed 20 --no-rope

# MIMIC-IV — seed 42
# python scripts/ts_clf_train.py --data mimic --seed 42 --no-rope

# ==============================
# BASELINES (Naive, Naive-µ, XGBoost)
# ==============================
# python scripts/make_qwen_prompts.py --data eicu
# python scripts/make_qwen_prompts.py --data mimic

# python scripts/ts_baselines.py --data eicu
# python scripts/ts_baselines.py --data mimic

# ==============================
# GENHPF BASELINE TRAINING
# ==============================

# eICU — seed 0
# python scripts/genhpf_clf_train.py --data eicu --seed 0

# eICU — seed 20
# python scripts/genhpf_clf_train.py --data eicu --seed 20

# eICU — seed 42
# python scripts/genhpf_clf_train.py --data eicu --seed 42

# MIMIC-IV — seed 0
# python scripts/genhpf_clf_train.py --data mimic --seed 0

# MIMIC-IV — seed 20
# python scripts/genhpf_clf_train.py --data mimic --seed 20

# MIMIC-IV — seed 42
# python scripts/genhpf_clf_train.py --data mimic --seed 42



# python scripts/make_hf_datasets.py --data mimic --from-h5
# → .../mimic/updated/ts_train_dataset_full  (query_idx set, target appended)

# then to make the filtered version:
# python scripts/make_ts_dataset.py --data mimic --full --max-seq-len 610
# reads:  ts_train_dataset_full  (already has query_idx)
# saves:  ts_train_dataset_full_maxlen610

# ==============================
# CLASSIFICATION TRAINING (full-stay, filtered to <=610 tokens)
# Uses ts_*_dataset_full_maxlen610 — no collator truncation
# ==============================

# eICU — seed 0
#accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 0 --full --filter-seq-len 610 --batch-size 256

# eICU — seed 20
#accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 20 --full --filter-seq-len 610 --batch-size 256

# eICU — seed 42
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --data eicu --seed 42 --full --filter-seq-len 610 --batch-size 256

# MIMIC — seed 0
accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --no-rope --data mimic --seed 0 --full --filter-seq-len 610 --batch-size 256

# MIMIC — seed 20
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --no-rope --data mimic --seed 20 --full --filter-seq-len 610 --batch-size 256

# MIMIC — seed 42
# accelerate launch --config_file two_gpu.yaml scripts/ts_clf_train_multi.py --no-rope --data mimic --seed 42 --full --filter-seq-len 610 --batch-size 256



