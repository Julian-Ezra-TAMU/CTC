
export CUDA_VISIBLE_DEVICES=0

# ── LabTOP sharded inference ──────────────────────────────────────────
# Decide NUM_SHARDS upfront (e.g. 8). Submit one job per shard_idx.
# Each job saves results_shard00N.json independently.
# After all shards finish: python scripts/merge_shards.py --num_shards 8
#
# Example — run this once per available GPU, changing shard_idx each time:
# CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
#     data=mimiciv \
#     test.model_path=/ssd-shared/julian_output/labtop/trained_models/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     test.shard_idx=0 \
#     test.num_shards=8

# ── Our model evaluation ──────────────────────────────────────────────
# python scripts/ts_direct_clf.py && \
# python scripts/compare_models.py


# python scripts/evaluate.py \
#     data=mimiciv \
#     test.model_path=/ssd-shared/julian_output/labtop/trained_models/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime

python scripts/evaluate.py \
    data=mimiciv \
    test.model_path=/ssd-shared/julian_output/labtop/trained_models/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
    data_path=/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
    test.shard_idx=0 \
    test.num_shards=8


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
#   scripts/our_train.py \
#   paths.data_path=/ssd-shared/julian_data/eicu \
#   exp.data_name=eicu \
#   exp.name=eicu_labtop \
#   train.batch_size=1 \
#   train.lr=1e-4 \
#   train.seed=42

# accelerate launch --config_file single_gpu.yaml \
#   scripts/our_train.py \
#   paths.data_path=/ssd-shared/julian_data/mimic \
#   exp.data_name=mimiciv \
#   exp.name=mimic_labtop \
#   train.batch_size=64 \
#   train.lr=1e-4 \
#   train.seed=42

# accelerate launch --num_processes=1 \
#   scripts/our_evaluate.py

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
# UNIFIED DATASET GENERATION (future)
# ==============================
# python scripts/make_hf_datasets.py                      # all three splits + fresh stats
#python scripts/make_hf_datasets.py --no-stats           # all three, reuse existing stats
# python scripts/make_hf_datasets.py --stats              # stats only
