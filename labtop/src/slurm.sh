
export CUDA_VISIBLE_DEVICES=2

# ── LabTOP sharded inference ──────────────────────────────────────────
# Decide NUM_SHARDS upfront (e.g. 8). Submit one job per shard_idx.
# Each job saves results_shard00N.json inside data_path independently.
# After all shards finish:
#   python scripts/merge_shards.py --dir <data_path> --num_shards 8

# ── MIMIC-IV evaluation ───────────────────────────────────────────────
# python scripts/evaluate.py \
#     data=mimiciv \
#     test.model_path=/ssd-shared/julian_output/labtop/trained_models/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime \
#     test.shard_idx=0 \
#     test.num_shards=8

# ── eICU evaluation ───────────────────────────────────────────────────
# python scripts/evaluate.py \
#     data=eicu \
#     test.model_path=/ssd-shared/julian_output/labtop/trained_models/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935 \
#     data_path=/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime \
#     test.shard_idx=0 \
#     test.num_shards=8

# ── Our model evaluation ──────────────────────────────────────────────
# python scripts/ts_direct_clf.py && \
# python scripts/compare_models.py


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
# DATASET GENERATION
# ==============================
# python scripts/make_hf_datasets.py --data eicu         # MIMIC: all three splits + fresh stats
#python scripts/make_hf_datasets.py --data eicu --no-stats         # eICU:  all three splits + fresh stats
#python scripts/make_hf_datasets.py --data eicu --stats  # eICU:  stats only
# python scripts/make_hf_datasets.py --data eicu --no-stats --train  # reuse stats, train only


# python scripts/make_ts_dataset.py --data eicu
# python scripts/make_ts_dataset.py --data mimic   # unchanged behaviour

# ==============================
# HIRID PREPROCESSING
# ==============================
python scripts/preprocess.py \
    data=hirid \
    data_name=hirid \
    data_path=/ssd-shared/physionet.org/files/hirid/1.1.1 \
    dest_path=/ssd-shared/julian_data/hirid \
    max_seq_len=4096

# ==============================
# CLASSIFICATION TRAINING
# ==============================
#python scripts/ts_clf_train.py --data eicu --seed 42
