#!/bin/bash

unset CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=7 torchrun \
    --nproc_per_node=1 \
    --master_port=29613 \
    scripts/ts_clf_train_multi.py \
    --data eicu \
    --full \
    --filter-seq-len 2048 \
    --cap 14M \
    --n-layers 4 \
    --window-size 512 \
    --full-attn-every-n 2 \
    --batch-size 64 \
    --lr 3e-4 \
    --no-compile



# CUDA_VISIBLE_DEVICES=7 accelerate launch \
#     --num_processes 1 \
#     --mixed_precision bf16 \
#     --main_process_port 29610 \
#     scripts/ts_clf_train_multi.py \
#     --data eicu \
#     --full \
#     --filter-seq-len 2048 \
#     --cap 14M \
#     --n-layers 4 \
#     --window-size 512 \
#     --full-attn-every-n 2 \
#     --batch-size 1 \
#     --lr 3e-4 \
#     --no-compile
