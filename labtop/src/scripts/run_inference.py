"""
Comprehensive inference script for experiment analysis.

Saves a rich parquet with per-example:
  code, label, pred_class, p_low, p_normal, p_high,
  last_obs_value, last_obs_class, time_since_last, slope, seq_len, stay_idx
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse, json, math
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

CLASS_NAMES = ["low", "normal", "high"]


def extract_context_features(batch, target_code_tensor, stats_map):
    """
    For each example in the batch, find the last observed value of the target
    analyte in its context window and compute slope.

    Returns: last_obs_value (z-scored), last_obs_class, time_since_last, slope
    All in numpy, shape (B,).
    """
    codes  = batch["code"]        # (B, L) padded
    values = batch["numeric_value"]  # (B, L) z-scored
    times  = batch["time_delta_days"]  # (B, L) log1p minutes
    qidx   = batch["query_idx"]   # (B,)
    mask   = batch["ts_attn_mask"]  # (B, L)

    B = codes.shape[0]
    last_val   = np.full(B, np.nan)
    last_class = np.full(B, -1, dtype=int)
    t_since    = np.full(B, np.nan)
    slope      = np.full(B, np.nan)

    codes_np  = codes.cpu().numpy()
    values_np = values.cpu().numpy()
    times_np  = times.cpu().numpy()
    qidx_np   = qidx.cpu().numpy()
    mask_np   = mask.cpu().numpy()
    tc_np     = target_code_tensor.cpu().numpy()

    for i in range(B):
        tc   = tc_np[i]
        qi   = qidx_np[i]
        L    = int(mask_np[i].sum())  # actual seq length (unpadded)
        # search context (positions before query) for same code
        positions = [j for j in range(min(qi, L)) if codes_np[i, j] == tc]
        if not positions:
            continue
        # last observation
        last_j = positions[-1]
        last_val[i] = values_np[i, last_j]
        t_since[i]  = times_np[i, qi] - times_np[i, last_j]

        # classify last_obs_value back to low/normal/high using stats
        if tc in stats_map:
            mean, std, low_ref, high_ref = stats_map[tc]
            raw = last_val[i] * std + mean  # de-z-score
            last_class[i] = 0 if raw < low_ref else (2 if raw > high_ref else 1)

        # slope: use last 2 observations if available
        if len(positions) >= 2:
            j1, j2 = positions[-2], positions[-1]
            dt = times_np[i, j2] - times_np[i, j1]
            if dt > 1e-6:
                slope[i] = (values_np[i, j2] - values_np[i, j1]) / dt

    return last_val, last_class, t_since, slope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       required=True)
    parser.add_argument("--data",       default=f"{DATA_ROOT}/mimic/updated/ts_test_dataset_full_maxlen2048")
    parser.add_argument("--stats",      default=f"{DATA_ROOT}/mimic/updated/event_code_stats_full.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out",        default="/tmp/inference_rich.parquet")
    parser.add_argument("--gpu",        type=int, default=0)
    parser.add_argument("--rope-index", action="store_true")
    parser.add_argument("--no-pos",     action="store_true")
    parser.add_argument("--rope-base",  type=float, default=10000.0)
    parser.add_argument("--max-seq-len", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    with open(args.stats) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    # build stats_map: code_id -> (mean, std, low_ref, high_ref) for de-z-scoring
    stats_map = {}
    for s in stats:
        cid = s["code_id"]
        mean = s.get("mean", 0.0)
        std  = s.get("std",  1.0) or 1.0
        refs = s.get("reference_ranges", {})
        # use male refs as default; collator uses sex-stratified but we approximate
        male = refs.get("male", refs.get("female", {}))
        low_ref  = male.get("low",  -math.inf)
        high_ref = male.get("high", math.inf)
        stats_map[cid] = (mean, std, low_ref, high_ref)

    collator  = TSCollator(stats_path=args.stats, max_seq_len=args.max_seq_len)
    test_ds   = load_from_disk(args.data)
    print(f"test examples: {len(test_ds)}")

    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=8, collate_fn=collator, pin_memory=True,
                        prefetch_factor=2, multiprocessing_context="spawn",
                        persistent_workers=True)

    ckpt      = torch.load(args.ckpt, map_location=device)
    cfg       = ckpt.get("cfg", {})
    token_dim = cfg.get("token_dim", 256)
    n_heads   = cfg.get("n_heads",   8)
    n_layers  = cfg.get("n_layers",  2)
    n_classes = cfg.get("n_classes", 3)
    print(f"epoch={ckpt['epoch']}  val_acc={ckpt.get('val_acc', 0):.4f}")

    use_rope = not (args.no_pos or cfg.get("no_pos", False))
    model = TSClassifierModel(
        num_codes=num_codes, token_dim=token_dim,
        n_heads=n_heads, n_layers=n_layers, n_classes=n_classes,
        use_rope=use_rope,
        rope_base=args.rope_base,
        rope_index=args.rope_index,
    ).to(device)
    state = ckpt["model"]
    # strip _orig_mod. prefix from torch.compile checkpoints
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()

    rows = []
    stay_idx = 0
    prev_code = None

    with torch.no_grad():
        for batch_i, batch in enumerate(tqdm(loader, desc="inference")):
            batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

            logits = model(
                code=batch_gpu["code"],
                numeric_value=batch_gpu["numeric_value"],
                time_delta_days=batch_gpu["time_delta_days"],
                numeric_value_mask=batch_gpu["numeric_value_mask"],
                static_mask=batch_gpu["static_mask"],
                time_values=batch_gpu["time_delta_days"],
                ts_attn_mask=batch_gpu["ts_attn_mask"],
                query_idx=batch_gpu["query_idx"],
                target_code=batch_gpu["target_code"],
            )
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred_class = probs.argmax(axis=1)

            labels  = batch["target_class"].numpy()
            codes   = batch["target_code"].numpy()
            seq_lens = batch["ts_attn_mask"].sum(dim=1).long().numpy()

            last_val, last_class, t_since, sl = extract_context_features(
                batch, batch["target_code"], stats_map
            )

            icu_ids = batch.get("icu_id", None)
            for j in range(len(labels)):
                rows.append({
                    "stay_idx":      batch_i * args.batch_size + j,  # proxy; replaced below
                    "icu_id":        icu_ids[j] if icu_ids is not None else "",
                    "code":          int(codes[j]),
                    "code_name":     code_name.get(int(codes[j]), str(codes[j])),
                    "label":         int(labels[j]),
                    "pred_class":    int(pred_class[j]),
                    "p_low":         float(probs[j, 0]),
                    "p_normal":      float(probs[j, 1]),
                    "p_high":        float(probs[j, 2]),
                    "last_obs_val":  float(last_val[j]),
                    "last_obs_class": int(last_class[j]),
                    "time_since_last": float(t_since[j]),
                    "slope":         float(sl[j]),
                    "seq_len":       int(seq_lens[j]),
                })

    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"\nSaved {len(df):,} rows to {args.out}")

    # quick summary
    acc = (df["label"] == df["pred_class"]).mean()
    from sklearn.metrics import f1_score
    macro_f1 = f1_score(df["label"], df["pred_class"], average="macro")
    print(f"Test acc={acc:.4f}  macro_f1={macro_f1:.4f}")


if __name__ == "__main__":
    main()
