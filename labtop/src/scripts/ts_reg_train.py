import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm
from datetime import datetime
from transformers import get_cosine_schedule_with_warmup
import wandb
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSRegressorModel
from core.data.reference_ranges import build_code_id_ranges

# ============================================================
# CONFIG
# ============================================================
TRAIN_DATA  = "/ssd-shared/julian_data/mimic/ts_train_dataset"
VAL_DATA    = "/ssd-shared/julian_data/mimic/ts_val_dataset"
TEST_DATA   = "/ssd-shared/julian_data/mimic/ts_test_dataset"
STATS_PATH  = "/ssd-shared/julian_data/mimic/event_code_stats.json"
SAVE_BASE   = "/ssd-shared/julian_output/labtop/ts_regressor"

TOKEN_DIM  = 256
N_HEADS    = 4
N_LAYERS   = 4
BATCH_SIZE = 256
LR         = 3e-4
EPOCHS     = 1
GRAD_CLIP  = 1.0
DEVICE     = "cuda"
CLASS_NAMES = ["low", "normal", "high"]


# ============================================================
# THRESHOLD LOOKUP (vectorised)
# ============================================================

def build_threshold_arrays(stats, code_id_ranges):
    """Build numpy arrays for fast vectorised z-score → class conversion."""
    max_code = max(s["code_id"] for s in stats) + 1
    means_arr = np.zeros(max_code, dtype=np.float32)
    stds_arr  = np.ones(max_code,  dtype=np.float32)
    lo_arr    = np.full(max_code, -np.inf, dtype=np.float32)
    hi_arr    = np.full(max_code,  np.inf, dtype=np.float32)

    for s in stats:
        cid = s["code_id"]
        means_arr[cid] = s["mean"] or 0.0
        stds_arr[cid]  = max(s["std"] or 1.0, 1e-3)

        rng = code_id_ranges.get(cid)
        if rng is not None:
            lo_raw = (rng["male"][0] + rng["female"][0]) / 2
            hi_raw = (rng["male"][1] + rng["female"][1]) / 2
            lo_arr[cid] = lo_raw
            hi_arr[cid] = hi_raw

    return means_arr, stds_arr, lo_arr, hi_arr


def zscore_to_class(pred_z, codes, means_arr, stds_arr, lo_arr, hi_arr):
    """
    pred_z : numpy [N]  — predicted z-scores
    codes  : numpy [N]  — target code IDs
    Returns numpy [N] with classes 0/1/2.
    """
    raw = pred_z * stds_arr[codes] + means_arr[codes]
    cls = np.ones(len(raw), dtype=np.int64)   # default: normal
    cls[raw < lo_arr[codes]] = 0              # low
    cls[raw > hi_arr[codes]] = 2              # high
    return cls


# ============================================================
# MODEL RUNNER
# ============================================================

def run_model(m, b):
    return m(
        code=b["code"], numeric_value=b["numeric_value"],
        time_delta_days=b["time_delta_days"],
        numeric_value_mask=b["numeric_value_mask"],
        static_mask=b["static_mask"],
        time_values=b["time_delta_days"],
        ts_attn_mask=b["ts_attn_mask"],
        query_idx=b["query_idx"],
    )


# ============================================================
# EVALUATION HELPER
# ============================================================

def evaluate(model, loader, means_arr, stds_arr, lo_arr, hi_arr, desc):
    model.eval()
    all_preds, all_labels = [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": []})

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            pred_z = run_model(model, batch).cpu().numpy()
            codes  = batch["target_code"].cpu().numpy()
            labels = batch["target_class"].cpu().numpy()

            preds = zscore_to_class(pred_z, codes, means_arr, stds_arr, lo_arr, hi_arr)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            for i in range(len(preds)):
                c = int(codes[i])
                by_code[c]["preds"].append(int(preds[i]))
                by_code[c]["labels"].append(int(labels[i]))

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    wt_f1    = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return acc, macro_f1, wt_f1, by_code


# ============================================================
# MAIN
# ============================================================

def main():
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(SAVE_BASE,
                            f"reg_dim{TOKEN_DIM}_h{N_HEADS}_l{N_LAYERS}_lr{LR}_{ts}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"save dir: {save_dir}")

    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    code_id_ranges = build_code_id_ranges(STATS_PATH, "mimic")
    means_arr, stds_arr, lo_arr, hi_arr = build_threshold_arrays(stats, code_id_ranges)

    collator = TSCollator(stats_path=STATS_PATH)

    train_ds = load_from_disk(TRAIN_DATA)
    val_ds   = load_from_disk(VAL_DATA)
    test_ds  = load_from_disk(TEST_DATA)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)

    model = TSRegressorModel(
        num_codes=num_codes,
        token_dim=TOKEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_params:,}")

    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.02 * total_steps)
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    wandb.init(project="labtop-ts", name=os.path.basename(save_dir), config={
        "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
        "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS,
        "task": "regression→classification", "loss": "huber",
    })

    # ---- train ----
    model.train()
    total_loss, n_steps = 0.0, 0
    pbar = tqdm(train_loader, desc="epoch 0 train")
    for batch in pbar:
        batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        pred = run_model(model, batch)
        loss = F.smooth_l1_loss(pred, batch["target_value"])

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_steps    += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        wandb.log({"train_loss_step": loss.item(), "lr": scheduler.get_last_lr()[0]})

    avg_train = total_loss / n_steps
    wandb.log({"train_loss_epoch": avg_train, "epoch": 0})
    print(f"\nepoch 0  train_loss={avg_train:.4f}")

    torch.save({
        "model": model.state_dict(), "epoch": 0,
        "cfg": {"token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS},
    }, os.path.join(save_dir, "model_epoch0.pt"))

    # ---- evaluate ----
    for split, loader in [("val", val_loader), ("test", test_loader)]:
        acc, mf1, wf1, by_code = evaluate(
            model, loader, means_arr, stds_arr, lo_arr, hi_arr, desc=f"eval {split}")

        print(f"\n=== {split} ===")
        print(f"  accuracy   : {acc:.4f}")
        print(f"  macro F1   : {mf1:.4f}")
        print(f"  weighted F1: {wf1:.4f}")

        # per-class breakdown
        all_p = np.array([p for d in by_code.values() for p in d["preds"]])
        all_l = np.array([l for d in by_code.values() for l in d["labels"]])
        for c, name in enumerate(CLASS_NAMES):
            mask = all_l == c
            if mask.sum():
                print(f"  {name:6s} acc ({mask.sum():7d} samples): {(all_p[mask]==c).mean():.4f}")

        # per-code table
        print(f"\n  per-code macro F1:")
        rows = sorted(by_code.items(),
                      key=lambda x: f1_score(x[1]["labels"], x[1]["preds"],
                                             average="macro", zero_division=0),
                      reverse=True)
        for code, data in rows:
            p = np.array(data["preds"]); l = np.array(data["labels"])
            f1  = f1_score(l, p, average="macro", zero_division=0)
            la  = (p[l==0]==0).mean() if (l==0).any() else float("nan")
            ha  = (p[l==2]==2).mean() if (l==2).any() else float("nan")
            print(f"    {code_name.get(code, code):40s}  n={len(l):6d}  f1={f1:.4f}"
                  f"  low_acc={la:.3f}  hi_acc={ha:.3f}")

        wandb.log({f"{split}_acc": acc, f"{split}_macro_f1": mf1,
                   f"{split}_weighted_f1": wf1})

    wandb.finish()
    print(f"\nsaved → {save_dir}")


if __name__ == "__main__":
    main()
