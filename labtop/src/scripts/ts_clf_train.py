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
from collections import defaultdict  # used in by_code aggregation
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

# ============================================================
# CONFIG
# ============================================================
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--data", choices=["mimic", "eicu"], default="mimic")
_parser.add_argument("--seed", type=int, default=42)
_args, _ = _parser.parse_known_args()

_DATASET_DIRS = {
    "mimic": "/ssd-shared/julian_data/mimic/updated",
    "eicu":  "/ssd-shared/julian_data/eicu/updated",
}
_DIR = _DATASET_DIRS[_args.data]

TRAIN_DATA  = f"{_DIR}/ts_train_dataset"
VAL_DATA    = f"{_DIR}/ts_val_dataset"
TEST_DATA   = f"{_DIR}/ts_test_dataset"
STATS_PATH  = f"{_DIR}/event_code_stats.json"
SAVE_BASE   = f"/ssd-shared/julian_output/labtop/ts_classifier/{_args.data}"

TOKEN_DIM   = 256
N_HEADS     = 2
N_LAYERS    = 2
N_CLASSES   = 3
BATCH_SIZE  = 256
LR          = 3e-4
EPOCHS      = 15
GRAD_CLIP   = 1.0
SEED        = _args.seed
DEVICE      = "cuda"


# ============================================================
# HELPERS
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
        target_code=b["target_code"],
    )


# ============================================================
# MAIN
# ============================================================
def main():
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    save_dir = os.path.join(
        SAVE_BASE,
        f"clf_dim{TOKEN_DIM}_h{N_HEADS}_l{N_LAYERS}_lr{LR}_bs{BATCH_SIZE}_seed{SEED}_{ts}"
    )
    os.makedirs(save_dir, exist_ok=True)
    print(f"save dir: {save_dir}")

    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    print(f"num_codes: {num_codes}")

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

    model = TSClassifierModel(
        num_codes=num_codes,
        token_dim=TOKEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        n_classes=N_CLASSES,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_params:,}")

    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.02 * total_steps)  # 2% warmup ≈ half an epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    wandb.init(project="labtop-ts",
               name=f"{_args.data}_{os.path.basename(save_dir)}",
               config={
        "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
        "n_classes": N_CLASSES, "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS,
        "seed": SEED, "task": "classification", "loss": "cross_entropy",
    })

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # ---- train ----
        model.train()
        total_loss, n_steps = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch} train")
        for batch in pbar:
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            logits = run_model(model, batch)
            loss   = F.cross_entropy(logits, batch["target_class"])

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
        wandb.log({"train_loss_epoch": avg_train, "epoch": epoch})

        # ---- validate ----
        model.eval()
        val_loss, correct, total_n = 0.0, 0, 0
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                logits = run_model(model, batch)
                val_loss += F.cross_entropy(logits, batch["target_class"]).item()
                preds    = logits.argmax(dim=-1)
                correct  += (preds == batch["target_class"]).sum().item()
                total_n  += len(preds)
                val_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
                val_labels.append(batch["target_class"].cpu().numpy())

        avg_val  = val_loss / len(val_loader)
        val_acc  = correct / total_n
        val_probs_np  = np.concatenate(val_probs)
        val_labels_np = np.concatenate(val_labels)
        try:
            val_auc = roc_auc_score(val_labels_np, val_probs_np, multi_class="ovr", average="macro")
        except ValueError:
            val_auc = float("nan")
        wandb.log({"val_loss": avg_val, "val_acc": val_acc, "val_auc": val_auc, "epoch": epoch})
        print(f"epoch {epoch}  train={avg_train:.4f}  val_loss={avg_val:.4f}  val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = os.path.join(save_dir, "best_model.pt")
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": avg_val,
                "cfg": {
                    "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
                    "n_classes": N_CLASSES,
                },
            }, ckpt_path)
            print(f"  saved -> {ckpt_path}  (val_acc={val_acc:.4f})")

    # ---- test evaluation ----
    ckpt = torch.load(os.path.join(save_dir, "best_model.pt"), map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            logits = run_model(model, batch)
            preds  = logits.argmax(dim=-1)
            all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
            for i in range(len(preds)):
                code = int(batch["target_code"][i])
                p    = int(preds[i].item())
                l    = int(batch["target_class"][i].item())
                by_code[code]["preds"].append(p)
                by_code[code]["labels"].append(l)
                all_preds.append(p)
                all_labels.append(l)
    all_probs = np.concatenate(all_probs)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc         = accuracy_score(all_labels, all_preds)
    macro_f1    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    try:
        test_auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except (ValueError, TypeError):
        test_auc = float("nan")

    print(f"\n=== test results ===")
    print(f"  accuracy   : {acc:.4f}")
    print(f"  macro F1   : {macro_f1:.4f}")
    print(f"  weighted F1: {weighted_f1:.4f}")
    print(f"  macro AUC  : {test_auc:.4f}")

    for c, name in enumerate(["low", "normal", "high"]):
        mask = all_labels == c
        if mask.sum() > 0:
            class_acc = (all_preds[mask] == c).mean()
            print(f"  {name:6s} acc ({mask.sum():6d} samples): {class_acc:.4f}")

    wandb.log({"test_acc": acc, "test_macro_f1": macro_f1, "test_weighted_f1": weighted_f1, "test_auc": test_auc})
    wandb.finish()


if __name__ == "__main__":
    main()
