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
from core.models.ts_model import TSClassifierModel

# ============================================================
# CONFIG
# ============================================================
TRAIN_DATA  = "/ssd-shared/julian_data/mimic/ts_train_dataset"
VAL_DATA    = "/ssd-shared/julian_data/mimic/ts_val_dataset"
TEST_DATA   = "/ssd-shared/julian_data/mimic/ts_test_dataset"
STATS_PATH  = "/ssd-shared/julian_data/mimic/event_code_stats.json"
SAVE_BASE   = "/ssd-shared/julian_output/labtop/ts_classifier"

TOKEN_DIM   = 256
N_HEADS     = 2
N_LAYERS    = 2
N_CLASSES   = 3
BATCH_SIZE  = 256
LR          = 3e-4
EPOCHS      = 15
GRAD_CLIP   = 1.0
DEVICE      = "cuda"


# ============================================================
# HELPERS
# ============================================================

def ordinal_loss(logits, labels, target_codes, per_code_pw):
    """CORAL loss with per-code pos_weight to fix per-lab class collapse."""
    k = logits.size(-1)
    targets = torch.stack([(labels > j).float() for j in range(k)], dim=1)
    pw = per_code_pw[target_codes]  # [batch, k]
    # Manual numerically-stable BCE to support per-sample pos_weight
    loss = -(pw * targets * F.logsigmoid(logits) + (1 - targets) * F.logsigmoid(-logits))
    return loss.mean()


def predict_class(logits):
    """Convert CORAL logits → predicted class in {0, 1, 2}."""
    return (torch.sigmoid(logits) > 0.5).sum(dim=-1)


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
    save_dir = os.path.join(
        SAVE_BASE,
        f"clf_dim{TOKEN_DIM}_h{N_HEADS}_l{N_LAYERS}_lr{LR}_bs{BATCH_SIZE}_{ts}"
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

    # Compute per-code class distribution for per-lab pos_weights
    print("Computing per-code class distribution for pos_weights...")
    _sample_loader = DataLoader(train_ds.select(range(min(50000, len(train_ds)))),
                                batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=4, collate_fn=collator,
                                multiprocessing_context="spawn")
    code_class_counts = defaultdict(lambda: torch.zeros(N_CLASSES))
    for _b in _sample_loader:
        codes_batch  = _b["target_code"].tolist()
        classes_batch = _b["target_class"].tolist()
        for code, cls in zip(codes_batch, classes_batch):
            code_class_counts[code][cls] += 1

    max_code_id = max(code_class_counts.keys()) + 1
    per_code_pw = torch.ones(max_code_id, N_CLASSES - 1)
    for code, counts in code_class_counts.items():
        for j in range(N_CLASSES - 1):
            n_neg = counts[:j+1].sum().clamp(min=1)
            n_pos = counts[j+1:].sum().clamp(min=1)
            per_code_pw[code, j] = (n_neg / n_pos).clamp(0.1, 10.0)
    per_code_pw = per_code_pw.to(DEVICE)

    print(f"per-code pos_weight table (code → [task0_pw, task1_pw]):")
    for code in sorted(code_class_counts.keys()):
        counts = code_class_counts[code]
        pw = per_code_pw[code].tolist()
        print(f"  code {code:3d}: counts={counts.long().tolist()}  pw={[f'{p:.2f}' for p in pw]}")

    wandb.init(project="labtop-ts", name=os.path.basename(save_dir), config={
        "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
        "n_classes": N_CLASSES, "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS,
        "task": "classification", "loss": "coral_ordinal_per_code_weighted",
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
            loss   = ordinal_loss(logits, batch["target_class"], batch["target_code"], per_code_pw)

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
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                logits = run_model(model, batch)
                val_loss += ordinal_loss(logits, batch["target_class"], batch["target_code"], per_code_pw).item()
                preds    = predict_class(logits)
                correct  += (preds == batch["target_class"]).sum().item()
                total_n  += len(preds)

        avg_val = val_loss / len(val_loader)
        val_acc = correct / total_n
        wandb.log({"val_loss": avg_val, "val_acc": val_acc, "epoch": epoch})
        print(f"epoch {epoch}  train={avg_train:.4f}  val_loss={avg_val:.4f}  val_acc={val_acc:.4f}")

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

    all_preds, all_labels = [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            preds = predict_class(run_model(model, batch))
            for i in range(len(preds)):
                code = int(batch["target_code"][i])
                p    = int(preds[i].item())
                l    = int(batch["target_class"][i].item())
                by_code[code]["preds"].append(p)
                by_code[code]["labels"].append(l)
                all_preds.append(p)
                all_labels.append(l)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc         = accuracy_score(all_labels, all_preds)
    macro_f1    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    print(f"\n=== test results ===")
    print(f"  accuracy   : {acc:.4f}")
    print(f"  macro F1   : {macro_f1:.4f}")
    print(f"  weighted F1: {weighted_f1:.4f}")

    for c, name in enumerate(["low", "normal", "high"]):
        mask = all_labels == c
        if mask.sum() > 0:
            class_acc = (all_preds[mask] == c).mean()
            print(f"  {name:6s} acc ({mask.sum():6d} samples): {class_acc:.4f}")

    wandb.log({"test_acc": acc, "test_macro_f1": macro_f1, "test_weighted_f1": weighted_f1})
    wandb.finish()


if __name__ == "__main__":
    main()
