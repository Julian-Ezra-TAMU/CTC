import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm
from datetime import datetime
from transformers import get_cosine_schedule_with_warmup
import wandb

from collections import defaultdict
from core.data.ts_collate import TSCollator
from core.models.ts_model import TSRegressorModel
from core.utils.metrics import PerformanceEvaluator

# ============================================================
# CONFIG
# ============================================================
TRAIN_DATA   = "/ssd-shared/julian_data/mimic/updated/ts_train_dataset"
VAL_DATA     = "/ssd-shared/julian_data/mimic/updated/ts_val_dataset"
TEST_DATA    = "/ssd-shared/julian_data/mimic/updated/ts_test_dataset"
STATS_PATH   = "/ssd-shared/julian_data/mimic/updated/event_code_stats.json"
SAVE_BASE    = "/ssd-shared/julian_output/labtop/ts_regressor_updated"

TOKEN_DIM    = 256
N_HEADS      = 4
N_LAYERS     = 4
WINDOW_SIZE  = None
BATCH_SIZE   = 256   # total across all GPUs
LR           = 3e-4
EPOCHS       = 15
GRAD_CLIP    = 1.0
DEVICE       = "cuda"

# ============================================================
# MAIN
# ============================================================
def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    SAVE_DIR = os.path.join(
        SAVE_BASE,
        f"dim{TOKEN_DIM}_heads{N_HEADS}_layers{N_LAYERS}_bs{BATCH_SIZE}_lr{LR}_{ts}"
    )
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"save dir: {SAVE_DIR}")

    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    print(f"num_codes: {num_codes}")

    train_ds = load_from_disk(TRAIN_DATA)
    val_ds   = load_from_disk(VAL_DATA)
    test_ds  = load_from_disk(TEST_DATA)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    collator = TSCollator(stats_path=STATS_PATH)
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
        window_size=WINDOW_SIZE,
    )

    n_gpus = torch.cuda.device_count()
    print(f"GPUs available: {n_gpus}")
    model = model.to(DEVICE)
    if n_gpus > 1:
        model = nn.DataParallel(model)
        print(f"using DataParallel across {n_gpus} GPUs")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn   = nn.HuberLoss()

    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    wandb.init(project="labtop-ts", name="ts_regressor", config={
        "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
        "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS, "n_gpus": n_gpus,
    })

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

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        # ---- train ----
        model.train()
        total_loss, n_steps = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch} train")
        for batch in pbar:
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            pred = run_model(model, batch)
            loss = loss_fn(pred, batch["target_value"])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            step_loss = loss.item()
            total_loss += step_loss
            n_steps    += 1
            pbar.set_postfix(loss=step_loss)
            wandb.log({"train_loss_step": step_loss, "lr": scheduler.get_last_lr()[0]})

        avg_train = total_loss / n_steps
        wandb.log({"train_loss_epoch": avg_train, "epoch": epoch})

        # ---- validate ----
        model.eval()
        val_loss, n_val = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                pred = run_model(model, batch)
                val_loss += loss_fn(pred, batch["target_value"]).item()
                n_val    += 1

        avg_val = val_loss / n_val
        wandb.log({"val_loss": avg_val, "epoch": epoch})
        print(f"epoch {epoch}  train={avg_train:.4f}  val={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            ckpt_path = os.path.join(SAVE_DIR, "best_model.pt")
            module = model.module if isinstance(model, nn.DataParallel) else model
            torch.save({"model": module.state_dict(), "epoch": epoch,
                        "val_loss": avg_val,
                        "cfg": {"token_dim": TOKEN_DIM, "n_heads": N_HEADS,
                                "n_layers": N_LAYERS}}, ckpt_path)
            print(f"  saved -> {ckpt_path}")

    # ---- test evaluation (load best checkpoint) ----
    ckpt = torch.load(os.path.join(SAVE_DIR, "best_model.pt"), map_location=DEVICE)
    module = model.module if isinstance(model, nn.DataParallel) else model
    module.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint (epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f})")

    model.eval()
    by_code = defaultdict(lambda: {"preds": [], "targets": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            preds = run_model(model, batch)
            for i in range(len(preds)):
                code = int(batch["target_code"][i])
                pred_raw = preds[i].item() * collator.stds[code] + collator.means[code]
                by_code[code]["preds"].append(pred_raw)
                by_code[code]["targets"].append(batch["target_value_raw"][i].item())

    evaluator = PerformanceEvaluator()
    rows = []
    for code, data in by_code.items():
        count, min_v, max_v, mae, nmae, smape = evaluator.calculate_metrics(
            data["targets"], data["preds"]
        )
        rows.append({"code": code, "count": count, "mae": mae, "nmae": nmae, "smape": smape})

    import pandas as pd
    df = pd.DataFrame(rows).dropna(subset=["nmae", "smape"])
    total = df["count"].sum()
    weighted_nmae  = (df["count"] * df["nmae"]).sum()  / total
    weighted_smape = (df["count"] * df["smape"]).sum() / total

    print(f"\n=== test results ===")
    print(f"  codes evaluated : {len(df)}")
    print(f"  total samples   : {total}")
    print(f"  weighted NMAE   : {weighted_nmae:.4f}")
    print(f"  weighted SMAPE  : {weighted_smape:.4f}%")
    wandb.log({"test_nmae": weighted_nmae, "test_smape": weighted_smape})

    print("\n=== sample predictions ===")
    batch = next(iter(test_loader))
    batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    with torch.no_grad():
        sample_preds = run_model(model, batch)
    for i in range(min(10, len(sample_preds))):
        code = int(batch["target_code"][i])
        pred_raw = sample_preds[i].item() * collator.stds[code] + collator.means[code]
        print(f"  pred={pred_raw:.4f}  target={batch['target_value_raw'][i].item():.4f}")

    wandb.finish()


if __name__ == "__main__":
    main()
