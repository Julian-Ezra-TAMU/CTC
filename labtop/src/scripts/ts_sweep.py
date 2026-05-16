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
import pandas as pd
from collections import defaultdict

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSRegressorModel
from core.utils.metrics import PerformanceEvaluator

# ============================================================
# PATHS
# ============================================================
TRAIN_DATA = "/ssd-shared/julian_data/mimic/ts_train_dataset"
VAL_DATA   = "/ssd-shared/julian_data/mimic/ts_val_dataset"
TEST_DATA  = "/ssd-shared/julian_data/mimic/ts_test_dataset"
STATS_PATH = "/ssd-shared/julian_data/mimic/event_code_stats.json"
SAVE_BASE  = "/ssd-shared/julian_output/labtop/ts_regressor"

# ============================================================
# SWEEP GRID
# ============================================================
GRID = [
    {"token_dim": dim, "lr": lr, "n_heads": 2, "n_layers": 2}
    for dim in [256]
    for lr  in [5e-5]
]

BATCH_SIZE = 256
EPOCHS     = 8
GRAD_CLIP  = 1.0
DEVICE     = "cuda"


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


def train_one(cfg, train_loader, val_loader, test_loader, collator, num_codes):
    token_dim = cfg["token_dim"]
    n_heads   = cfg["n_heads"]
    n_layers  = cfg["n_layers"]
    lr        = cfg["lr"]

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"dim{token_dim}_heads{n_heads}_layers{n_layers}_lr{lr}_bs{BATCH_SIZE}_{ts}"
    save_dir = os.path.join(SAVE_BASE, run_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"RUN: {run_name}")
    print(f"{'='*60}")

    model = TSRegressorModel(
        num_codes=num_codes,
        token_dim=token_dim,
        n_heads=n_heads,
        n_layers=n_layers,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn   = nn.HuberLoss()

    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    wandb.init(project="labtop-ts", name=run_name, config={
        "token_dim": token_dim, "n_heads": n_heads, "n_layers": n_layers,
        "batch_size": BATCH_SIZE, "lr": lr, "epochs": EPOCHS,
    }, reinit=True)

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
            pbar.set_postfix(loss=f"{step_loss:.4f}")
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
                val_loss += loss_fn(run_model(model, batch), batch["target_value"]).item()
                n_val    += 1

        avg_val = val_loss / n_val
        wandb.log({"val_loss": avg_val, "epoch": epoch})
        print(f"epoch {epoch}  train={avg_train:.4f}  val={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            ckpt_path = os.path.join(save_dir, "best_model.pt")
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_loss": avg_val, "cfg": cfg}, ckpt_path)
            print(f"  saved -> {ckpt_path}")

    # ---- test ----
    ckpt = torch.load(os.path.join(save_dir, "best_model.pt"), map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    evaluator = PerformanceEvaluator()
    by_code   = defaultdict(lambda: {"preds": [], "targets": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            preds = run_model(model, batch)
            for i in range(len(preds)):
                code     = int(batch["target_code"][i])
                pred_raw = preds[i].item() * collator.stds[code] + collator.means[code]
                by_code[code]["preds"].append(pred_raw)
                by_code[code]["targets"].append(batch["target_value_raw"][i].item())

    rows = []
    for code, data in by_code.items():
        count, _, _, mae, nmae, smape = evaluator.calculate_metrics(data["targets"], data["preds"])
        rows.append({"code": code, "count": count, "mae": mae, "nmae": nmae, "smape": smape})

    df    = pd.DataFrame(rows).dropna(subset=["nmae", "smape"])
    total = df["count"].sum()
    w_nmae  = (df["count"] * df["nmae"]).sum()  / total
    w_smape = (df["count"] * df["smape"]).sum() / total

    print(f"\n=== test results ===")
    print(f"  weighted NMAE  : {w_nmae:.4f}")
    print(f"  weighted SMAPE : {w_smape:.4f}%")
    wandb.log({"test_nmae": w_nmae, "test_smape": w_smape})
    wandb.finish()

    return {"run": run_name, "best_val": best_val_loss,
            "test_nmae": w_nmae, "test_smape": w_smape, **cfg}


def main():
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

    summary = []
    for i, cfg in enumerate(GRID):
        print(f"\n[{i+1}/{len(GRID)}] config: {cfg}")
        result = train_one(cfg, train_loader, val_loader, test_loader, collator, num_codes)
        summary.append(result)

    print("\n\n" + "="*60)
    print("SWEEP SUMMARY")
    print("="*60)
    df = pd.DataFrame(summary)[["token_dim", "n_layers", "lr", "best_val", "test_nmae", "test_smape"]]
    print(df.sort_values("test_nmae").to_string(index=False))


if __name__ == "__main__":
    main()
