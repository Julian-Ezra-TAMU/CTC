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
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSRegressorModel

# ============================================================
# CONFIG — update CKPT_PATH after ts_reg_train.py finishes
# ============================================================
TRAIN_DATA  = "/ssd-shared/julian_data/mimic/updated/ts_train_dataset"
VAL_DATA    = "/ssd-shared/julian_data/mimic/updated/ts_val_dataset"
TEST_DATA   = "/ssd-shared/julian_data/mimic/updated/ts_test_dataset"
STATS_PATH  = "/ssd-shared/julian_data/mimic/updated/event_code_stats.json"
CKPT_PATH   = "/ssd-shared/julian_output/labtop/ts_regressor_updated/dim256_heads4_layers4_bs256_lr0.0003_20260515_013615/best_model.pt"
SAVE_DIR    = "/ssd-shared/julian_output/labtop/ts_regressor_updated"
METRICS_JSON = "/ssd-shared/julian_output/labtop/ts_clf_metrics.json"

BATCH_SIZE    = 512
THRESH_LR     = 1e-2
THRESH_EPOCHS = 200
MINI_BATCH    = 4096
DEVICE        = "cuda"
CLASS_NAMES   = ["low", "normal", "high"]


# ============================================================
# PER-CODE ORDINAL THRESHOLDS
# ============================================================

class PerCodeThresholds(nn.Module):
    """
    Two learnable z-score cutoffs per lab code: alpha (low|normal) and beta (normal|high).
    beta = alpha + softplus(log_gap) enforces alpha < beta at all times.

    Forward returns CORAL-style cumulative logits [B, 2]:
      logit0 = alpha[code] - z  (log-odds that y <= low)
      logit1 = beta[code]  - z  (log-odds that y <= normal)
    Prediction: (sigmoid(logits) > 0.5).sum(-1) → 0, 1, or 2.
    """
    def __init__(self, num_codes):
        super().__init__()
        self.alpha   = nn.Embedding(num_codes, 1)
        self.log_gap = nn.Embedding(num_codes, 1)
        nn.init.constant_(self.alpha.weight,   -1.0)
        nn.init.constant_(self.log_gap.weight,  0.693)  # softplus(0.693) ≈ 1.0 → beta ≈ 0.0

    def thresholds(self, codes):
        a = self.alpha(codes).squeeze(-1)
        b = a + F.softplus(self.log_gap(codes).squeeze(-1))
        return a, b

    def forward(self, z, codes):
        a, b = self.thresholds(codes)
        return torch.stack([a - z, b - z], dim=-1)


def ordinal_loss(logits, labels):
    k = logits.size(-1)
    targets = torch.stack([(labels > j).float() for j in range(k)], dim=1)
    return F.binary_cross_entropy_with_logits(logits, targets)


def predict(logits):
    return (torch.sigmoid(logits) > 0.5).sum(dim=-1)


# ============================================================
# BACKBONE INFERENCE (frozen, cached)
# ============================================================

@torch.no_grad()
def collect_predictions(model, loader, device):
    all_z, all_codes, all_labels = [], [], []
    model.eval()
    for batch in tqdm(loader, desc="inference"):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        z = model(
            code=batch["code"], numeric_value=batch["numeric_value"],
            time_delta_days=batch["time_delta_days"],
            numeric_value_mask=batch["numeric_value_mask"],
            static_mask=batch["static_mask"],
            time_values=batch["time_delta_days"],
            ts_attn_mask=batch["ts_attn_mask"],
            query_idx=batch["query_idx"],
        )
        all_z.append(z.cpu())
        all_codes.append(batch["target_code"].cpu())
        all_labels.append(batch["target_class"].cpu())
    return torch.cat(all_z), torch.cat(all_codes), torch.cat(all_labels)


# ============================================================
# EVALUATION
# ============================================================

def evaluate(thresh_model, z, codes, labels, code_name, split):
    thresh_model.eval()
    with torch.no_grad():
        logits = thresh_model(z, codes)
        preds  = predict(logits).numpy()
    labels = labels.numpy()
    codes  = codes.numpy()

    acc = accuracy_score(labels, preds)
    mf1 = f1_score(labels, preds, average="macro",    zero_division=0)
    wf1 = f1_score(labels, preds, average="weighted", zero_division=0)

    print(f"\n=== {split} ===")
    print(f"  accuracy   : {acc:.4f}")
    print(f"  macro F1   : {mf1:.4f}")
    print(f"  weighted F1: {wf1:.4f}")

    print(f"\n  per-class accuracy:")
    for c, name in enumerate(CLASS_NAMES):
        mask = labels == c
        if mask.sum():
            print(f"    {name:6s} ({mask.sum():7d} samples): {(preds[mask]==c).mean():.4f}")

    by_code = defaultdict(lambda: {"preds": [], "labels": []})
    for p, l, c in zip(preds, labels, codes):
        by_code[int(c)]["preds"].append(int(p))
        by_code[int(c)]["labels"].append(int(l))

    rows = sorted(by_code.items(),
                  key=lambda x: f1_score(x[1]["labels"], x[1]["preds"],
                                         average="macro", zero_division=0),
                  reverse=True)
    print(f"\n  per-code macro F1:")
    per_lab = {}
    for code, data in rows:
        p  = np.array(data["preds"]); l = np.array(data["labels"])
        f1 = f1_score(l, p, average="macro", zero_division=0)
        ca = accuracy_score(l, p)
        la = float((p[l == 0] == 0).mean()) if (l == 0).any() else float("nan")
        ha = float((p[l == 2] == 2).mean()) if (l == 2).any() else float("nan")
        name = code_name.get(code, str(code))
        print(f"    {name:40s}  n={len(l):6d}  f1={f1:.4f}"
              f"  low_acc={la:.3f}  hi_acc={ha:.3f}")
        per_lab[name] = {"count": len(l), "acc": float(ca),
                         "macro_f1": float(f1), "low_acc": la, "hi_acc": ha}

    return acc, mf1, wf1, per_lab


# ============================================================
# MAIN
# ============================================================

def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    collator     = TSCollator(stats_path=STATS_PATH)
    train_ds     = load_from_disk(TRAIN_DATA)
    val_ds       = load_from_disk(VAL_DATA)
    test_ds      = load_from_disk(TEST_DATA)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)

    # ---- load frozen backbone ----
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg  = ckpt.get("cfg", {})
    backbone = TSRegressorModel(
        num_codes=num_codes,
        token_dim=cfg.get("token_dim", 256),
        n_heads=cfg.get("n_heads",   4),
        n_layers=cfg.get("n_layers", 4),
    ).to(DEVICE)
    backbone.load_state_dict(ckpt["model"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    print(f"loaded backbone  epoch={ckpt['epoch']}")

    # ---- cache z-score predictions (GPU → CPU) ----
    print("\nCollecting z-scores...")
    train_z, train_codes, train_labels = collect_predictions(backbone, train_loader, DEVICE)
    val_z,   val_codes,   val_labels   = collect_predictions(backbone, val_loader,   DEVICE)
    test_z,  test_codes,  test_labels  = collect_predictions(backbone, test_loader,  DEVICE)
    print(f"cached: train={len(train_z)}  val={len(val_z)}  test={len(test_z)}")

    # ---- train per-code thresholds on CPU (cached tensors, fast) ----
    thresh_model = PerCodeThresholds(num_codes)
    optimizer    = torch.optim.Adam(thresh_model.parameters(), lr=THRESH_LR)
    indices      = torch.randperm(len(train_z))

    print(f"\nTraining per-code thresholds ({THRESH_EPOCHS} epochs)...")
    for epoch in range(THRESH_EPOCHS):
        thresh_model.train()
        total_loss, n = 0.0, 0
        for i in range(0, len(train_z), MINI_BATCH):
            idx    = indices[i:i + MINI_BATCH]
            logits = thresh_model(train_z[idx], train_codes[idx])
            loss   = ordinal_loss(logits, train_labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            n          += len(idx)
        indices = torch.randperm(len(train_z))
        if (epoch + 1) % 20 == 0:
            val_logits = thresh_model(val_z, val_codes)
            val_preds  = predict(val_logits).numpy()
            val_mf1    = f1_score(val_labels.numpy(), val_preds, average="macro", zero_division=0)
            print(f"  epoch {epoch+1:3d}  train_loss={total_loss/n:.4f}  val_macro_f1={val_mf1:.4f}")

    # ---- save thresholds ----
    thresh_path = os.path.join(SAVE_DIR, "per_code_thresholds.pt")
    torch.save({"thresholds": thresh_model.state_dict(), "num_codes": num_codes}, thresh_path)
    print(f"\nthresholds saved → {thresh_path}")

    # ---- final evaluation ----
    evaluate(thresh_model, val_z,  val_codes,  val_labels,  code_name, "val")
    test_acc, test_mf1, test_wf1, per_lab = evaluate(
        thresh_model, test_z, test_codes, test_labels, code_name, "test"
    )

    # ---- save metrics JSON for compare_models.py ----
    out = {
        "overall": {
            "accuracy":    float(test_acc),
            "macro_f1":    float(test_mf1),
            "weighted_f1": float(test_wf1),
        },
        "per_lab": per_lab,
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nmetrics saved → {METRICS_JSON}")


if __name__ == "__main__":
    main()
