import sys
import os

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

TEST_DATA  = f"{DATA_ROOT}/mimic/ts_test_dataset"
STATS_PATH = f"{DATA_ROOT}/mimic/event_code_stats.json"
CKPT_PATH  = f"{OUTPUT_ROOT}/labtop/ts_classifier/clf_dim256_h2_l2_lr0.0003_bs256_20260514_005625/best_model.pt"
SAVE_JSON  = f"{OUTPUT_ROOT}/labtop/ts_clf_metrics.json"

BATCH_SIZE    = 256
MAX_SAMPLES   = None
DEVICE        = "cuda"
CLASS_NAMES   = ["low", "normal", "high"]
EXCLUDE_CODES = set()   # add code IDs here to skip specific labs


def predict_class(logits):
    return (torch.sigmoid(logits) > 0.5).sum(dim=-1)


def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    collator = TSCollator(stats_path=STATS_PATH)
    test_ds  = load_from_disk(TEST_DATA)
    if MAX_SAMPLES and len(test_ds) > MAX_SAMPLES:
        test_ds = test_ds.select(range(MAX_SAMPLES))
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, collate_fn=collator)
    print(f"test examples: {len(test_ds)}")

    ckpt      = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg       = ckpt.get("cfg", {})
    token_dim = cfg.get("token_dim", 256)
    n_heads   = cfg.get("n_heads",   2)
    n_layers  = cfg.get("n_layers",  2)
    n_classes = cfg.get("n_classes", 3)
    print(f"checkpoint  epoch={ckpt['epoch']}  val_acc={ckpt.get('val_acc', float('nan')):.4f}")
    print(f"model config: token_dim={token_dim}  n_heads={n_heads}  n_layers={n_layers}  n_classes={n_classes}")

    model = TSClassifierModel(
        num_codes=num_codes,
        token_dim=token_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        n_classes=n_classes,
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    all_preds, all_labels = [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": [], "values": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="evaluating"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            logits = model(
                code=batch["code"], numeric_value=batch["numeric_value"],
                time_delta_days=batch["time_delta_days"],
                numeric_value_mask=batch["numeric_value_mask"],
                static_mask=batch["static_mask"],
                time_values=batch["time_delta_days"],
                ts_attn_mask=batch["ts_attn_mask"],
                query_idx=batch["query_idx"],
                target_code=batch["target_code"],
            )
            preds = predict_class(logits)
            for i in range(len(preds)):
                code = int(batch["target_code"][i])
                if code in EXCLUDE_CODES:
                    continue
                p    = int(preds[i].item())
                l    = int(batch["target_class"][i].item())
                by_code[code]["preds"].append(p)
                by_code[code]["labels"].append(l)
                by_code[code]["values"].append(batch["target_value_raw"][i].item())
                all_preds.append(p)
                all_labels.append(l)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ---- overall metrics ----
    acc         = accuracy_score(all_labels, all_preds)
    macro_f1    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    excluded_names = [code_name.get(c, str(c)) for c in sorted(EXCLUDE_CODES)]
    print(f"\n[NOTE] Excluded corrupted codes: {sorted(EXCLUDE_CODES)} ({', '.join(excluded_names)})")
    print(f"\n=== overall test results (excluding corrupted codes) ===")
    print(f"  accuracy      : {acc:.4f}")
    print(f"  macro F1      : {macro_f1:.4f}")
    print(f"  weighted F1   : {weighted_f1:.4f}")

    # ---- per-class stats ----
    print(f"\n  per-class breakdown:")
    for c, name in enumerate(CLASS_NAMES):
        mask = all_labels == c
        n    = mask.sum()
        if n == 0:
            continue
        class_acc = (all_preds[mask] == c).mean()
        class_f1  = f1_score(all_labels == c, all_preds == c, zero_division=0)
        print(f"    {name:6s} — support={n:6d}  acc={class_acc:.4f}  F1={class_f1:.4f}")

    # ---- confusion matrix ----
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    print(f"\n  confusion matrix (rows=true, cols=pred):")
    print(f"              {' '.join(f'{n:>8s}' for n in CLASS_NAMES)}")
    for i, row_name in enumerate(CLASS_NAMES):
        row_total = cm[i].sum()
        pcts = [f"{v/row_total*100:7.1f}%" if row_total > 0 else "     n/a" for v in cm[i]]
        print(f"  true {row_name:6s}  {'  '.join(pcts)}")

    # ---- majority baseline ----
    maj_class = int(np.bincount(all_labels).argmax())
    maj_acc   = (all_labels == maj_class).mean()
    print(f"\n  majority-class baseline (always predict '{CLASS_NAMES[maj_class]}'): acc={maj_acc:.4f}")

    # ---- per-code table ----
    rows = []
    for code, data in by_code.items():
        p = np.array(data["preds"])
        l = np.array(data["labels"])
        name    = code_name.get(code, str(code))
        cod_acc = accuracy_score(l, p)
        cod_f1  = f1_score(l, p, average="macro", zero_division=0)
        low_acc = (p[l == 0] == 0).mean() if (l == 0).any() else float("nan")
        hi_acc  = (p[l == 2] == 2).mean() if (l == 2).any() else float("nan")
        rows.append({
            "name":     name,
            "count":    len(l),
            "acc":      cod_acc,
            "macro_f1": cod_f1,
            "low_acc":  low_acc,
            "hi_acc":   hi_acc,
        })

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 50)

    print(f"\n=== per-code results ===")
    print(df[["name", "count", "acc", "macro_f1", "low_acc", "hi_acc"]].to_string(index=False))

    out = {
        "overall": {"accuracy": float(acc), "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1)},
        "per_lab": {r["name"]: {k: (None if isinstance(v, float) and np.isnan(v) else float(v))
                                for k, v in r.items() if k != "name"}
                    for r in rows},
    }
    with open(SAVE_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved → {SAVE_JSON}")


if __name__ == "__main__":
    main()
