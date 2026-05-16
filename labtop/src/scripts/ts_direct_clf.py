"""
Apply clinical reference ranges directly to regression predictions.
No threshold training needed — classify pred_raw as low/normal/high using
the same ranges that were used to build target_class labels in TSCollator.
"""
import sys
import os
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
from core.models.ts_model import TSRegressorModel

TEST_DATA    = "/ssd-shared/julian_data/mimic/updated/ts_test_dataset"
STATS_PATH   = "/ssd-shared/julian_data/mimic/updated/event_code_stats.json"
CKPT_PATH    = "/ssd-shared/julian_output/labtop/ts_regressor_updated/dim256_heads4_layers4_bs256_lr0.0003_20260515_013615/best_model.pt"
METRICS_JSON = "/ssd-shared/julian_output/labtop/ts_clf_metrics.json"

BATCH_SIZE  = 512
DEVICE      = "cuda"
CLASS_NAMES = ["low", "normal", "high"]


def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    collator = TSCollator(stats_path=STATS_PATH)

    test_ds = load_from_disk(TEST_DATA)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, collate_fn=collator,
                             multiprocessing_context="spawn", persistent_workers=True)
    print(f"test examples: {len(test_ds)}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg  = ckpt.get("cfg", {})
    model = TSRegressorModel(
        num_codes=num_codes,
        token_dim=cfg.get("token_dim", 256),
        n_heads=cfg.get("n_heads",   4),
        n_layers=cfg.get("n_layers", 4),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded checkpoint  epoch={ckpt['epoch']}  val_loss={ckpt.get('val_loss', float('nan')):.4f}")

    all_preds, all_labels = [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="evaluating"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            z_preds = model(
                code=batch["code"], numeric_value=batch["numeric_value"],
                time_delta_days=batch["time_delta_days"],
                numeric_value_mask=batch["numeric_value_mask"],
                static_mask=batch["static_mask"],
                time_values=batch["time_delta_days"],
                ts_attn_mask=batch["ts_attn_mask"],
                query_idx=batch["query_idx"],
            )

            for i in range(len(z_preds)):
                code     = int(batch["target_code"][i])
                pred_raw = z_preds[i].item() * collator.stds[code] + collator.means[code]
                true_cls = int(batch["target_class"][i].item())

                # classify using the same collator._severity used for ground truth
                # sex is unknown at inference — use None (averages male/female ranges)
                pred_cls = collator._severity(pred_raw, code, sex=None)

                all_preds.append(pred_cls)
                all_labels.append(true_cls)
                by_code[code]["preds"].append(pred_cls)
                by_code[code]["labels"].append(true_cls)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    wt_f1    = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    print(f"\n=== direct classification results (clinical reference ranges) ===")
    print(f"  accuracy      : {acc:.4f}")
    print(f"  macro F1      : {macro_f1:.4f}   (LabTOP baseline: 0.7718)")
    print(f"  weighted F1   : {wt_f1:.4f}   (LabTOP baseline: 0.7813)")

    print(f"\n  per-class breakdown:")
    for c, name in enumerate(CLASS_NAMES):
        mask = all_labels == c
        n = mask.sum()
        if n == 0: continue
        cls_acc = (all_preds[mask] == c).mean()
        cls_f1  = f1_score(all_labels == c, all_preds == c, zero_division=0)
        print(f"    {name:6s} — support={n:7d}  acc={cls_acc:.4f}  F1={cls_f1:.4f}")

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    print(f"\n  confusion matrix (rows=true, cols=pred):")
    print(f"              {'  '.join(f'{n:>8s}' for n in CLASS_NAMES)}")
    for i, row_name in enumerate(CLASS_NAMES):
        row_total = cm[i].sum()
        pcts = [f"{v/row_total*100:7.1f}%" if row_total > 0 else "     n/a" for v in cm[i]]
        print(f"  true {row_name:6s}  {'  '.join(pcts)}")

    maj_class = int(np.bincount(all_labels).argmax())
    print(f"\n  majority-class baseline (always 'normal'): acc={( all_labels == maj_class).mean():.4f}")

    # per-code table
    rows = []
    for code, data in by_code.items():
        p = np.array(data["preds"]); l = np.array(data["labels"])
        name    = code_name.get(code, str(code))
        cod_f1  = f1_score(l, p, average="macro", zero_division=0)
        cod_acc = accuracy_score(l, p)
        low_acc = float((p[l == 0] == 0).mean()) if (l == 0).any() else float("nan")
        hi_acc  = float((p[l == 2] == 2).mean()) if (l == 2).any() else float("nan")
        rows.append({"name": name, "count": len(l), "acc": cod_acc,
                     "macro_f1": cod_f1, "low_acc": low_acc, "hi_acc": hi_acc})

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 50)
    print(f"\n=== per-code results ===")
    print(df[["name", "count", "acc", "macro_f1", "low_acc", "hi_acc"]].to_string(index=False))

    out = {
        "overall": {"accuracy": float(acc), "macro_f1": float(macro_f1), "weighted_f1": float(wt_f1)},
        "per_lab": {r["name"]: {k: (None if isinstance(v, float) and np.isnan(v) else float(v))
                                for k, v in r.items() if k != "name"} for r in rows},
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nmetrics saved → {METRICS_JSON}")


if __name__ == "__main__":
    main()
