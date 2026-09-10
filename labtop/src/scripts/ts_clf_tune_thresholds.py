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
from sklearn.metrics import f1_score, accuracy_score

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

VAL_DATA   = f"{DATA_ROOT}/mimic/ts_val_dataset"
TEST_DATA  = f"{DATA_ROOT}/mimic/ts_test_dataset"
STATS_PATH = f"{DATA_ROOT}/mimic/event_code_stats.json"
CKPT_PATH  = f"{OUTPUT_ROOT}/labtop/ts_classifier/clf_dim256_h2_l2_lr5e-05_bs256_20260513_231101/best_model.pt"
SAVE_JSON  = f"{OUTPUT_ROOT}/labtop/ts_clf_metrics_tuned.json"
THRESH_JSON = f"{OUTPUT_ROOT}/labtop/ts_clf_thresholds.json"

BATCH_SIZE  = 512
DEVICE      = "cuda"
CLASS_NAMES = ["low", "normal", "high"]

# Threshold grid: 0.05 step from 0.10 to 0.90
THRESH_GRID = np.arange(0.10, 0.91, 0.05)


def predict_with_thresholds(probs, t0, t1):
    """probs: [N, 2] numpy array. Returns class predictions [N]."""
    return (probs[:, 0] > t0).astype(int) + (probs[:, 1] > t1).astype(int)


def collect_probs(model, loader, device):
    """Run inference and collect per-code (probs, labels)."""
    by_code = defaultdict(lambda: {"probs": [], "labels": []})
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="inference"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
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
            probs = torch.sigmoid(logits).cpu().numpy()  # [batch, 2]
            codes  = batch["target_code"].cpu().numpy()
            labels = batch["target_class"].cpu().numpy()
            for i in range(len(labels)):
                by_code[int(codes[i])]["probs"].append(probs[i])
                by_code[int(codes[i])]["labels"].append(int(labels[i]))
    return by_code


def tune_thresholds(by_code):
    """For each code sweep (t0, t1) grid, pick best macro F1 on val set."""
    best_thresholds = {}
    print("\nTuning thresholds per code:")
    for code, data in sorted(by_code.items()):
        probs  = np.array(data["probs"])   # [N, 2]
        labels = np.array(data["labels"])  # [N]

        if len(labels) < 20:
            best_thresholds[code] = (0.5, 0.5)
            continue

        best_f1, best_t0, best_t1 = -1, 0.5, 0.5
        for t0 in THRESH_GRID:
            for t1 in THRESH_GRID:
                preds = predict_with_thresholds(probs, t0, t1)
                f1 = f1_score(labels, preds, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t0, best_t1 = f1, t0, t1

        best_thresholds[code] = (float(best_t0), float(best_t1))
        default_preds = predict_with_thresholds(probs, 0.5, 0.5)
        default_f1 = f1_score(labels, default_preds, average="macro", zero_division=0)
        print(f"  code {code:3d}: val_f1  default={default_f1:.4f}  tuned={best_f1:.4f}"
              f"  (t0={best_t0:.2f}, t1={best_t1:.2f})")

    return best_thresholds


def evaluate_with_thresholds(by_code, thresholds, code_name):
    all_preds, all_labels = [], []
    rows = []
    for code, data in by_code.items():
        probs  = np.array(data["probs"])
        labels = np.array(data["labels"])
        t0, t1 = thresholds.get(code, (0.5, 0.5))
        preds  = predict_with_thresholds(probs, t0, t1)

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

        name    = code_name.get(code, str(code))
        cod_f1  = f1_score(labels, preds, average="macro", zero_division=0)
        cod_acc = accuracy_score(labels, preds)
        low_acc = (preds[labels == 0] == 0).mean() if (labels == 0).any() else float("nan")
        hi_acc  = (preds[labels == 2] == 2).mean() if (labels == 2).any() else float("nan")
        rows.append({"name": name, "count": len(labels),
                     "acc": cod_acc, "macro_f1": cod_f1,
                     "low_acc": low_acc, "hi_acc": hi_acc})

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc  = accuracy_score(all_labels, all_preds)
    mf1  = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    wf1  = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return acc, mf1, wf1, rows


def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    collator = TSCollator(stats_path=STATS_PATH)

    val_ds  = load_from_disk(VAL_DATA)
    test_ds = load_from_disk(TEST_DATA)
    print(f"val: {len(val_ds)}  test: {len(test_ds)}")

    val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, collate_fn=collator)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg  = ckpt.get("cfg", {})
    model = TSClassifierModel(
        num_codes=num_codes,
        token_dim=cfg.get("token_dim", 256),
        n_heads=cfg.get("n_heads",   2),
        n_layers=cfg.get("n_layers", 2),
        n_classes=cfg.get("n_classes", 3),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    print(f"loaded checkpoint  epoch={ckpt['epoch']}  val_acc={ckpt.get('val_acc', float('nan')):.4f}")

    # ---- collect val probs ----
    print("\nCollecting val set probabilities...")
    val_by_code = collect_probs(model, val_loader, DEVICE)

    # ---- tune thresholds ----
    thresholds = tune_thresholds(val_by_code)

    with open(THRESH_JSON, "w") as f:
        json.dump({str(k): v for k, v in thresholds.items()}, f, indent=2)
    print(f"\nthresholds saved → {THRESH_JSON}")

    # ---- eval val: default vs tuned ----
    acc_d, mf1_d, wf1_d, _ = evaluate_with_thresholds(
        val_by_code, {c: (0.5, 0.5) for c in val_by_code}, code_name)
    acc_t, mf1_t, wf1_t, _ = evaluate_with_thresholds(
        val_by_code, thresholds, code_name)
    print(f"\n=== val results ===")
    print(f"  {'metric':<14} {'default':>10} {'tuned':>10}")
    print(f"  {'accuracy':<14} {acc_d:>10.4f} {acc_t:>10.4f}")
    print(f"  {'macro F1':<14} {mf1_d:>10.4f} {mf1_t:>10.4f}")
    print(f"  {'weighted F1':<14} {wf1_d:>10.4f} {wf1_t:>10.4f}")

    # ---- collect test probs ----
    print("\nCollecting test set probabilities...")
    test_by_code = collect_probs(model, test_loader, DEVICE)

    # ---- eval test: default vs tuned ----
    acc_d, mf1_d, wf1_d, rows_d = evaluate_with_thresholds(
        test_by_code, {c: (0.5, 0.5) for c in test_by_code}, code_name)
    acc_t, mf1_t, wf1_t, rows_t = evaluate_with_thresholds(
        test_by_code, thresholds, code_name)

    print(f"\n=== test results ===")
    print(f"  {'metric':<14} {'default':>10} {'tuned':>10}")
    print(f"  {'accuracy':<14} {acc_d:>10.4f} {acc_t:>10.4f}")
    print(f"  {'macro F1':<14} {mf1_d:>10.4f} {mf1_t:>10.4f}")
    print(f"  {'weighted F1':<14} {wf1_d:>10.4f} {wf1_t:>10.4f}")

    # ---- per-code table ----
    df_d = pd.DataFrame(rows_d).set_index("name")[["macro_f1"]].rename(columns={"macro_f1": "default_f1"})
    df_t = pd.DataFrame(rows_t).set_index("name")[["count", "macro_f1", "low_acc", "hi_acc"]].rename(columns={"macro_f1": "tuned_f1"})
    df = df_d.join(df_t).sort_values("tuned_f1", ascending=False)
    df["delta"] = df["tuned_f1"] - df["default_f1"]
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    print(f"\n=== per-code: default vs tuned (test) ===")
    print(df[["count", "default_f1", "tuned_f1", "delta", "low_acc", "hi_acc"]].to_string())

    # ---- save tuned metrics ----
    out = {
        "overall": {"accuracy": float(acc_t), "macro_f1": float(mf1_t), "weighted_f1": float(wf1_t)},
        "per_lab": {r["name"]: {k: (None if isinstance(v, float) and np.isnan(v) else float(v))
                                for k, v in r.items() if k != "name"}
                    for r in rows_t},
    }
    with open(SAVE_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\ntuned metrics saved → {SAVE_JSON}")


if __name__ == "__main__":
    main()
