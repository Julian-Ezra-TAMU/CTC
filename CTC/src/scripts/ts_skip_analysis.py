import sys
import os

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import argparse
import json
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

CLASS_NAMES = ["low", "normal", "high"]
NORMAL_IDX  = 1


def get_probs(logits):
    # cross-entropy head: logits shape (B, 3) → softmax → [P(low), P(normal), P(high)]
    return torch.softmax(logits, dim=-1)


def compute_skip_stats(raw_path, threshold, code_name, out_path):
    df = pd.read_parquet(raw_path)
    rows = []
    for code, grp in df.groupby("code"):
        total  = len(grp)
        rec    = (grp["p_normal"] >= threshold).sum()
        safe   = ((grp["p_normal"] >= threshold) & (grp["label"] == NORMAL_IDX)).sum()
        unsafe = rec - safe
        rows.append({
            "code":          code,
            "lab_name":      code_name.get(code, str(code)),
            "total_draws":   total,
            "skip_rate":     rec / total   if total > 0 else float("nan"),
            "safety_rate":   safe / rec    if rec   > 0 else float("nan"),
            "miss_rate":     unsafe / rec  if rec   > 0 else float("nan"),
            "recommended":   int(rec),
            "safe_skips":    int(safe),
            "unsafe_skips":  int(unsafe),
            "mean_p_normal": grp["p_normal"].mean(),
        })
    result = pd.DataFrame(rows)
    result.to_csv(out_path, index=False)
    total_draws = result["total_draws"].sum()
    total_rec   = result["recommended"].sum()
    total_safe  = result["safe_skips"].sum()
    print(f"\nThreshold: {threshold}")
    print(f"Overall skip rate:   {total_rec / total_draws:.3f}")
    print(f"Overall safety rate: {total_safe / total_rec:.3f}" if total_rec > 0 else "No skips")
    print(f"Overall miss rate:   {(total_rec - total_safe) / total_rec:.3f}" if total_rec > 0 else "")
    print(f"\nTop labs by skip rate (min 100 draws):")
    top = result[result["total_draws"] >= 100].sort_values("skip_rate", ascending=False).head(20)
    print(top[["lab_name", "total_draws", "skip_rate", "safety_rate", "miss_rate"]].to_string(index=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       required=True)
    parser.add_argument("--data",       default=f"{DATA_ROOT}/mimic/updated/ts_test_dataset_full_trunc2048_cap6M")
    parser.add_argument("--stats",      default=f"{DATA_ROOT}/mimic/updated/event_code_stats_full.json")
    parser.add_argument("--threshold",  type=float, default=0.8)
    parser.add_argument("--batch-size", type=int,   default=512)
    parser.add_argument("--raw-out",    default="/tmp/skip_raw.parquet", help="save per-sample probs here")
    parser.add_argument("--out",        default="/tmp/skip_analysis.csv")
    parser.add_argument("--from-raw",   action="store_true", help="skip inference, load existing raw parquet")
    args = parser.parse_args()

    with open(args.stats) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}

    if not args.from_raw:
        collator    = TSCollator(stats_path=args.stats)
        test_ds     = load_from_disk(args.data)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=4, collate_fn=collator)
        print(f"test examples: {len(test_ds)}")

        ckpt      = torch.load(args.ckpt, map_location="cuda")
        cfg       = ckpt.get("cfg", {})
        token_dim = cfg.get("token_dim", 256)
        n_heads   = cfg.get("n_heads",   2)
        n_layers  = cfg.get("n_layers",  2)
        n_classes = cfg.get("n_classes", 3)
        print(f"epoch={ckpt['epoch']}  val_acc={ckpt.get('val_acc', float('nan')):.4f}")

        model = TSClassifierModel(
            num_codes=num_codes, token_dim=token_dim,
            n_heads=n_heads, n_layers=n_layers, n_classes=n_classes,
        ).cuda()
        model.load_state_dict(ckpt["model"], strict=False)
        model.eval()

        all_codes, all_labels, all_p_normal = [], [], []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="evaluating"):
                batch  = {k: v.cuda() if isinstance(v, torch.Tensor) else v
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
                probs  = get_probs(logits)
                all_codes.extend(batch["target_code"].cpu().tolist())
                all_labels.extend(batch["target_class"].cpu().tolist())
                all_p_normal.extend(probs[:, NORMAL_IDX].cpu().tolist())

        raw_df = pd.DataFrame({
            "code":     all_codes,
            "label":    all_labels,
            "p_normal": all_p_normal,
        })
        raw_df.to_parquet(args.raw_out, index=False)
        print(f"\nRaw predictions saved to {args.raw_out}")
    else:
        print(f"Loading raw predictions from {args.raw_out}")

    compute_skip_stats(args.raw_out, args.threshold, code_name, args.out)
    print(f"Summary saved to {args.out}")


if __name__ == "__main__":
    main()
