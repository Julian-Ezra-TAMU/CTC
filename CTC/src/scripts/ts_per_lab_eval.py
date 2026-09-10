"""
Per-lab macro-F1 evaluation for TSClassifierModel on MIMIC and eICU test sets.
Runs all seeds, saves results to {OUTPUT_ROOT}/labtop/ts_per_lab_metrics.json
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os, json, glob, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from collections import defaultdict
from sklearn.metrics import f1_score
from datasets import load_from_disk
from torch.utils.data import DataLoader

from core.models.ts_model import TSClassifierModel
from core.data.ts_collate import TSCollator

parser = argparse.ArgumentParser()
parser.add_argument("--ds",        choices=["mimic","eicu","all"], default="all")
parser.add_argument("--seed",      type=int, default=None)
parser.add_argument("--test-data", type=str, default=None,
                    help="Override test dataset path (e.g. for cross-context evaluation)")
parser.add_argument("--ckpt",      type=str, default=None,
                    help="Direct checkpoint path (skips glob; use with --ds mimic|eicu)")
parser.add_argument("--tag",       type=str, default=None,
                    help="Extra tag appended to save filename")
parser.add_argument("--batch",     type=int, default=512,
                    help="Inference batch size (reduce for long sequences)")
parser.add_argument("--shard",     type=int, default=0,
                    help="Shard index (0-based) for multi-GPU inference")
parser.add_argument("--num-shards",type=int, default=1,
                    help="Total number of shards for multi-GPU inference")
args = parser.parse_args()

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
BATCH    = args.batch
SEEDS    = [args.seed] if args.seed is not None else [0, 20, 42]
DS_LIST  = ["mimic","eicu"] if args.ds == "all" else [args.ds]
_tag      = f"_{args.tag}" if args.tag else ""
_shard_tag = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
SAVE      = f"{OUTPUT_ROOT}/labtop/ts_per_lab_{args.ds}_s{args.seed if args.seed is not None else 'all'}{_tag}{_shard_tag}.json"

CONFIGS = {
    "mimic": {
        "data":      f"{DATA_ROOT}/mimic/updated/ts_test_dataset_full_maxlen610",
        "stats":     f"{DATA_ROOT}/mimic/updated/event_code_stats_full.json",
        "ckpt_glob": f"{OUTPUT_ROOT}/labtop/ts_classifier/mimic/clf_dim256_h2_l2_lr0.0003_bs256_rope_seed{seed}_maxlen610_*/best_model.pt",
    },
    "eicu": {
        "data":      f"{DATA_ROOT}/eicu/updated/ts_test_dataset_full_maxlen610",
        "stats":     f"{DATA_ROOT}/eicu/updated/event_code_stats_full.json",
        "ckpt_glob": f"{OUTPUT_ROOT}/labtop/ts_classifier/eicu/clf_dim256_h2_l2_lr0.0003_bs256_rope_seed{seed}_maxlen610_*/best_model.pt",
    },
}

# override test data path if specified
if args.test_data:
    for ds in CONFIGS:
        CONFIGS[ds]["data"] = args.test_data

def best_ckpt(pattern):
    candidates = glob.glob(pattern)
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found: {pattern}")
    best, best_acc = candidates[0], 0.0
    for c in candidates:
        acc = torch.load(c, map_location="cpu").get("val_acc", 0.0)
        if acc > best_acc:
            best, best_acc = c, acc
    return best, best_acc

def collate_fn(batch):
    return batch

def evaluate(ds_name, seed):
    cfg      = CONFIGS[ds_name]
    if args.ckpt:
        ckpt_path = args.ckpt
        val_acc   = torch.load(ckpt_path, map_location="cpu").get("val_acc", 0.0)
    else:
        ckpt_path, val_acc = best_ckpt(cfg["ckpt_glob"].format(seed=seed))
    print(f"  [{ds_name} seed{seed}] {ckpt_path}  val_acc={val_acc:.4f}")

    with open(cfg["stats"]) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_id_to_name = {s["code_id"]: s["code_name"] for s in stats}

    ckpt  = torch.load(ckpt_path, map_location="cpu")
    c     = ckpt["cfg"]
    model = TSClassifierModel(
        num_codes=num_codes, token_dim=c["token_dim"], n_heads=c["n_heads"],
        n_layers=c["n_layers"], n_classes=c["n_classes"],
        use_rope=c.get("use_rope", True),
        window_size=c.get("window_size", None),
        full_attn_every_n=c.get("full_attn_every_n", 0),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    collator = TSCollator(stats_path=cfg["stats"], max_seq_len=0)
    test_ds  = load_from_disk(cfg["data"])
    if args.num_shards > 1:
        n = len(test_ds)
        shard_size = (n + args.num_shards - 1) // args.num_shards
        start = args.shard * shard_size
        end   = min(start + shard_size, n)
        test_ds = test_ds.select(range(start, end))
        print(f"  [{ds_name} seed{seed}] shard {args.shard}/{args.num_shards}: {len(test_ds):,} examples ({start}–{end})")
    else:
        print(f"  [{ds_name} seed{seed}] {len(test_ds):,} test examples")

    loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False,
                        num_workers=4, collate_fn=collate_fn)

    by_lab = defaultdict(lambda: {"true": [], "pred": []})
    all_true, all_pred = [], []

    with torch.no_grad():
        for i, batch_list in enumerate(loader):
            batch = collator(batch_list)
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
            preds  = logits.argmax(dim=-1).cpu().tolist()
            trues  = batch["target_class"].cpu().tolist()
            codes  = batch["target_code"].cpu().tolist()

            for pred, true, code in zip(preds, trues, codes):
                lab = code_id_to_name.get(code, str(code))
                by_lab[lab]["true"].append(true)
                by_lab[lab]["pred"].append(pred)
                all_true.append(true)
                all_pred.append(pred)

            if (i + 1) % 20 == 0:
                print(f"    {(i+1)*BATCH:,}/{len(test_ds):,}", flush=True)

    overall_f1 = f1_score(all_true, all_pred, average="macro")
    per_lab = {}
    for lab, d in by_lab.items():
        f1 = f1_score(d["true"], d["pred"], average="macro", zero_division=0)
        per_lab[lab] = {"macro_f1": float(f1), "count": len(d["true"])}

    print(f"  [{ds_name} seed{seed}] overall macro_f1={overall_f1:.4f}  ({len(by_lab)} labs)")
    return {"overall_macro_f1": float(overall_f1), "per_lab": per_lab}

# ── main ──────────────────────────────────────────────────────────────────────
results = {}
for ds in DS_LIST:
    print(f"\n{'='*60}\n  {ds.upper()}\n{'='*60}")
    results[ds] = {}
    for seed in SEEDS:
        results[ds][f"seed{seed}"] = evaluate(ds, seed)

with open(SAVE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved → {SAVE}")

# ── mean ± std across seeds ───────────────────────────────────────────────────
if len(SEEDS) > 1:
    print(f"\n{'='*60}")
    print(f"  Mean ± Std across seeds {SEEDS}")
    print(f"{'='*60}")
    for ds in DS_LIST:
        seed_results = [results[ds][f"seed{s}"] for s in SEEDS]
        macro_f1s = np.array([r["overall_macro_f1"] for r in seed_results])
        print(f"\n  {ds.upper()}")
        print(f"    Overall macro F1 : {macro_f1s.mean():.4f} ± {macro_f1s.std():.4f}")

        # per-lab mean ± std
        all_labs = sorted(seed_results[0]["per_lab"].keys())
        print(f"\n    {'Lab':<45} {'Mean F1':>8}  {'Std':>7}")
        print(f"    {'-'*65}")
        for lab in all_labs:
            lab_f1s = np.array([r["per_lab"][lab]["macro_f1"] for r in seed_results
                                if lab in r["per_lab"]])
            if len(lab_f1s) == len(SEEDS):
                print(f"    {lab:<45} {lab_f1s.mean():>8.4f}  {lab_f1s.std():>7.4f}")
