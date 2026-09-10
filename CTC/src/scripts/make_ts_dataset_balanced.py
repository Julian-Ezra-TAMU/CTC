"""
Build a balanced, context-filtered TS dataset.

Steps:
  1. Load ts_{split}_dataset_full (full-stay, already processed)
  2. Filter sequences to max_seq_len tokens
  3. Per lab (target_code):
       - Drop the lab from ALL splits if any split has < min_per_lab samples
       - Randomly cap each split at max_per_lab samples
  4. Save to ts_{split}_dataset_full_maxlen{N}_balanced

Usage:
    python scripts/make_ts_dataset_balanced.py --data mimic --max-seq-len 2048 \
        --min-train 1000 --min-val 200 --min-test 200 \
        --max-train 30000 --max-val 5000 --max-test 5000
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
import sys, os, json, argparse
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

import numpy as np
from datasets import load_from_disk, concatenate_datasets

parser = argparse.ArgumentParser()
parser.add_argument("--data",        choices=["mimic", "eicu"], default="mimic")
parser.add_argument("--max-seq-len", type=int, default=2048)
parser.add_argument("--min-train",   type=int, default=1000,
                    help="Min examples per lab in train (drop lab if below this)")
parser.add_argument("--min-val",     type=int, default=200,
                    help="Min examples per lab in val (drop lab if below this)")
parser.add_argument("--min-test",    type=int, default=200,
                    help="Min examples per lab in test (drop lab if below this)")
parser.add_argument("--max-train",   type=int, default=30000,
                    help="Max examples per lab in train (0 = no cap)")
parser.add_argument("--max-val",     type=int, default=5000,
                    help="Max examples per lab in val (0 = no cap)")
parser.add_argument("--max-test",    type=int, default=5000,
                    help="Max examples per lab in test (0 = no cap)")
parser.add_argument("--seed",        type=int, default=42)
args = parser.parse_args()

DIRS = {
    "mimic": f"{DATA_ROOT}/mimic/updated",
    "eicu":  f"{DATA_ROOT}/eicu/updated",
}
DIR        = DIRS[args.data]
STATS_PATH = f"{DIR}/event_code_stats_full.json"
TAG        = f"_maxlen{args.max_seq_len}_balanced"

SPLITS = {
    "train": (f"{DIR}/ts_train_dataset_full", f"{DIR}/ts_train_dataset_full{TAG}",
              args.min_train, args.max_train),
    "val":   (f"{DIR}/ts_val_dataset_full",   f"{DIR}/ts_val_dataset_full{TAG}",
              args.min_val,   args.max_val),
    "test":  (f"{DIR}/ts_test_dataset_full",  f"{DIR}/ts_test_dataset_full{TAG}",
              args.min_test,  args.max_test),
}

rng = np.random.default_rng(args.seed)

with open(STATS_PATH) as f:
    stats = json.load(f)
code_id_to_name = {s["code_id"]: s["code_name"] for s in stats}

# ── step 1+2: load and filter by sequence length ───────────────────────────
filtered = {}
for split, (src, dst, mn, mx) in SPLITS.items():
    print(f"\nLoading {split} from {src}...")
    ds = load_from_disk(src)
    print(f"  {len(ds):,} examples before filter")
    ds = ds.filter(lambda x: len(x["codes"]) <= args.max_seq_len,
                   num_proc=32, desc=f"{split} seq-len filter")
    print(f"  {len(ds):,} examples after max_seq_len={args.max_seq_len}")
    filtered[split] = ds

# ── step 3: per-lab group indices ──────────────────────────────────────────
print("\nGrouping by target_code...")
code_indices = {split: {} for split in SPLITS}

for split, ds in filtered.items():
    codes_arr = np.array(ds["target_code"])
    for code in np.unique(codes_arr):
        code_indices[split][int(code)] = np.where(codes_arr == code)[0]

# Find labs that meet the minimum in ALL splits
all_codes = set(code_indices["train"]) & set(code_indices["val"]) & set(code_indices["test"])
mins = {"train": args.min_train, "val": args.min_val, "test": args.min_test}

kept_codes = []
dropped_codes = []
for code in sorted(all_codes):
    ok = all(len(code_indices[split].get(code, [])) >= mins[split]
             for split in SPLITS)
    if ok:
        kept_codes.append(code)
    else:
        counts = {s: len(code_indices[s].get(code, [])) for s in SPLITS}
        dropped_codes.append((code, counts))

print(f"\nKept labs : {len(kept_codes)}")
print(f"Dropped labs: {len(dropped_codes)}")
for code, counts in dropped_codes:
    name = code_id_to_name.get(code, str(code))
    print(f"  DROP  {name:<45}  train={counts['train']:,}  val={counts['val']:,}  test={counts['test']:,}")

# ── step 4: apply per-lab cap and collect final indices ────────────────────
maxes = {"train": args.max_train, "val": args.max_val, "test": args.max_test}

print("\nPer-lab sample counts (after cap):")
final_indices = {split: [] for split in SPLITS}
for code in kept_codes:
    name = code_id_to_name.get(code, str(code))
    row = []
    for split in SPLITS:
        idx = code_indices[split][code]
        mx  = maxes[split]
        if mx > 0 and len(idx) > mx:
            idx = rng.choice(idx, size=mx, replace=False)
        final_indices[split].append(idx)
        row.append(f"{split}={len(idx):,}")
    print(f"  {name:<45}  {' '.join(row)}")

# ── step 5: select and save ────────────────────────────────────────────────
for split, (src, dst, mn, mx) in SPLITS.items():
    all_idx = np.concatenate(final_indices[split])
    all_idx = rng.permutation(all_idx)          # shuffle within split
    ds = filtered[split].select(all_idx.tolist())
    print(f"\nSaving {split}: {len(ds):,} examples → {dst}")
    ds.save_to_disk(dst)

print("\nDone.")
print(f"  Kept {len(kept_codes)} labs, dropped {len(dropped_codes)} labs")
