import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import math
import argparse
from datasets import load_from_disk

_BASE      = "/ssd-shared/julian_data/mimic"
_UPDATED   = "/ssd-shared/julian_data/mimic/updated"

parser = argparse.ArgumentParser()
parser.add_argument("--updated",   action="store_true", help="Use updated/ paths")
parser.add_argument("--test-only", action="store_true", help="Process test split only")
_args, _ = parser.parse_known_args()

if _args.updated:
    TRAIN_PATH   = f"{_UPDATED}/train_hf"
    VAL_PATH     = f"{_UPDATED}/val_hf"
    TEST_PATH    = f"{_UPDATED}/test_hf"
    OUTPUT_TRAIN = f"{_UPDATED}/ts_train_dataset"
    OUTPUT_VAL   = f"{_UPDATED}/ts_val_dataset"
    OUTPUT_TEST  = f"{_UPDATED}/ts_test_dataset"
    STATS_PATH   = f"{_UPDATED}/event_code_stats.json"
else:
    TRAIN_PATH   = f"{_BASE}/train_hf"
    VAL_PATH     = f"{_BASE}/val_hf"
    TEST_PATH    = f"{_BASE}/test_hf"
    OUTPUT_TRAIN = f"{_BASE}/ts_train_dataset"
    OUTPUT_VAL   = f"{_BASE}/ts_val_dataset"
    OUTPUT_TEST  = f"{_BASE}/ts_test_dataset"
    STATS_PATH   = f"{_BASE}/event_code_stats.json"

with open(STATS_PATH) as _f:
    _stats = json.load(_f)
# Static codes should get time=-1.0 (sentinel) so they match test_hf encoding.
STATIC_CODE_IDS = {s["code_id"] for s in _stats if s.get("event_type") == "static"}


def make_example(example):
    """
    Build model input from context + masked target appended at end.

    Fixes applied vs. original:
      1. target_time is stored as raw minutes; apply log1p to match context encoding.
      2. Static codes in train_hf have time=0.0; correct to -1.0 sentinel to match test_hf.
    """
    codes  = list(example["codes"])  + [example["target_code"]]
    values = list(example["values"]) + [0.0]

    # Fix 1: apply log1p to context times for static-coded positions (train_hf stores 0.0,
    #         test_hf already stores -1.0; normalise to -1.0 here).
    ctx_times = [
        -1.0 if (c in STATIC_CODE_IDS and t == 0.0) else t
        for c, t in zip(example["codes"], example["times"])
    ]
    # Fix 2: target_time is raw minutes → apply log1p to match context encoding.
    target_t = math.log1p(float(example["target_time"]))
    times = ctx_times + [target_t]

    return {
        "codes":        codes,
        "values":       values,
        "times":        times,
        "query_idx":    len(codes) - 1,
        "target_code":  example["target_code"],
        "target_value": float(example["target_value"]),
    }


def process(ds, desc):
    return ds.map(
        make_example,
        remove_columns=ds.column_names,
        desc=desc,
        num_proc=16,
    )


def main():
    print("Loading datasets...")
    train_ds = load_from_disk(TRAIN_PATH)
    val_ds   = load_from_disk(VAL_PATH)
    test_ds  = load_from_disk(TEST_PATH)
    print(f"  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    print("Processing...")
    train_ds = process(train_ds, "train")
    val_ds   = process(val_ds,   "val")
    test_ds  = process(test_ds,  "test")

    print(f"Saving...")
    train_ds.save_to_disk(OUTPUT_TRAIN)
    val_ds.save_to_disk(OUTPUT_VAL)
    test_ds.save_to_disk(OUTPUT_TEST)
    print(f"  train -> {OUTPUT_TRAIN}")
    print(f"  val   -> {OUTPUT_VAL}")
    print(f"  test  -> {OUTPUT_TEST}")

    print("\nSample example:")
    ex = train_ds[0]
    print(f"  codes        : {ex['codes']}")
    print(f"  values       : {ex['values']}")
    print(f"  times        : {ex['times']}")
    print(f"  query_idx    : {ex['query_idx']}")
    print(f"  target_value : {ex['target_value']}")
    print("Done.")


def check():
    print("Loading saved dataset...")
    ds = load_from_disk(OUTPUT_TRAIN)
    print(f"  {len(ds)} examples\n")

    for i in range(min(5, len(ds))):
        ex = ds[i]
        print(f"[{i}] query_idx={ex['query_idx']}  target_value={ex['target_value']}")
        print(f"     codes  : {ex['codes']}")
        print(f"     values : {[round(v, 4) for v in ex['values']]}")
        print(f"     times  : {ex['times']}")
        print()


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif _args.test_only:
        print("Loading test dataset...")
        test_ds = load_from_disk(TEST_PATH)
        print(f"  test: {len(test_ds)}")
        print("Processing...")
        test_ds = process(test_ds, "test")
        print("Saving...")
        test_ds.save_to_disk(OUTPUT_TEST)
        print(f"  test -> {OUTPUT_TEST}")
        print("Done.")
    else:
        main()
