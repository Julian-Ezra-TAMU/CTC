import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import math
import argparse
from datasets import load_from_disk

DATASET_DIRS = {
    "mimic": "/ssd-shared/julian_data/mimic/updated",
    "eicu":  "/ssd-shared/julian_data/eicu/updated",
}

parser = argparse.ArgumentParser()
parser.add_argument("--data",         choices=["mimic", "eicu"], default="mimic",
                    help="Which dataset to process")
parser.add_argument("--test-only",    action="store_true", help="Process test split only")
parser.add_argument("--full",         action="store_true",
                    help="Read from train_hf_full / val_hf_full / test_hf_full (full patient stays)")
parser.add_argument("--src-seq-len",  type=int, default=4096,
                    help="Preprocessing context length; reads from updated_<N>/ (default: 4096)")
parser.add_argument("--max-seq-len",  type=int, default=0,
                    help="If > 0, drop examples whose source codes length > this value")
parser.add_argument("--min-seq-len",  type=int, default=0,
                    help="If > 0, drop examples whose source codes length < this value")
parser.add_argument("--frac", type=float, default=1.0,
                    help="Randomly keep this fraction of examples (0 < frac <= 1.0)")
parser.add_argument("--frac-seed", type=int, default=42,
                    help="Random seed for subsampling")
_args, _ = parser.parse_known_args()

_seq_tag  = f"_{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
_DIR = DATASET_DIRS[_args.data] + _seq_tag
_maxlen_tag  = f"_maxlen{_args.max_seq_len}" if _args.max_seq_len > 0 else ""
_minlen_tag  = f"_minlen{_args.min_seq_len}" if _args.min_seq_len > 0 else ""
_frac_tag    = f"_frac{int(_args.frac*100)}" if _args.frac < 1.0 else ""
if _args.full:
    # --from-h5 already produced fully-processed ts_*_dataset_full; just filter here
    TRAIN_PATH   = f"{_DIR}/ts_train_dataset_full"
    VAL_PATH     = f"{_DIR}/ts_val_dataset_full"
    TEST_PATH    = f"{_DIR}/ts_test_dataset_full"
    OUTPUT_TRAIN = f"{_DIR}/ts_train_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}"
    OUTPUT_VAL   = f"{_DIR}/ts_val_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}"
    OUTPUT_TEST  = f"{_DIR}/ts_test_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}"
    STATS_PATH   = f"{_DIR}/event_code_stats_full.json"
else:
    TRAIN_PATH   = f"{_DIR}/train_hf"
    VAL_PATH     = f"{_DIR}/val_hf"
    TEST_PATH    = f"{_DIR}/test_hf"
    OUTPUT_TRAIN = f"{_DIR}/ts_train_dataset{_maxlen_tag}"
    OUTPUT_VAL   = f"{_DIR}/ts_val_dataset{_maxlen_tag}"
    OUTPUT_TEST  = f"{_DIR}/ts_test_dataset{_maxlen_tag}"
    STATS_PATH   = f"{_DIR}/event_code_stats.json"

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
    if _args.max_seq_len > 0 or _args.min_seq_len > 0:
        before = len(ds)
        def _len_filter(x):
            l = len(x["codes"])
            if _args.min_seq_len > 0 and l < _args.min_seq_len: return False
            if _args.max_seq_len > 0 and l > _args.max_seq_len: return False
            return True
        ds = ds.filter(_len_filter, num_proc=32, desc=f"{desc} filter")
        print(f"  [{desc}] {before} → {len(ds)} examples after seq_len filter")
    if _args.frac < 1.0:
        before = len(ds)
        n = int(len(ds) * _args.frac)
        ds = ds.shuffle(seed=_args.frac_seed).select(range(n))
        print(f"  [{desc}] {before} → {len(ds)} examples after {_args.frac*100:.0f}% subsample")
    if _args.full:
        return ds  # already processed by make_hf_datasets --from-h5
    return ds.map(
        make_example,
        remove_columns=ds.column_names,
        desc=desc,
        num_proc=32,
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
