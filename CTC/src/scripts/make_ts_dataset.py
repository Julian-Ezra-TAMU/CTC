import sys
import os

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import math
import argparse
from datasets import load_from_disk

DATASET_DIRS = {
    "mimic": f"{DATA_ROOT}/mimic/updated",
    "eicu":  f"{DATA_ROOT}/eicu/updated",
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
                    help="If > 0, drop (or truncate with --truncate) examples whose source codes length > this value")
parser.add_argument("--min-seq-len",  type=int, default=0,
                    help="If > 0, drop examples whose source codes length < this value")
parser.add_argument("--truncate",     action="store_true",
                    help="With --max-seq-len, truncate long context to fit rather than dropping the example")
parser.add_argument("--frac", type=float, default=1.0,
                    help="Randomly keep this fraction of examples (0 < frac <= 1.0)")
parser.add_argument("--frac-seed", type=int, default=42,
                    help="Random seed for subsampling")
parser.add_argument("--max-train", type=int, default=0,
                    help="Cap train split at this many examples (0 = no cap)")
parser.add_argument("--max-val",   type=int, default=0,
                    help="Cap val split at this many examples (0 = no cap)")
parser.add_argument("--max-test",  type=int, default=0,
                    help="Cap test split at this many examples (0 = no cap)")
_args, _ = parser.parse_known_args()

_seq_tag  = f"_{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
_DIR = DATASET_DIRS[_args.data] + _seq_tag
_trunc_suffix = "trunc" if _args.truncate else "maxlen"
_maxlen_tag  = f"_{_trunc_suffix}{_args.max_seq_len}" if _args.max_seq_len > 0 else ""
_minlen_tag  = f"_minlen{_args.min_seq_len}" if _args.min_seq_len > 0 else ""
_cap_tag     = f"_cap{_args.max_train//1000000}M" if _args.max_train > 0 else ""
_frac_tag    = f"_frac{int(_args.frac*100)}" if _args.frac < 1.0 else ""
if _args.full:
    # --from-h5 already produced fully-processed ts_*_dataset_full; just filter here
    TRAIN_PATH   = f"{_DIR}/ts_train_dataset_full"
    VAL_PATH     = f"{_DIR}/ts_val_dataset_full"
    TEST_PATH    = f"{_DIR}/ts_test_dataset_full"
    OUTPUT_TRAIN = f"{_DIR}/ts_train_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}{_cap_tag}"
    OUTPUT_VAL   = f"{_DIR}/ts_val_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}{_cap_tag}"
    OUTPUT_TEST  = f"{_DIR}/ts_test_dataset_full{_maxlen_tag}{_minlen_tag}{_frac_tag}{_cap_tag}"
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

    With --truncate --max-seq-len N: context is tail-truncated to N-1 tokens so the
    output sequence (context + target) fits within N tokens, preserving the most recent events.
    """
    ctx_codes  = list(example["codes"])
    ctx_values = list(example["values"])

    # Tail-truncate context to (max_seq_len - 1) to leave room for the target token.
    if _args.truncate and _args.max_seq_len > 0 and len(ctx_codes) >= _args.max_seq_len:
        ctx_codes  = ctx_codes[-(  _args.max_seq_len - 1):]
        ctx_values = ctx_values[-( _args.max_seq_len - 1):]
        ctx_raw_times = list(example["times"])[-(_args.max_seq_len - 1):]
    else:
        ctx_raw_times = list(example["times"])

    ctx_times = [
        -1.0 if (c in STATIC_CODE_IDS and t == 0.0) else t
        for c, t in zip(ctx_codes, ctx_raw_times)
    ]
    target_t = math.log1p(float(example["target_time"]))

    codes  = ctx_codes  + [example["target_code"]]
    values = ctx_values + [0.0]
    times  = ctx_times  + [target_t]

    out = {
        "codes":        codes,
        "values":       values,
        "times":        times,
        "query_idx":    len(codes) - 1,
        "target_code":  example["target_code"],
        "target_value": float(example["target_value"]),
    }
    if "icu_id" in example:
        out["icu_id"] = example["icu_id"]
    return out


def process(ds, desc):
    if _args.min_seq_len > 0 or (_args.max_seq_len > 0 and not _args.truncate):
        before = len(ds)
        def _len_filter(x):
            l = len(x["codes"])
            if _args.min_seq_len > 0 and l < _args.min_seq_len: return False
            if _args.max_seq_len > 0 and l > _args.max_seq_len: return False
            return True
        ds = ds.filter(_len_filter, num_proc=32, desc=f"{desc} filter")
        print(f"  [{desc}] {before} → {len(ds)} examples after seq_len filter")
    elif _args.max_seq_len > 0 and _args.truncate:
        long = sum(1 for x in ds if len(x["codes"]) >= _args.max_seq_len)
        print(f"  [{desc}] {long} examples will be tail-truncated to {_args.max_seq_len} tokens")
    if _args.frac < 1.0:
        before = len(ds)
        n = int(len(ds) * _args.frac)
        ds = ds.shuffle(seed=_args.frac_seed).select(range(n))
        print(f"  [{desc}] {before} → {len(ds)} examples after {_args.frac*100:.0f}% subsample")
    # per-split absolute cap — prioritise longest sequences so rare long-context samples survive
    cap = {"train": _args.max_train, "val": _args.max_val, "test": _args.max_test}.get(desc, 0)
    if cap > 0 and len(ds) > cap:
        before = len(ds)
        lengths = ds.map(lambda x: {"_len": len(x["codes"])}, num_proc=32, desc=f"{desc} measure lengths")
        indices = sorted(range(len(lengths)), key=lambda i: lengths[i]["_len"], reverse=True)[:cap]
        ds = ds.select(indices)
        print(f"  [{desc}] {before} → {len(ds)} examples after cap={cap:,} (longest-first)")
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
