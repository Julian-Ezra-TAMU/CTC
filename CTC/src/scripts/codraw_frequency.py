"""
Experiment 5 (partial): Co-draw frequency analysis.
For each target code, counts how often each other code appears in the same
context window across the training set. Produces a co-draw frequency matrix
to compare against attention weights.
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from datasets import load_from_disk
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",  default=f"{DATA_ROOT}/mimic/updated/ts_train_dataset_full_maxlen2048")
    parser.add_argument("--stats", default=f"{DATA_ROOT}/mimic/updated/event_code_stats_full.json")
    parser.add_argument("--out",   default="/tmp/codraw_freq.parquet")
    parser.add_argument("--max-examples", type=int, default=500000,
                        help="Cap training examples to scan (for speed)")
    args = parser.parse_args()

    with open(args.stats) as f:
        stats = json.load(f)
    code_name = {s["code_id"]: s["code_name"] for s in stats}
    num_codes = len(stats)

    print(f"Loading dataset...")
    ds = load_from_disk(args.data)
    n  = min(len(ds), args.max_examples)
    print(f"Scanning {n:,} examples...")

    # co_draw[target_code][context_code] = count
    co_draw = defaultdict(lambda: defaultdict(int))
    target_count = defaultdict(int)

    for i in tqdm(range(n)):
        ex = ds[i]
        tc = ex["target_code"]
        qi = ex["query_idx"]
        ctx_codes = set(ex["codes"][:qi])  # unique codes in context
        target_count[tc] += 1
        for cc in ctx_codes:
            if cc != tc:
                co_draw[tc][cc] += 1

    # build dataframe: for each (target, context) pair, frequency = count / total_target
    rows = []
    for tc, ctx_dict in co_draw.items():
        total = target_count[tc]
        for cc, cnt in ctx_dict.items():
            rows.append({
                "target_code":      tc,
                "target_name":      code_name.get(tc, str(tc)),
                "context_code":     cc,
                "context_name":     code_name.get(cc, str(cc)),
                "co_draw_count":    cnt,
                "co_draw_freq":     cnt / total,
                "target_total":     total,
            })

    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df):,} pairs to {args.out}")

    # print top co-occurring codes for a few key labs
    for tc_name in ["Hemoglobin", "Potassium", "Creatinine"]:
        matches = [(tc, n) for tc, n in code_name.items() if tc_name.lower() in n.lower()]
        if not matches:
            continue
        tc, name = matches[0]
        top = df[df["target_code"] == tc].sort_values("co_draw_freq", ascending=False).head(10)
        print(f"\nTop co-draws for {name}:")
        print(top[["context_name", "co_draw_freq"]].to_string(index=False))


if __name__ == "__main__":
    main()
