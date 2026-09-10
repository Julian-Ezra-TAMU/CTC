"""
Merge per-shard eval JSONs and compare two models side by side.

Usage:
    python scripts/merge_eval_shards.py \
        --model-a "large2048_on_longctx" \
        --model-b "610_on_longctx" \
        --label-a "Large 2048" \
        --label-b "610 baseline"
"""

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import json, glob, argparse, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--model-a", required=True, help="tag for model A shards")
parser.add_argument("--model-b", required=True, help="tag for model B shards")
parser.add_argument("--label-a", default="Model A")
parser.add_argument("--label-b", default="Model B")
parser.add_argument("--ds",      default="mimic")
parser.add_argument("--seed",    default="0")
parser.add_argument("--out",     default=None)
args = parser.parse_args()

OUT_DIR = f"{OUTPUT_ROOT}/labtop"

def load_and_merge(tag):
    # Try sharded files first, fall back to single file
    pattern = f"{OUT_DIR}/ts_per_lab_{args.ds}_s{args.seed}_{tag}_shard*.json"
    shard_files = sorted(glob.glob(pattern))
    if not shard_files:
        single = f"{OUT_DIR}/ts_per_lab_{args.ds}_s{args.seed}_{tag}.json"
        if os.path.exists(single):
            shard_files = [single]
        else:
            raise FileNotFoundError(f"No files found for tag: {tag}")

    print(f"  Loading {len(shard_files)} file(s) for '{tag}'")
    merged_labs = {}
    for f in shard_files:
        data = json.load(open(f))
        # handle both {ds: {seed: {per_lab: ...}}} and flat {per_lab: ...}
        if args.ds in data:
            per_lab = data[args.ds].get(f"seed{args.seed}", data[args.ds]).get("per_lab", {})
        else:
            per_lab = data.get("per_lab", data)

        for lab, d in per_lab.items():
            if lab not in merged_labs:
                merged_labs[lab] = {"f1_sum": 0.0, "count": 0, "f1_x_count": 0.0}
            merged_labs[lab]["f1_sum"]     += d["macro_f1"] * d["count"]
            merged_labs[lab]["count"]      += d["count"]
            merged_labs[lab]["f1_x_count"] += d["macro_f1"] * d["count"]

    # Weighted average F1 per lab
    result = {}
    for lab, v in merged_labs.items():
        result[lab] = {
            "macro_f1": v["f1_sum"] / v["count"] if v["count"] > 0 else 0.0,
            "count": v["count"],
        }

    overall = np.mean([v["macro_f1"] for v in result.values()])
    return result, overall


print(f"\nLoading model A ({args.label_a})...")
labs_a, overall_a = load_and_merge(args.model_a)
print(f"  Overall macro F1: {overall_a:.4f}  ({len(labs_a)} labs)")

print(f"\nLoading model B ({args.label_b})...")
labs_b, overall_b = load_and_merge(args.model_b)
print(f"  Overall macro F1: {overall_b:.4f}  ({len(labs_b)} labs)")

# ── comparison table ───────────────────────────────────────────────────────────
all_labs = sorted(set(labs_a) | set(labs_b))
print(f"\n{'='*75}")
print(f"  Long-context test (611–2048 tokens) — per-lab macro F1 comparison")
print(f"{'='*75}")
print(f"  {'Lab':<45} {args.label_a:>10} {args.label_b:>10}  {'Δ':>7}  {'n':>7}")
print(f"  {'-'*72}")

deltas = []
for lab in all_labs:
    fa = labs_a.get(lab, {}).get("macro_f1", float("nan"))
    fb = labs_b.get(lab, {}).get("macro_f1", float("nan"))
    n  = labs_a.get(lab, labs_b.get(lab, {})).get("count", 0)
    d  = fa - fb if not (np.isnan(fa) or np.isnan(fb)) else float("nan")
    if not np.isnan(d): deltas.append(d)
    marker = "▲" if d > 0.005 else ("▼" if d < -0.005 else " ")
    print(f"  {lab:<45} {fa:>10.4f} {fb:>10.4f}  {marker}{abs(d):>6.4f}  {n:>7,}")

print(f"\n  {'OVERALL':<45} {overall_a:>10.4f} {overall_b:>10.4f}  {'Δ':>7}")
print(f"  {'':>45} {'':>10} {'':>10}  {overall_a-overall_b:>+7.4f}")
print(f"\n  {args.label_a} wins: {sum(1 for d in deltas if d > 0.005)} labs")
print(f"  {args.label_b} wins: {sum(1 for d in deltas if d < -0.005)} labs")
print(f"  Tied:           {sum(1 for d in deltas if abs(d) <= 0.005)} labs")

# Save
out_path = args.out or f"{OUT_DIR}/eval_comparison_{args.model_a}_vs_{args.model_b}.json"
with open(out_path, "w") as f:
    json.dump({
        "model_a": {"tag": args.model_a, "label": args.label_a,
                    "overall_macro_f1": overall_a, "per_lab": labs_a},
        "model_b": {"tag": args.model_b, "label": args.label_b,
                    "overall_macro_f1": overall_b, "per_lab": labs_b},
    }, f, indent=2)
print(f"\nSaved → {out_path}")
