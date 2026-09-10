"""
Merge per-shard Qwen inference results.
Uses raw .npz prediction arrays for exact metrics + bootstrap CI.

Usage:
    python scripts/merge_qwen_shards.py --data mimic --num-shards 3
    python scripts/merge_qwen_shards.py --data mimic --num-shards 1  # single run
"""

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os
import json
import argparse
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from collections import defaultdict

_p = argparse.ArgumentParser()
_p.add_argument("--data",           choices=["mimic", "eicu"], required=True)
_p.add_argument("--num-shards",     type=int, default=1)
_p.add_argument("--bootstrap-n",    type=int, default=1000,
                help="Bootstrap iterations for CI (0 = skip)")
args = _p.parse_args()

IN_DIR   = f"{OUTPUT_ROOT}/labtop"
OUT_JSON = os.path.join(IN_DIR, f"qwen_results_{args.data}.json")
OUT_NPZ  = os.path.join(IN_DIR, f"qwen_results_{args.data}_preds.npz")

_suffix = lambda i: f"_shard{i}of{args.num_shards}" if args.num_shards > 1 else ""

# ── load raw predictions ──────────────────────────────────────────────────────
true_all, pred_all, names_all = [], [], []
for i in range(args.num_shards):
    npz_path = os.path.join(IN_DIR, f"qwen_results_{args.data}{_suffix(i)}_preds.npz")
    d = np.load(npz_path, allow_pickle=True)
    true_all.append(d["true_cls"])
    pred_all.append(d["pred_cls"])
    names_all.append(d["lab_names"])
    print(f"  shard {i}: {len(d['true_cls']):,} samples")

t = np.concatenate(true_all).astype(np.int32)
p = np.concatenate(pred_all).astype(np.int32)
names = np.concatenate(names_all)

# save merged npz
np.savez(OUT_NPZ, true_cls=t.astype(np.int8), pred_cls=p.astype(np.int8), lab_names=names)

# ── overall exact metrics ─────────────────────────────────────────────────────
acc = accuracy_score(t, p)
mf1 = f1_score(t, p, average="macro",    labels=[0,1,2], zero_division=0)
wf1 = f1_score(t, p, average="weighted", labels=[0,1,2], zero_division=0)

CLASS_NAMES = ["low", "normal", "high"]
print(f"\n{'='*55}")
print(f"  QWEN 2.5 VL 3B  ({args.data.upper()})  n={len(t):,}")
print(f"{'='*55}")
print(f"  accuracy    : {acc:.4f}")
print(f"  macro F1    : {mf1:.4f}")
print(f"  weighted F1 : {wf1:.4f}")
print(f"\n  per-class:")
for c, name in enumerate(CLASS_NAMES):
    mask = t == c
    if not mask.any(): continue
    ca  = (p[mask] == c).mean()
    cf1 = f1_score(t == c, p == c, zero_division=0)
    print(f"    {name:6s}  support={mask.sum():6d}  acc={ca:.4f}  f1={cf1:.4f}")

# ── per-lab exact metrics ─────────────────────────────────────────────────────
by_lab = defaultdict(lambda: {"true": [], "pred": []})
for tc, pc, lab in zip(t, p, names):
    by_lab[lab]["true"].append(int(tc))
    by_lab[lab]["pred"].append(int(pc))

rows = []
for lab, d in by_lab.items():
    lt = np.array(d["true"]); lp = np.array(d["pred"])
    rows.append({
        "lab":      lab,
        "n":        len(lt),
        "accuracy": float(accuracy_score(lt, lp)),
        "macro_f1": float(f1_score(lt, lp, average="macro", labels=[0,1,2], zero_division=0)),
    })
rows.sort(key=lambda x: x["macro_f1"], reverse=True)
print(f"\n  per-lab (top 15 by macro-F1):")
print(f"  {'lab':<40}  {'n':>7}  {'acc':>6}  {'f1':>6}")
for r in rows[:15]:
    print(f"  {r['lab']:<40}  {r['n']:>7,}  {r['accuracy']:>6.4f}  {r['macro_f1']:>6.4f}")

# ── bootstrap CI ─────────────────────────────────────────────────────────────
if args.bootstrap_n > 0:
    print(f"\n  bootstrap CI ({args.bootstrap_n} iterations) …")
    rng = np.random.default_rng(42)
    bs_acc, bs_mf1, bs_wf1 = [], [], []
    for _ in range(args.bootstrap_n):
        idx = rng.integers(0, len(t), size=len(t))
        bt, bp = t[idx], p[idx]
        bs_acc.append(accuracy_score(bt, bp))
        bs_mf1.append(f1_score(bt, bp, average="macro",    labels=[0,1,2], zero_division=0))
        bs_wf1.append(f1_score(bt, bp, average="weighted", labels=[0,1,2], zero_division=0))
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    print(f"  accuracy    : {acc:.4f}  95% CI [{ci(bs_acc)[0]:.4f}, {ci(bs_acc)[1]:.4f}]")
    print(f"  macro F1    : {mf1:.4f}  95% CI [{ci(bs_mf1)[0]:.4f}, {ci(bs_mf1)[1]:.4f}]")
    print(f"  weighted F1 : {wf1:.4f}  95% CI [{ci(bs_wf1)[0]:.4f}, {ci(bs_wf1)[1]:.4f}]")
else:
    ci = lambda _: (None, None)
    bs_acc = bs_mf1 = bs_wf1 = []

# ── save JSON ─────────────────────────────────────────────────────────────────
out = {
    "model":   "qwen2.5-vl-3b",
    "data":    args.data,
    "n":       int(len(t)),
    "overall": {
        "accuracy":    float(acc),
        "macro_f1":    float(mf1),
        "weighted_f1": float(wf1),
        **({"acc_ci95":  list(ci(bs_acc)),
            "mf1_ci95":  list(ci(bs_mf1)),
            "wf1_ci95":  list(ci(bs_wf1))} if bs_mf1 else {}),
    },
    "per_lab": {r["lab"]: r for r in rows},
}
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved → {OUT_JSON}")
