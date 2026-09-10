"""
Naive, Naive(µ), and XGBoost baselines for lab value severity classification.

Naive:    predict last observed value of same lab in window; fall back to training mean.
Naive(µ): always predict training mean for that lab.
XGBoost:  per-lab classifier on [count, mean, min, max] of the 40 lab codes in window.

Run:
    python scripts/ts_baselines.py --data eicu
    python scripts/ts_baselines.py --data mimic
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import math
import numpy as np
import pandas as pd
from collections import defaultdict
from datasets import load_from_disk
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import xgboost as xgb

from core.data.reference_ranges import build_code_id_ranges

# ── CLI ───────────────────────────────────────────────────────────────────────
_p = argparse.ArgumentParser()
_p.add_argument("--data",  choices=["mimic", "eicu"], required=True)
_p.add_argument("--seed",  type=int, default=0)
_p.add_argument("--xgb-max-train", type=int, default=300_000,
                help="Max training samples per lab for XGBoost (0 = all)")
args = _p.parse_args()

# ── paths ─────────────────────────────────────────────────────────────────────
_DIRS = {"eicu": f"{DATA_ROOT}/eicu/updated",
         "mimic": f"{DATA_ROOT}/mimic/updated"}
DIR        = _DIRS[args.data]
TRAIN_DATA = f"{DIR}/ts_train_dataset_full_maxlen610"
TEST_DATA  = f"{DIR}/ts_test_dataset_full_maxlen610"
STATS_PATH = f"{DIR}/event_code_stats_full.json"
SAVE_JSON  = f"{OUTPUT_ROOT}/labtop/baselines_{args.data}_s{args.seed}.json"
os.makedirs(os.path.dirname(SAVE_JSON), exist_ok=True)

CODE_ID_RNG = build_code_id_ranges(STATS_PATH, args.data)

# ── stats ─────────────────────────────────────────────────────────────────────
with open(STATS_PATH) as f:
    stats = json.load(f)
code_info = {s["code_id"]: s for s in stats}
num_codes  = max(code_info) + 1

# averaged (male+female)/2 thresholds → no sex needed
_thresholds: dict[int, tuple[float, float]] = {
    cid: ((rng["male"][0] + rng["female"][0]) / 2,
          (rng["male"][1] + rng["female"][1]) / 2)
    for cid, rng in CODE_ID_RNG.items()
}

# ── vectorised denorm lookup arrays ──────────────────────────────────────────
_mu  = np.zeros(num_codes, dtype=np.float64)
_std = np.ones(num_codes,  dtype=np.float64)
for cid, info in code_info.items():
    if cid < num_codes and info.get("mean") is not None and info.get("std"):
        _mu[cid]  = info["mean"]
        _std[cid] = info["std"]


def classify(raw_val: float, code_id: int) -> int | None:
    thresh = _thresholds.get(code_id)
    if thresh is None or math.isnan(raw_val):
        return None
    lo, hi = thresh
    return 0 if raw_val < lo else (2 if raw_val > hi else 1)


# ── XGBoost feature layout: only lab codes, 4 stats each ─────────────────────
# Features = [count, mean, min, max] for each lab code in sorted order
# Dimension = 40 * 4 = 160  (vs 2956*4 = 11,824 before — 74x smaller)
lab_code_ids  = sorted(CODE_ID_RNG.keys())          # e.g. 40 codes
lab_feat_idx  = {cid: i for i, cid in enumerate(lab_code_ids)}
LAB_SET       = set(lab_code_ids)
LAB_SET_ARR   = np.array(lab_code_ids, dtype=np.int32)
FEAT_DIM      = len(lab_code_ids) * 4
print(f"Feature dim: {FEAT_DIM}  ({len(lab_code_ids)} lab codes × 4 stats)")


def _extract_feat(codes_slice, vals_slice) -> np.ndarray:
    """Vectorised feature extraction for a single window (numpy arrays)."""
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    if len(codes_slice) == 0:
        return feat
    # filter to lab codes only
    mask = np.isin(codes_slice, LAB_SET_ARR)
    if not mask.any():
        return feat
    lc   = codes_slice[mask]
    lv   = vals_slice[mask]
    # denorm in one vectorised step
    lraw = lv * _std[lc] + _mu[lc]
    # per-code stats
    for uc in np.unique(lc):
        fi = lab_feat_idx.get(int(uc))
        if fi is None:
            continue
        vc   = lraw[lc == uc]
        base = fi * 4
        feat[base]     = len(vc)
        feat[base + 1] = vc.mean()
        feat[base + 2] = vc.min()
        feat[base + 3] = vc.max()
    return feat


# ─────────────────────────────────────────────────────────────────────────────
# Build per-lab training arrays for XGBoost (with scan checkpoint)
# ─────────────────────────────────────────────────────────────────────────────
import pickle
SCAN_CKPT = f"{OUTPUT_ROOT}/labtop/xgb_scan_{args.data}_full.pkl"

if os.path.exists(SCAN_CKPT):
    print(f"\n[XGBoost] loading scan checkpoint: {SCAN_CKPT}")
    with open(SCAN_CKPT, "rb") as f:
        xgb_X, xgb_y = pickle.load(f)
    print(f"[XGBoost] loaded {sum(len(v) for v in xgb_X.values()):,} samples across {len(xgb_X)} labs")
else:
    print(f"\n[XGBoost] loading training set for {args.data} …")
    train_ds = load_from_disk(TRAIN_DATA)
    print(f"[XGBoost] {len(train_ds):,} training samples — scanning …")

    xgb_X = defaultdict(list)
    xgb_y = defaultdict(list)
    MAX   = args.xgb_max_train if args.xgb_max_train > 0 else len(train_ds)
    BATCH = 8192

    for start in tqdm(range(0, len(train_ds), BATCH), desc="train scan"):
        end   = min(start + BATCH, len(train_ds))
        batch = train_ds[start:end]
        B     = end - start

        for i in range(B):
            cid = int(batch["target_code"][i])
            if cid not in LAB_SET:
                continue
            if args.xgb_max_train > 0 and len(xgb_X[cid]) >= MAX:
                continue
            raw_target = float(batch["target_value"][i])
            cls = classify(raw_target, cid)
            if cls is None:
                continue
            qi   = int(batch["query_idx"][i])
            carr = np.array(batch["codes"][i][:qi],  dtype=np.int32)
            varr = np.array(batch["values"][i][:qi], dtype=np.float64)
            xgb_X[cid].append(_extract_feat(carr, varr))
            xgb_y[cid].append(cls)

        # stop once every lab has enough samples
        if args.xgb_max_train > 0 and len(xgb_X) >= len(LAB_SET):
            if all(len(xgb_X[c]) >= MAX for c in LAB_SET):
                break

    print(f"[XGBoost] saving scan checkpoint → {SCAN_CKPT}")
    with open(SCAN_CKPT, "wb") as f:
        pickle.dump((xgb_X, xgb_y), f)
    del train_ds

print(f"[XGBoost] training per-lab classifiers …")
xgb_models = {}
for cid in tqdm(sorted(xgb_X.keys()), desc="fit"):
    X = np.stack(xgb_X[cid])
    y = np.array(xgb_y[cid], dtype=np.int32)
    # XGBoost requires all classes [0,1,2] to be present in y
    for missing_cls in set([0, 1, 2]) - set(y.tolist()):
        X = np.vstack([X, X[:1]])
        y = np.append(y, missing_cls)
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        objective="multi:softmax", num_class=3,
        tree_method="hist", device="cpu", verbosity=0, n_jobs=4,
        subsample=0.8, colsample_bytree=0.8,
        random_state=args.seed,
    )
    model.fit(X, y)
    xgb_models[cid] = model
print(f"[XGBoost] trained {len(xgb_models)} lab classifiers")

del xgb_X, xgb_y

# ── training-set means for Naive fallback ─────────────────────────────────────
train_means = {
    cid: code_info[cid]["mean"]
    for cid in LAB_SET
    if cid in code_info and code_info[cid].get("mean") is not None
}

# ─────────────────────────────────────────────────────────────────────────────
# Evaluate on test set
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[Eval] loading test set …")
test_ds = load_from_disk(TEST_DATA)
print(f"[Eval] {len(test_ds):,} test samples")

results = {
    "naive":    {"all_true": [], "all_pred": [], "by_code": defaultdict(lambda: {"true": [], "pred": []})},
    "naive_mu": {"all_true": [], "all_pred": [], "by_code": defaultdict(lambda: {"true": [], "pred": []})},
    "xgboost":  {"all_true": [], "all_pred": [], "by_code": defaultdict(lambda: {"true": [], "pred": []})},
}

BATCH = 8192
for start in tqdm(range(0, len(test_ds), BATCH), desc="eval"):
    end   = min(start + BATCH, len(test_ds))
    batch = test_ds[start:end]
    B     = end - start

    for i in range(B):
        cid      = int(batch["target_code"][i])
        true_cls = classify(float(batch["target_value"][i]), cid)
        if true_cls is None:
            continue

        qi   = int(batch["query_idx"][i])
        carr = np.array(batch["codes"][i][:qi],  dtype=np.int32)
        varr = np.array(batch["values"][i][:qi], dtype=np.float64)

        # ── Naive ─────────────────────────────────────────────────────────────
        prior = np.where(carr == cid)[0]
        if len(prior):
            naive_raw = float(varr[prior[-1]]) * _std[cid] + _mu[cid]
        else:
            naive_raw = train_means.get(cid, float("nan"))
        naive_cls = classify(naive_raw, cid)
        if naive_cls is not None:
            results["naive"]["all_true"].append(true_cls)
            results["naive"]["all_pred"].append(naive_cls)
            results["naive"]["by_code"][cid]["true"].append(true_cls)
            results["naive"]["by_code"][cid]["pred"].append(naive_cls)

        # ── Naive-µ ───────────────────────────────────────────────────────────
        mu_cls = classify(train_means.get(cid, float("nan")), cid)
        if mu_cls is not None:
            results["naive_mu"]["all_true"].append(true_cls)
            results["naive_mu"]["all_pred"].append(mu_cls)
            results["naive_mu"]["by_code"][cid]["true"].append(true_cls)
            results["naive_mu"]["by_code"][cid]["pred"].append(mu_cls)

        # ── XGBoost ───────────────────────────────────────────────────────────
        if cid in xgb_models:
            feat    = _extract_feat(carr, varr).reshape(1, -1)
            xgb_cls = int(xgb_models[cid].predict(feat)[0])
            results["xgboost"]["all_true"].append(true_cls)
            results["xgboost"]["all_pred"].append(xgb_cls)
            results["xgboost"]["by_code"][cid]["true"].append(true_cls)
            results["xgboost"]["by_code"][cid]["pred"].append(xgb_cls)

# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["low", "normal", "high"]
out = {}

for name, data in results.items():
    t = np.array(data["all_true"])
    p = np.array(data["all_pred"])
    acc = accuracy_score(t, p)
    mf1 = f1_score(t, p, average="macro",    labels=[0, 1, 2], zero_division=0)
    wf1 = f1_score(t, p, average="weighted", labels=[0, 1, 2], zero_division=0)

    print(f"\n{'='*55}")
    print(f"  {name.upper():<12}  n={len(t):,}")
    print(f"{'='*55}")
    print(f"  accuracy      : {acc:.4f}")
    print(f"  macro F1      : {mf1:.4f}")
    print(f"  weighted F1   : {wf1:.4f}")
    print(f"\n  per-class:")
    for c, cname in enumerate(CLASS_NAMES):
        mask = t == c
        if not mask.any():
            continue
        ca  = (p[mask] == c).mean()
        cf1 = f1_score(t == c, p == c, zero_division=0)
        print(f"    {cname:6s}  support={mask.sum():6d}  acc={ca:.4f}  f1={cf1:.4f}")

    rows = []
    for cid, d in data["by_code"].items():
        lt = np.array(d["true"]); lp = np.array(d["pred"])
        rows.append({
            "lab":      code_info.get(cid, {}).get("code_name", str(cid)),
            "n":        len(lt),
            "acc":      accuracy_score(lt, lp),
            "macro_f1": f1_score(lt, lp, average="macro", labels=[0,1,2], zero_division=0),
        })
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print(f"\n  per-lab (top 10 by macro-F1):")
    print(df[["lab", "n", "acc", "macro_f1"]].head(10).to_string(index=False))

    out[name] = {
        "overall": {"accuracy": float(acc), "macro_f1": float(mf1), "weighted_f1": float(wf1)},
        "per_lab": {
            code_info.get(cid, {}).get("code_name", str(cid)): {
                "n": len(d["true"]),
                "accuracy": float(accuracy_score(np.array(d["true"]), np.array(d["pred"]))),
                "macro_f1": float(f1_score(np.array(d["true"]), np.array(d["pred"]),
                                           average="macro", labels=[0,1,2], zero_division=0)),
            }
            for cid, d in data["by_code"].items()
        },
    }

with open(SAVE_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved → {SAVE_JSON}")
