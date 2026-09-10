"""
XGBoost with featurized target-analyte features:
  - original 4-stat features per lab code (count, mean, min, max)
  - last observed value of target analyte
  - time since last draw of target analyte
  - slope (linear trend) of target analyte over window

Uses maxlen2048 datasets for fair comparison with CTC-2048.

Run:
    python scripts/xgb_featurized.py --data mimic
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
import pickle

from core.data.reference_ranges import build_code_id_ranges

_p = argparse.ArgumentParser()
_p.add_argument("--data", choices=["mimic", "eicu"], required=True)
_p.add_argument("--seed", type=int, default=0)
_p.add_argument("--xgb-max-train", type=int, default=300_000)
args = _p.parse_args()

_DIRS = {"eicu": f"{DATA_ROOT}/eicu/updated",
         "mimic": f"{DATA_ROOT}/mimic/updated"}
DIR        = _DIRS[args.data]
TRAIN_DATA = f"{DIR}/ts_train_dataset_full_maxlen2048"
TEST_DATA  = f"{DIR}/ts_test_dataset_full_maxlen2048"
STATS_PATH = f"{DIR}/event_code_stats_full.json"
SCAN_CKPT  = f"{OUTPUT_ROOT}/labtop/xgb_featurized_scan_{args.data}.pkl"
SAVE_JSON  = f"{OUTPUT_ROOT}/labtop/baselines_featurized_{args.data}_s{args.seed}.json"
os.makedirs(os.path.dirname(SAVE_JSON), exist_ok=True)

CODE_ID_RNG = build_code_id_ranges(STATS_PATH, args.data)

with open(STATS_PATH) as f:
    stats = json.load(f)
code_info = {s["code_id"]: s for s in stats}
num_codes  = max(code_info) + 1

_thresholds = {
    cid: ((rng["male"][0] + rng["female"][0]) / 2,
          (rng["male"][1] + rng["female"][1]) / 2)
    for cid, rng in CODE_ID_RNG.items()
}

_mu  = np.zeros(num_codes, dtype=np.float64)
_std = np.ones(num_codes,  dtype=np.float64)
for cid, info in code_info.items():
    if cid < num_codes and info.get("mean") is not None and info.get("std"):
        _mu[cid]  = info["mean"]
        _std[cid] = info["std"]


def classify(raw_val, code_id):
    thresh = _thresholds.get(code_id)
    if thresh is None or math.isnan(raw_val):
        return None
    lo, hi = thresh
    return 0 if raw_val < lo else (2 if raw_val > hi else 1)


lab_code_ids = sorted(CODE_ID_RNG.keys())
lab_feat_idx = {cid: i for i, cid in enumerate(lab_code_ids)}
LAB_SET      = set(lab_code_ids)
LAB_SET_ARR  = np.array(lab_code_ids, dtype=np.int32)
BASE_FEAT_DIM = len(lab_code_ids) * 4
EXTRA_FEATS   = 3   # last_val, time_since_last, slope
FEAT_DIM      = BASE_FEAT_DIM + EXTRA_FEATS
print(f"Feature dim: {FEAT_DIM}  ({len(lab_code_ids)} labs × 4 stats + {EXTRA_FEATS} target feats)")


def _extract_feat(codes_slice, vals_slice, times_slice, target_cid) -> np.ndarray:
    feat = np.zeros(FEAT_DIM, dtype=np.float32)

    # base 4-stat features
    if len(codes_slice) > 0:
        mask = np.isin(codes_slice, LAB_SET_ARR)
        if mask.any():
            lc   = codes_slice[mask]
            lv   = vals_slice[mask]
            lraw = lv * _std[lc] + _mu[lc]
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

    # extra target-analyte features
    target_mask = codes_slice == target_cid
    target_idxs = np.where(target_mask)[0]

    if len(target_idxs) > 0:
        tv = vals_slice[target_idxs] * _std[target_cid] + _mu[target_cid]
        tt = times_slice[target_idxs]
        last_val      = float(tv[-1])
        last_time     = float(tt[-1])
        query_time    = float(times_slice[-1]) if len(times_slice) > 0 else last_time
        time_since    = query_time - last_time

        # slope via linear regression over target draws
        if len(tv) >= 2:
            tt_norm = tt - tt[0]
            denom   = np.dot(tt_norm, tt_norm)
            slope   = float(np.dot(tt_norm, tv) / denom) if denom > 0 else 0.0
        else:
            slope = 0.0

        feat[BASE_FEAT_DIM]     = last_val
        feat[BASE_FEAT_DIM + 1] = time_since
        feat[BASE_FEAT_DIM + 2] = slope
    # if no prior draw: features stay 0 (model learns this pattern)

    return feat


# ── build training data ──────────────────────────────────────────────────────
PARTIAL_CKPT = SCAN_CKPT + ".partial"

def _save_partial(xgb_X, xgb_y, batch_idx):
    with open(PARTIAL_CKPT, "wb") as f:
        pickle.dump((xgb_X, xgb_y, batch_idx), f)

if os.path.exists(SCAN_CKPT):
    print(f"\n[XGBoost] loading scan checkpoint: {SCAN_CKPT}")
    with open(SCAN_CKPT, "rb") as f:
        xgb_X, xgb_y = pickle.load(f)
    print(f"[XGBoost] loaded {sum(len(v) for v in xgb_X.values()):,} samples across {len(xgb_X)} labs")
else:
    # resume from partial checkpoint if available
    resume_batch = 0
    xgb_X = defaultdict(list)
    xgb_y = defaultdict(list)
    if os.path.exists(PARTIAL_CKPT):
        print(f"\n[XGBoost] resuming from partial checkpoint: {PARTIAL_CKPT}")
        with open(PARTIAL_CKPT, "rb") as f:
            xgb_X, xgb_y, resume_batch = pickle.load(f)
        print(f"[XGBoost] resumed at batch {resume_batch}, {sum(len(v) for v in xgb_X.values()):,} samples so far")

    print(f"\n[XGBoost] loading training set …")
    train_ds = load_from_disk(TRAIN_DATA)
    train_ds = train_ds.with_format("numpy")
    print(f"[XGBoost] {len(train_ds):,} training samples — scanning from batch {resume_batch} …")

    MAX   = args.xgb_max_train if args.xgb_max_train > 0 else len(train_ds)
    BATCH = 32768
    SAVE_EVERY = 20  # save partial checkpoint every N batches

    counts = defaultdict(int, {cid: len(v) for cid, v in xgb_X.items()})
    all_batches = list(range(0, len(train_ds), BATCH))

    for batch_num, start in enumerate(tqdm(all_batches, desc="train scan")):
        if batch_num < resume_batch:
            continue
        end   = min(start + BATCH, len(train_ds))
        batch = train_ds[start:end]

        target_codes  = np.array(batch["target_code"],  dtype=np.int32)
        target_values = np.array(batch["target_value"], dtype=np.float64)
        query_idxs    = np.array(batch["query_idx"],    dtype=np.int64)

        for i in np.where(np.isin(target_codes, LAB_SET_ARR))[0]:
            cid = int(target_codes[i])
            if args.xgb_max_train > 0 and counts[cid] >= MAX:
                continue
            raw_target = float(target_values[i])
            cls = classify(raw_target, cid)
            if cls is None:
                continue
            qi   = int(query_idxs[i])
            carr = np.array(batch["codes"][i][:qi],  dtype=np.int32)
            varr = np.array(batch["values"][i][:qi], dtype=np.float64)
            tarr = np.array(batch["times"][i][:qi],  dtype=np.float64)
            xgb_X[cid].append(_extract_feat(carr, varr, tarr, cid))
            xgb_y[cid].append(cls)
            counts[cid] += 1

        if (batch_num + 1) % SAVE_EVERY == 0:
            _save_partial(xgb_X, xgb_y, batch_num + 1)
            print(f"[XGBoost] partial checkpoint saved at batch {batch_num + 1}")

        if args.xgb_max_train > 0 and len(counts) >= len(LAB_SET):
            if all(counts[c] >= MAX for c in LAB_SET):
                print(f"[XGBoost] all labs reached {MAX} samples, stopping early")
                break

    print(f"[XGBoost] saving final scan checkpoint → {SCAN_CKPT}")
    with open(SCAN_CKPT, "wb") as f:
        pickle.dump((xgb_X, xgb_y), f)
    if os.path.exists(PARTIAL_CKPT):
        os.remove(PARTIAL_CKPT)
    del train_ds

# ── fit models ───────────────────────────────────────────────────────────────
print(f"[XGBoost] training per-lab classifiers …")
xgb_models = {}
for cid in tqdm(sorted(xgb_X.keys()), desc="fit"):
    X = np.stack(xgb_X[cid])
    y = np.array(xgb_y[cid], dtype=np.int32)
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

train_means = {
    cid: code_info[cid]["mean"]
    for cid in LAB_SET
    if cid in code_info and code_info[cid].get("mean") is not None
}

# ── evaluate ─────────────────────────────────────────────────────────────────
print(f"\n[Eval] loading test set: {TEST_DATA}")
test_ds = load_from_disk(TEST_DATA)
test_ds = test_ds.with_format("numpy")
print(f"[Eval] {len(test_ds):,} test samples")

all_true, all_pred, all_naive, all_last_val = [], [], [], []
by_code = defaultdict(lambda: {"true": [], "pred": []})

BATCH = 32768
model_cids = np.array(list(xgb_models.keys()), dtype=np.int32)
for start in tqdm(range(0, len(test_ds), BATCH), desc="eval"):
    end   = min(start + BATCH, len(test_ds))
    batch = test_ds[start:end]

    target_codes  = np.array(batch["target_code"],  dtype=np.int32)
    target_values = np.array(batch["target_value"], dtype=np.float64)
    query_idxs    = np.array(batch["query_idx"],    dtype=np.int64)

    for i in np.where(np.isin(target_codes, model_cids))[0]:
        cid      = int(target_codes[i])
        raw_target = float(target_values[i])
        true_cls = classify(raw_target, cid)
        if true_cls is None:
            continue

        qi   = int(query_idxs[i])
        carr = np.array(batch["codes"][i][:qi],  dtype=np.int32)
        varr = np.array(batch["values"][i][:qi], dtype=np.float64)
        tarr = np.array(batch["times"][i][:qi],  dtype=np.float64)

        # last observed value of target analyte for transition detection
        prior = np.where(carr == cid)[0]
        if len(prior) > 0:
            last_raw = float(varr[prior[-1]]) * _std[cid] + _mu[cid]
            naive_cls = classify(last_raw, cid)
        else:
            naive_cls = None

        feat     = _extract_feat(carr, varr, tarr, cid).reshape(1, -1)
        pred_cls = int(xgb_models[cid].predict(feat)[0])

        all_true.append(true_cls)
        all_pred.append(pred_cls)
        all_naive.append(naive_cls)
        by_code[cid]["true"].append(true_cls)
        by_code[cid]["pred"].append(pred_cls)

t = np.array(all_true)
p = np.array(all_pred)
acc = accuracy_score(t, p)
mf1 = f1_score(t, p, average="macro",    labels=[0,1,2], zero_division=0)
wf1 = f1_score(t, p, average="weighted", labels=[0,1,2], zero_division=0)

print(f"\n{'='*55}")
print(f"  XGBoost (featurized)  n={len(t):,}")
print(f"{'='*55}")
print(f"  accuracy    : {acc:.4f}")
print(f"  macro F1    : {mf1:.4f}")
print(f"  weighted F1 : {wf1:.4f}")

rows = []
for cid, d in by_code.items():
    lt = np.array(d["true"]); lp = np.array(d["pred"])
    rows.append({
        "lab":      code_info.get(cid, {}).get("code_name", str(cid)),
        "n":        len(lt),
        "macro_f1": f1_score(lt, lp, average="macro", labels=[0,1,2], zero_division=0),
    })
df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
print(f"\n  per-lab (top 10):")
print(df[["lab","n","macro_f1"]].head(10).to_string(index=False))

# ── transition subset ─────────────────────────────────────────────────────────
trans_mask = np.array([
    n is not None and t != n
    for t, n in zip(all_true, all_naive)
])
t_trans = np.array(all_true)[trans_mask]
p_trans = np.array(all_pred)[trans_mask]
print(f"\n{'='*55}")
print(f"  TRANSITION SUBSET  n={trans_mask.sum():,} ({trans_mask.mean()*100:.1f}% of eval)")
print(f"{'='*55}")
print(f"  accuracy    : {accuracy_score(t_trans, p_trans):.4f}")
print(f"  macro F1    : {f1_score(t_trans, p_trans, average='macro', labels=[0,1,2], zero_division=0):.4f}")

out = {
    "overall": {"accuracy": float(acc), "macro_f1": float(mf1), "weighted_f1": float(wf1)},
    "per_lab": {
        code_info.get(cid, {}).get("code_name", str(cid)): {
            "n": len(d["true"]),
            "macro_f1": float(f1_score(np.array(d["true"]), np.array(d["pred"]),
                                       average="macro", labels=[0,1,2], zero_division=0)),
        }
        for cid, d in by_code.items()
    },
}
with open(SAVE_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved → {SAVE_JSON}")
