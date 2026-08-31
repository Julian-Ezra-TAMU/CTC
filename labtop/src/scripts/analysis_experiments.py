"""
CPU analysis experiments using inference parquet:
  1. Featurized XGBoost (last_obs_val, time_since_last, slope + per-code aggregates)
  2. Transition-subset metrics (true class != last observed class)
  3. Patient-clustered bootstrap CIs
  5. Co-draw frequency vs attention (co-draw part only)
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from scipy import stats as scipy_stats

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not installed; skipping XGBoost experiment")


# ─── 1. Featurized XGBoost ────────────────────────────────────────────────────

def build_xgb_features(df):
    """
    Per-example features:
      - last_obs_val (z-scored value of last same-code observation)
      - time_since_last (log1p minutes since last same-code obs)
      - slope (rate of change between last two same-code obs)
      - seq_len (total context length)
    One-hot encode the target code (top-N by frequency).
    """
    feats = pd.DataFrame({
        "last_obs_val":    df["last_obs_val"].fillna(0.0),
        "time_since_last": df["time_since_last"].fillna(0.0),
        "slope":           df["slope"].fillna(0.0),
        "has_last_obs":    (~df["last_obs_val"].isna()).astype(float),
        "seq_len":         df["seq_len"].fillna(0.0),
    })
    # code dummies (top 40 codes)
    top_codes = df["code"].value_counts().head(40).index
    for c in top_codes:
        feats[f"code_{c}"] = (df["code"] == c).astype(float)
    return feats


def run_xgboost(df, out_path):
    if not HAS_XGB:
        return None

    print("\n=== Experiment 1: Featurized XGBoost ===")
    # use only examples with a last observation (otherwise features are empty)
    has_obs = df["last_obs_class"] >= 0
    print(f"  Examples with prior observation: {has_obs.sum():,} / {len(df):,} ({has_obs.mean():.1%})")

    X = build_xgb_features(df).values.astype(np.float32)
    y = df["label"].values

    # naive baseline: predict last observed class
    naive_pred = np.where(has_obs, df["last_obs_class"], 1)  # fallback to normal
    naive_f1   = f1_score(y, naive_pred, average="macro")
    naive_acc  = accuracy_score(y, naive_pred)
    print(f"  Naive (last obs):  acc={naive_acc:.4f}  macro_f1={naive_f1:.4f}")

    # xgboost
    clf = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        use_label_encoder=False, eval_metric="mlogloss",
        tree_method="hist", n_jobs=16, random_state=42,
    )
    # 80/20 split by index (test set already held out; split for XGB train/eval)
    n = len(df)
    train_idx = np.arange(int(0.8 * n))
    test_idx  = np.arange(int(0.8 * n), n)
    print(f"  Fitting XGBoost on {len(train_idx):,} examples...")
    clf.fit(X[train_idx], y[train_idx], verbose=10)
    xgb_pred = clf.predict(X[test_idx])
    xgb_f1   = f1_score(y[test_idx], xgb_pred, average="macro")
    xgb_acc  = accuracy_score(y[test_idx], xgb_pred)
    print(f"  XGBoost (featurized): acc={xgb_acc:.4f}  macro_f1={xgb_f1:.4f}")

    # our model on same test_idx slice
    our_pred = df["pred_class"].values[test_idx]
    our_f1   = f1_score(y[test_idx], our_pred, average="macro")
    our_acc  = accuracy_score(y[test_idx], our_pred)
    print(f"  Ours (CTC-2048):      acc={our_acc:.4f}  macro_f1={our_f1:.4f}")

    result = pd.DataFrame([
        {"model": "Naive (last obs)", "acc": naive_acc, "macro_f1": naive_f1},
        {"model": "XGBoost (featurized)", "acc": xgb_acc, "macro_f1": xgb_f1},
        {"model": "CTC-2048", "acc": our_acc, "macro_f1": our_f1},
    ])
    result.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")
    return clf


# ─── 2. Transition-subset metrics ─────────────────────────────────────────────

def run_transition_subset(df, xgb_model=None, out_path="/tmp/transition_metrics.csv"):
    print("\n=== Experiment 2: Transition-subset metrics ===")

    has_obs  = df["last_obs_class"] >= 0
    # transition: true label differs from last observed class
    transition = has_obs & (df["label"] != df["last_obs_class"])
    stable     = has_obs & (df["label"] == df["last_obs_class"])

    print(f"  Has prior obs:  {has_obs.sum():,} ({has_obs.mean():.1%})")
    print(f"  Transition:     {transition.sum():,} ({transition.mean():.1%} of all, "
          f"{transition.sum()/has_obs.sum():.1%} of obs)")
    print(f"  Stable:         {stable.sum():,}")

    sub = df[transition].copy()
    y   = sub["label"].values

    # naive: predict last observed class (will always be wrong on transition subset by definition)
    naive_pred = sub["last_obs_class"].values
    naive_f1   = f1_score(y, naive_pred, average="macro")
    naive_acc  = accuracy_score(y, naive_pred)

    # our model
    our_pred = sub["pred_class"].values
    our_f1   = f1_score(y, our_pred, average="macro")
    our_acc  = accuracy_score(y, our_pred)

    print(f"\n  On transition subset (n={len(sub):,}):")
    print(f"  Naive (last obs):  acc={naive_acc:.4f}  macro_f1={naive_f1:.4f}  [expected ~0 for transitions]")
    print(f"  CTC-2048:          acc={our_acc:.4f}  macro_f1={our_f1:.4f}")

    rows = [
        {"model": "Naive (last obs)", "subset": "transition", "n": len(sub),
         "acc": naive_acc, "macro_f1": naive_f1},
        {"model": "CTC-2048", "subset": "transition", "n": len(sub),
         "acc": our_acc, "macro_f1": our_f1},
    ]

    # XGBoost on transition subset
    if xgb_model is not None and HAS_XGB:
        X_sub = build_xgb_features(sub).values.astype(np.float32)
        xgb_pred = xgb_model.predict(X_sub)
        xgb_f1   = f1_score(y, xgb_pred, average="macro")
        xgb_acc  = accuracy_score(y, xgb_pred)
        print(f"  XGBoost:           acc={xgb_acc:.4f}  macro_f1={xgb_f1:.4f}")
        rows.append({"model": "XGBoost (featurized)", "subset": "transition", "n": len(sub),
                     "acc": xgb_acc, "macro_f1": xgb_f1})

    # also report on stable subset for contrast
    sub_s = df[stable].copy()
    y_s   = sub_s["label"].values
    our_f1_s  = f1_score(y_s, sub_s["pred_class"].values, average="macro")
    naive_f1_s = f1_score(y_s, sub_s["last_obs_class"].values, average="macro")
    print(f"\n  On stable subset (n={len(sub_s):,}):")
    print(f"  Naive (last obs):  macro_f1={naive_f1_s:.4f}")
    print(f"  CTC-2048:          macro_f1={our_f1_s:.4f}")
    rows += [
        {"model": "Naive (last obs)", "subset": "stable", "n": len(sub_s),
         "acc": accuracy_score(y_s, sub_s["last_obs_class"].values), "macro_f1": naive_f1_s},
        {"model": "CTC-2048", "subset": "stable", "n": len(sub_s),
         "acc": accuracy_score(y_s, sub_s["pred_class"].values), "macro_f1": our_f1_s},
    ]

    result = pd.DataFrame(rows)
    result.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")
    return result


# ─── 3. Patient-clustered bootstrap CIs ───────────────────────────────────────

def bootstrap_clustered(df, metric_fn, cluster_col="stay_idx",
                         n_boot=1000, ci=0.95, seed=42):
    """Bootstrap CIs by resampling clusters (stay_idx) with replacement."""
    from tqdm import tqdm
    rng      = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    # precompute index arrays per cluster for fast sampling
    stay_arr = df[cluster_col].values
    cluster_map = {c: np.where(stay_arr == c)[0] for c in tqdm(clusters, desc="  Building cluster map")}
    labels_arr = df["label"].values
    pred_arr   = df["pred_class"].values

    estimates = []
    for _ in tqdm(range(n_boot), desc="  Bootstrap"):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        idx = np.concatenate([cluster_map[c] for c in sampled])
        boot_labels = labels_arr[idx]
        boot_preds  = pred_arr[idx]
        # wrap in a minimal df for metric_fn
        boot_df = pd.DataFrame({"label": boot_labels, "pred_class": boot_preds})
        estimates.append(metric_fn(boot_df))
    estimates = np.array(estimates)
    lo = np.percentile(estimates, (1 - ci) / 2 * 100)
    hi = np.percentile(estimates, (1 + ci) / 2 * 100)
    return np.mean(estimates), lo, hi


def run_clustered_bootstrap(df, out_path="/tmp/clustered_ci_real.csv"):
    print("\n=== Experiment 3: Patient-clustered bootstrap CIs ===")

    def macro_f1(d): return f1_score(d["label"], d["pred_class"], average="macro")
    def accuracy(d): return accuracy_score(d["label"], d["pred_class"])

    print("  Bootstrapping macro F1 (n_boot=1000)...")
    mean_f1, lo_f1, hi_f1 = bootstrap_clustered(df, macro_f1)
    print(f"  Macro F1: {mean_f1:.4f}  95% CI [{lo_f1:.4f}, {hi_f1:.4f}]")

    print("  Bootstrapping accuracy...")
    mean_acc, lo_acc, hi_acc = bootstrap_clustered(df, accuracy)
    print(f"  Accuracy: {mean_acc:.4f}  95% CI [{lo_acc:.4f}, {hi_acc:.4f}]")

    result = pd.DataFrame([
        {"metric": "macro_f1", "mean": mean_f1, "ci_lo": lo_f1, "ci_hi": hi_f1},
        {"metric": "accuracy", "mean": mean_acc, "ci_lo": lo_acc, "ci_hi": hi_acc},
    ])
    result.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")
    return result


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="/tmp/inference_mimic_best.parquet")
    parser.add_argument("--out-dir", default="/tmp")
    parser.add_argument("--n-boot",  type=int, default=1000)
    args = parser.parse_args()

    print(f"Loading {args.parquet}...")
    df = pd.read_parquet(args.parquet)
    print(f"  {len(df):,} examples, {df['code'].nunique()} unique codes")
    print(f"  Overall acc={accuracy_score(df['label'], df['pred_class']):.4f}  "
          f"macro_f1={f1_score(df['label'], df['pred_class'], average='macro'):.4f}")

    xgb = run_xgboost(df, os.path.join(args.out_dir, "xgb_results.csv"))
    run_transition_subset(df, xgb_model=xgb,
                          out_path=os.path.join(args.out_dir, "transition_metrics.csv"))
    run_clustered_bootstrap(df, out_path=os.path.join(args.out_dir, "clustered_ci.csv"))

    print("\nAll experiments done.")


if __name__ == "__main__":
    main()
