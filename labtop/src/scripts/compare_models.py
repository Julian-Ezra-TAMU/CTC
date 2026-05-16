import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import numpy as np
import pandas as pd

LABTOP_JSON = "/ssd-shared/julian_output/labtop/labtop_clf_metrics.json"
TSCLF_JSON  = "/ssd-shared/julian_output/labtop/ts_clf_metrics.json"


def main():
    with open(LABTOP_JSON) as f:
        labtop = json.load(f)
    with open(TSCLF_JSON) as f:
        tsclf = json.load(f)

    # ---- overall ----
    print("=== Overall comparison ===")
    print(f"{'Metric':<15} {'LabTOP':>10} {'TS-Clf':>10}")
    print("-" * 37)
    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        l = labtop["overall"][metric]
        t = tsclf["overall"][metric]
        print(f"{metric:<15} {l:>10.4f} {t:>10.4f}")

    # ---- per-lab ----
    all_labs = sorted(set(labtop["per_lab"]) | set(tsclf["per_lab"]))

    rows = []
    for lab in all_labs:
        l = labtop["per_lab"].get(lab, {})
        t = tsclf["per_lab"].get(lab, {})
        rows.append({
            "lab":            lab,
            "labtop_count":   l.get("count"),
            "labtop_acc":     l.get("acc"),
            "labtop_f1":      l.get("macro_f1"),
            "labtop_low":     l.get("low_acc"),
            "labtop_hi":      l.get("hi_acc"),
            "tsclf_count":    t.get("count"),
            "tsclf_acc":      t.get("acc"),
            "tsclf_f1":       t.get("macro_f1"),
            "tsclf_low":      t.get("low_acc"),
            "tsclf_hi":       t.get("hi_acc"),
        })

    df = pd.DataFrame(rows)
    df["f1_delta"] = df["tsclf_f1"] - df["labtop_f1"]
    df = df.sort_values("labtop_f1", ascending=False)

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 30)

    print(f"\n=== Per-lab comparison (sorted by LabTOP macro F1) ===")
    print(df[["lab", "labtop_count", "labtop_acc", "labtop_f1", "labtop_low", "labtop_hi",
              "tsclf_count",  "tsclf_acc",  "tsclf_f1",  "tsclf_low",  "tsclf_hi",
              "f1_delta"]].to_string(index=False))

    # ---- summary ----
    shared = df.dropna(subset=["labtop_f1", "tsclf_f1"])
    n_better = (shared["f1_delta"] > 0).sum()
    n_worse  = (shared["f1_delta"] < 0).sum()
    print(f"\nTS-Clf better on {n_better}/{len(shared)} labs, worse on {n_worse}/{len(shared)} labs")
    print(f"Mean F1 delta (ts_clf - labtop): {shared['f1_delta'].mean():.4f}")


if __name__ == "__main__":
    main()
