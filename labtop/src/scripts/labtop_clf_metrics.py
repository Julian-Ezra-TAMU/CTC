import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from core.data.reference_ranges import CODE_ID_RANGES

RESULTS_PATH = "/ssd-shared/julian_data/mimic/results.json"
STATS_PATH   = "/ssd-shared/julian_data/mimic/event_code_stats.json"
CLASS_NAMES  = ["low", "normal", "high"]


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def extract_value(text):
    text = re.sub(r"(?<=\d) (?=\d)", "", text)
    text = re.sub(r"(?<=\d) (?=\.)", "", text)
    text = re.sub(r"(?<=\.) (?=\d)", "", text)
    m = re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", text)
    return float(m[0]) if m else float("nan")


def parse_label(label_text):
    s = label_text.replace("|endofevent|", "").strip()
    text = re.sub(r"(?<=\d) (?=\d)", "", s)
    text = re.sub(r"(?<=\d) (?=\.)", "", text)
    text = re.sub(r"(?<=\.) (?=\d)", "", text)
    m = re.search(r"(-?\d+\.?\d*(?:e[+-]?\d+)?)", text)
    if not m:
        return None, float("nan")
    val  = float(m.group(1))
    lab  = s[:m.start()].strip()
    # clean up tokenization artifacts in lab name
    lab  = re.sub(r"\s+", " ", lab).strip(" ,.")
    return lab, val


def parse_gender(prompt):
    m = re.search(r"gender\s+([mf])\b", prompt.lower())
    if m:
        return "male" if m.group(1) == "m" else "female"
    return None


def severity(value, rng, sex):
    if rng is None or np.isnan(value):
        return None
    if sex in rng:
        low, high = rng[sex]
    else:
        low  = (rng["male"][0] + rng["female"][0]) / 2
        high = (rng["male"][1] + rng["female"][1]) / 2
    return 0 if value < low else (2 if value > high else 1)


SAVE_JSON = "/ssd-shared/julian_output/labtop/labtop_clf_metrics.json"


def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    # Build exact name → range map for only our 44 code IDs
    name_to_range = {_norm(s["code_name"]): CODE_ID_RANGES[s["code_id"]]
                     for s in stats if s["code_id"] in CODE_ID_RANGES}

    with open(RESULTS_PATH) as f:
        results = json.load(f)
    print(f"total items: {len(results)}")
    print(f"evaluating against {len(name_to_range)} lab codes")

    all_true, all_pred = [], []
    skipped_no_truth = 0
    unparseable_pred = 0
    no_range = 0
    by_lab = defaultdict(lambda: {"true": [], "pred": []})

    for item in results:
        lab, true_val = parse_label(item["label_text"])
        pred_val      = extract_value(item["generated_text"])
        sex           = parse_gender(item["prompt"])

        rng = name_to_range.get(_norm(lab)) if lab else None
        if rng is None:
            no_range += 1

        t = severity(true_val, rng, sex)
        if t is None:
            # Can't determine ground truth — skip entirely
            skipped_no_truth += 1
            continue

        p = severity(pred_val, rng, sex)
        if p is None:
            # Unparseable prediction → counts as wrong (-1 never matches 0/1/2)
            unparseable_pred += 1
            p = -1

        all_true.append(t)
        all_pred.append(p)
        by_lab[lab]["true"].append(t)
        by_lab[lab]["pred"].append(p)

    print(f"skipped (no ground truth range)  : {skipped_no_truth}")
    print(f"no clinical range found          : {no_range}")
    print(f"unparseable predictions (wrong)  : {unparseable_pred}")
    print(f"evaluated                        : {len(all_true)}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)

    acc         = (all_true == all_pred).mean()
    macro_f1    = f1_score(all_true, all_pred, average="macro",    labels=[0,1,2], zero_division=0)
    weighted_f1 = f1_score(all_true, all_pred, average="weighted", labels=[0,1,2], zero_division=0)

    print(f"\n=== LabTOP severity classification results ===")
    print(f"  accuracy      : {acc:.4f}")
    print(f"  macro F1      : {macro_f1:.4f}")
    print(f"  weighted F1   : {weighted_f1:.4f}")

    print(f"\n  per-class breakdown:")
    for c, name in enumerate(CLASS_NAMES):
        mask = all_true == c
        n    = mask.sum()
        if n == 0:
            continue
        class_acc = (all_pred[mask] == c).mean()
        class_f1  = f1_score(all_true == c, all_pred == c, zero_division=0)
        print(f"    {name:6s} — support={n:6d}  acc={class_acc:.4f}  F1={class_f1:.4f}")

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    print(f"\n  confusion matrix (rows=true, cols=pred):")
    print(f"              {'  '.join(f'{n:>8s}' for n in CLASS_NAMES)}")
    for i, row_name in enumerate(CLASS_NAMES):
        row_total = cm[i].sum()
        pcts = [f"{v/row_total*100:7.1f}%" if row_total > 0 else "     n/a" for v in cm[i]]
        print(f"  true {row_name:6s}  {'  '.join(pcts)}")

    maj_class = int(np.bincount(all_true).argmax())
    maj_acc   = (all_true == maj_class).mean()
    print(f"\n  majority-class baseline (always predict '{CLASS_NAMES[maj_class]}'): acc={maj_acc:.4f}")

    rows = []
    for lab, data in by_lab.items():
        t = np.array(data["true"])
        p = np.array(data["pred"])
        lab_acc = accuracy_score(t, p)
        lab_f1  = f1_score(t, p, average="macro", zero_division=0)
        low_acc = (p[t == 0] == 0).mean() if (t == 0).any() else float("nan")
        hi_acc  = (p[t == 2] == 2).mean() if (t == 2).any() else float("nan")
        rows.append({"name": lab, "count": len(t), "acc": lab_acc,
                     "macro_f1": lab_f1, "low_acc": low_acc, "hi_acc": hi_acc})

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 50)
    print(f"\n=== per-lab results ===")
    print(df[["name", "count", "acc", "macro_f1", "low_acc", "hi_acc"]].to_string(index=False))

    out = {
        "overall": {"accuracy": float(acc), "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1)},
        "per_lab": {r["name"]: {k: (None if np.isnan(v) else float(v)) for k, v in r.items() if k != "name"}
                    for r in rows},
    }
    with open(SAVE_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved → {SAVE_JSON}")


if __name__ == "__main__":
    main()
