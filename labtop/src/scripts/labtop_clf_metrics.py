import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import argparse
import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from core.data.reference_ranges import REFERENCE_RANGES, EICU_REFERENCE_RANGES

CLASS_NAMES = ["low", "normal", "high"]

# ── MIMIC aliases ─────────────────────────────────────────────────────────────
_MIMIC_ALIASES = {
    "asparate aminotransferase ( ast )": "ast",
    "alanine aminotransferase ( alt )":  "alanine aminotransferase",
    "lactate dehydrogenase ( ld )":      "lactate dehydrogenase",
    "inr ( pt )":                        "inr",
    "base excess -":                     "base excess",
}

# ── eICU aliases ──────────────────────────────────────────────────────────────
# Keys are the (post _protect_eicu-substitution) normalized lab names that
# appear in eICU label_text; values are canonical EICU_REFERENCE_RANGES keys.
_EICU_ALIASES = {
    "alt ( sgpt )":    "alt",
    "ast ( sgot )":    "ast",
    "o2 sat ( % )":    "o2 sat",
    "- lymphs":        "lymphocytes",
    "- monos":         "monos",
    "- polys":         "polys",
    "- eos":           "eos",
    "- basos":         "basos",
    "base excess -":   "base excess",
    # trailing period is stripped by parse_label's .strip(" ,.")
    "alkaline phos":   "alkaline phos.",
    # "x 1000" is replaced with "xk" by _protect_eicu before digit-joining
    "wbc xk":          "wbc x 1000",
    "platelets xk":    "platelets x 1000",
}


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def _build_lookup(ref_ranges, aliases):
    lut = {_norm(k): v for k, v in ref_ranges.items()}
    lut.update({_norm(k): ref_ranges[v] for k, v in aliases.items()})
    return lut


def _join_digits(text):
    # Sub1: only fuse digit-space-digit when the left digit is NOT preceded by
    # a letter (prevents fusing trailing code digits like pao2/paco2/hco3 with value)
    text = re.sub(r"(?<=[^a-zA-Z]\d) (?=\d)", "", text)
    # Sub2: fuse digit-space-period (e.g. "83 . 0" → "83. 0")
    text = re.sub(r"(?<=\d) (?=\.)", "", text)
    # Sub3: fuse digit-period-space-digit only (prevents fusing abbreviation
    # periods like "phos. 83" while still joining "83. 0" → "83.0")
    text = re.sub(r"(?<=\d\.) (?=\d)", "", text)
    return text


def extract_value(text):
    text = _join_digits(text)
    m = re.findall(r"(?<!\S)-?\d+\.?\d*(?:e[+-]?\d+)?", text)
    return float(m[0]) if m else float("nan")


# "x 1000" ends in digit 0, so even with the [^a-zA-Z] guard on Sub1, "1000 5"
# still gets fused. Replace with a non-digit token before joining.
_EICU_X1000 = re.compile(r'\bx 1000\b')


def _protect_eicu(text):
    return _EICU_X1000.sub('xk', text)


def parse_label(label_text, protect_x1000=False):
    s = label_text.replace("|endofevent|", "").strip()
    if protect_x1000:
        s = _protect_eicu(s)
    text = _join_digits(s)
    # (?<!\S) skips digits that are part of a code name (po2, pco2, co2)
    m = re.search(r"(?<!\S)(-?\d+\.?\d*(?:e[+-]?\d+)?)", text)
    if not m:
        return None, float("nan")
    val = float(m.group(1))
    lab = text[:m.start()].strip()
    lab = re.sub(r"\s+", " ", lab).strip(" ,.")
    return lab, val


def parse_gender(prompt):
    m = re.search(r"gender\s+(male|female|m|f)\b", prompt.lower())
    if not m:
        return None
    g = m.group(1)
    return "male" if g in ("m", "male") else "female"


def severity(value, rng, sex):
    if rng is None or np.isnan(value):
        return None
    if sex in rng:
        low, high = rng[sex]
    else:
        low  = (rng["male"][0] + rng["female"][0]) / 2
        high = (rng["male"][1] + rng["female"][1]) / 2
    return 0 if value < low else (2 if value > high else 1)


SAVE_DIR = "/ssd-shared/julian_output/labtop"


def run_eval(results_path, name_to_range, is_eicu=False):
    with open(results_path) as f:
        results = json.load(f)
    print(f"total items: {len(results)}")

    all_true, all_pred = [], []
    skipped_not_in_ref = 0
    unparseable_pred = 0
    unparseable_truth = 0
    by_lab = defaultdict(lambda: {"true": [], "pred": []})

    for item in results:
        lab, true_val = parse_label(item["label_text"], protect_x1000=is_eicu)
        pred_val      = extract_value(item["generated_text"])
        sex           = parse_gender(item["prompt"])

        rng = name_to_range.get(_norm(lab)) if lab else None
        if rng is None:
            skipped_not_in_ref += 1
            continue

        t = severity(true_val, rng, sex)
        if t is None:
            unparseable_truth += 1
            t = -99  # sentinel: any prediction is wrong

        p = severity(pred_val, rng, sex)
        if p is None:
            unparseable_pred += 1
            p = -1

        all_true.append(t)
        all_pred.append(p)
        by_lab[lab]["true"].append(t)
        by_lab[lab]["pred"].append(p)

    print(f"skipped (not in reference labs)          : {skipped_not_in_ref}")
    print(f"unparseable ground truth (counted wrong) : {unparseable_truth}")
    print(f"unparseable predictions  (counted wrong) : {unparseable_pred}")
    print(f"evaluated                                : {len(all_true)}")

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

    maj_class = int(np.bincount(all_true[all_true >= 0]).argmax())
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

    return {
        "overall": {"accuracy": float(acc), "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1)},
        "per_lab": {r["name"]: {k: (None if np.isnan(v) else float(v)) for k, v in r.items() if k != "name"}
                    for r in rows},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["mimic", "eicu"], default="mimic")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 20, 42])
    args = parser.parse_args()

    is_eicu = args.data == "eicu"
    if is_eicu:
        name_to_range = _build_lookup(EICU_REFERENCE_RANGES, _EICU_ALIASES)
        results_base  = "/ssd-shared/julian_output/labtop/evaluation/results/eicu_{seed}/results.json"
        save_base     = "/ssd-shared/julian_output/labtop/eicu_clf_metrics_seed{seed}.json"
        summary_path  = "/ssd-shared/julian_output/labtop/eicu_clf_metrics_summary.json"
    else:
        name_to_range = _build_lookup(REFERENCE_RANGES, _MIMIC_ALIASES)
        results_base  = "/ssd-shared/julian_output/labtop/evaluation/results/mimic_{seed}/results.json"
        save_base     = "/ssd-shared/julian_output/labtop/mimic_clf_metrics_seed{seed}.json"
        summary_path  = "/ssd-shared/julian_output/labtop/mimic_clf_metrics_summary.json"

    all_macro, all_weighted, all_acc = [], [], []

    for seed in args.seeds:
        results_path = results_base.format(seed=seed)
        save_path    = save_base.format(seed=seed)

        print(f"\n{'='*60}")
        print(f"  {args.data.upper()} seed={seed}  —  {results_path}")
        print(f"{'='*60}")

        out = run_eval(results_path, name_to_range, is_eicu=is_eicu)

        with open(save_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nsaved → {save_path}")

        all_acc.append(out["overall"]["accuracy"])
        all_macro.append(out["overall"]["macro_f1"])
        all_weighted.append(out["overall"]["weighted_f1"])

    print(f"\n{'='*60}")
    print(f"  {args.data.upper()} mean ± std across seeds {args.seeds}")
    print(f"{'='*60}")
    print(f"  accuracy    : {np.mean(all_acc):.4f} ± {np.std(all_acc):.4f}")
    print(f"  macro F1    : {np.mean(all_macro):.4f} ± {np.std(all_macro):.4f}")
    print(f"  weighted F1 : {np.mean(all_weighted):.4f} ± {np.std(all_weighted):.4f}")

    summary = {
        "seeds": args.seeds,
        "accuracy":    {"mean": float(np.mean(all_acc)),      "std": float(np.std(all_acc))},
        "macro_f1":    {"mean": float(np.mean(all_macro)),    "std": float(np.std(all_macro))},
        "weighted_f1": {"mean": float(np.mean(all_weighted)), "std": float(np.std(all_weighted))},
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved summary → {summary_path}")


if __name__ == "__main__":
    main()
