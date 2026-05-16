import sys
import os
import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from core.utils.metrics import PerformanceEvaluator

RESULTS_PATH = "/ssd-shared/julian_output/labtop/trained_models/mimiciv/Our_model/64_lr0.0001_seed42_20260424_122502/inference_results.json"
STATS_PATH   = "/ssd-shared/julian_data/mimic/event_code_stats.json"
BASELINE_PKL = "/ssd-shared/julian_output/labtop/evaluation/inference_results/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935_20260416_063343/pred.pkl"


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def extract_prediction(text):
    # collapse spaced-out digits caused by GPT-2 character-level tokenization
    # e.g. "1 7 2 . 0 0" -> "172.00"
    text = re.sub(r"(?<=\d) (?=\d)", "", text)
    text = re.sub(r"(?<=\d) (?=\.)", "", text)
    text = re.sub(r"(?<=\.) (?=\d)", "", text)
    matches = re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", text)
    if not matches:
        return float("nan")
    return float(matches[0])


def extract_unit(text):
    # collapse digit spacing first so the number boundary is clean
    text = re.sub(r"(?<=\d) (?=\d)", "", text)
    text = re.sub(r"(?<=\d) (?=\.)", "", text)
    text = re.sub(r"(?<=\.) (?=\d)", "", text)
    m = re.search(r"-?\d+\.?\d*(?:e[+-]?\d+)?\s*([A-Za-z%°µ][A-Za-z0-9%°µ·/]*)", text)
    if m:
        return m.group(1).strip()
    return ""


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)

    with open(STATS_PATH) as f:
        stats = json.load(f)
    code_name = {s["code_id"]: s["code_name"] for s in stats}
    code_unit = {s["code_id"]: s["unit"] for s in stats}

    import pickle
    baseline_raw = pickle.load(open(BASELINE_PKL, "rb"))
    evaluator_bl = PerformanceEvaluator()
    baseline = {}
    for key, df in baseline_raw.items():
        norm_key = _norm(key.replace("labevents ", ""))
        count, _, _, mae, nmae, smape = evaluator_bl.calculate_metrics(
            list(df["true"].values), list(df["pred"].values)
        )
        baseline[norm_key] = {"mae": mae, "nmae": nmae, "smape": smape}

    import random
    print("=== Sample predictions ===")
    for r in random.sample(results, min(10, len(results))):
        name = code_name.get(r["target_code"], str(r["target_code"]))
        unit = code_unit.get(r["target_code"], "")
        print(f"  [{name:30s} {unit:10s}]  generated: {r['generated_text']!r:40s}  target: {r['target_value']}")
    print()

    by_code = defaultdict(lambda: {"preds": [], "targets": []})
    nan_count = 0
    unit_mismatches = []
    for r in results:
        pred = extract_prediction(r["generated_text"])
        if np.isnan(pred):
            nan_count += 1
        code = r["target_code"]
        expected_unit = _norm(code_unit.get(code, ""))
        pred_unit = _norm(extract_unit(r["generated_text"]))
        if expected_unit and pred_unit and pred_unit != expected_unit:
            unit_mismatches.append((code_name.get(code, str(code)), expected_unit, pred_unit, r["generated_text"]))
        by_code[code]["preds"].append(pred)
        by_code[code]["targets"].append(r["target_value"])

    creatine_samples = [r for r in results if "creatine" in code_name.get(r["target_code"], "").lower() or "creatinine" in code_name.get(r["target_code"], "").lower()]
    print(f"=== Creatine samples (showing up to 20 of {len(creatine_samples)}) ===")
    for r in creatine_samples[:20]:
        name = code_name.get(r["target_code"], str(r["target_code"]))
        unit = code_unit.get(r["target_code"], "")
        print(f"  [{name:30s} {unit:10s}]  generated: {r['generated_text']!r:40s}  target: {r['target_value']}")
    print()

    evaluator = PerformanceEvaluator()
    rows = []
    for code, data in by_code.items():
        count, min_v, max_v, mae, nmae, smape = evaluator.calculate_metrics(
            data["targets"], data["preds"]
        )
        name = code_name.get(code, str(code))
        bl = baseline.get(_norm(name), {})
        rows.append({
            "name":     name,
            "count":    count,
            "mae":      mae,
            "nmae":     nmae,
            "smape":    smape,
            "bl_mae":   bl.get("mae",   float("nan")),
            "bl_nmae":  bl.get("nmae",  float("nan")),
            "bl_smape": bl.get("smape", float("nan")),
        })

    df = pd.DataFrame(rows).dropna(subset=["nmae", "smape"])

    total = df["count"].sum()
    weighted_nmae  = (df["count"] * df["nmae"]).sum()  / total
    weighted_smape = (df["count"] * df["smape"]).sum() / total

    print(f"Total samples   : {len(results)}")
    print(f"Unparseable     : {nan_count} ({100*nan_count/len(results):.1f}%)")
    print(f"Unit mismatch   : {len(unit_mismatches)} ({100*len(unit_mismatches)/len(results):.1f}%)")
    print(f"Lab codes       : {len(by_code)}  (valid: {len(df)})")
    print(f"Valid samples   : {total}")
    print(f"Weighted NMAE   : {weighted_nmae:.4f}")
    print(f"Weighted SMAPE  : {weighted_smape:.4f}%")
    print()

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    print(df[["name","count","mae","nmae","smape","bl_mae","bl_nmae","bl_smape"]]
          .sort_values("nmae")
          .to_string(index=False))


if __name__ == "__main__":
    main()
