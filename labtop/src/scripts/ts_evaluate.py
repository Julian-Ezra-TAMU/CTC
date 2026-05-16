import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import re
import json
import pickle
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm
from collections import defaultdict

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSRegressorModel
from core.utils.metrics import PerformanceEvaluator

TEST_DATA    = "/ssd-shared/julian_data/mimic/updated/ts_test_dataset"
STATS_PATH   = "/ssd-shared/julian_data/mimic/updated/event_code_stats.json"
CKPT_PATH    = "/ssd-shared/julian_output/labtop/ts_regressor_updated/dim256_heads4_layers4_bs256_lr0.0003_20260515_013615/best_model.pt"
BASELINE_PKL = "/ssd-shared/julian_output/labtop/evaluation/inference_results/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime_4096_seed0_head8_layer12_dim512_20260330_134935_20260416_063343/pred.pkl"


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())

BATCH_SIZE  = 256
DEVICE      = "cuda"


def main():
    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    code_name = {s["code_id"]: s["code_name"] for s in stats}
    code_unit = {s["code_id"]: s.get("unit", "") for s in stats}

    # load baseline
    evaluator_bl = PerformanceEvaluator()
    baseline = {}
    try:
        baseline_raw = pickle.load(open(BASELINE_PKL, "rb"))
        for key, df in baseline_raw.items():
            norm_key = _norm(key.replace("labevents ", ""))
            count, _, _, mae, nmae, smape = evaluator_bl.calculate_metrics(
                list(df["true"].values), list(df["pred"].values)
            )
            baseline[norm_key] = {"mae": mae, "nmae": nmae, "smape": smape}
        print(f"loaded baseline: {len(baseline)} codes")
    except FileNotFoundError:
        print("baseline pickle not found — skipping")

    collator  = TSCollator(stats_path=STATS_PATH)
    test_ds   = load_from_disk(TEST_DATA)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, collate_fn=collator)
    print(f"test examples: {len(test_ds)}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg  = ckpt.get("cfg", {})
    token_dim = cfg.get("token_dim", 256)
    n_heads   = cfg.get("n_heads",   8)
    n_layers  = cfg.get("n_layers",  6)
    val_loss = ckpt.get('val_loss', float('nan'))
    print(f"loaded checkpoint  epoch={ckpt['epoch']}  val_loss={val_loss:.4f}")
    print(f"model config: token_dim={token_dim}  n_heads={n_heads}  n_layers={n_layers}")

    model = TSRegressorModel(
        num_codes=num_codes,
        token_dim=token_dim,
        n_heads=n_heads,
        n_layers=n_layers,
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])

    model.eval()
    by_code = defaultdict(lambda: {"preds": [], "targets": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="evaluating"):
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            preds = model(
                code=batch["code"], numeric_value=batch["numeric_value"],
                time_delta_days=batch["time_delta_days"],
                numeric_value_mask=batch["numeric_value_mask"],
                static_mask=batch["static_mask"],
                time_values=batch["time_delta_days"],
                ts_attn_mask=batch["ts_attn_mask"],
                query_idx=batch["query_idx"],
            )
            for i in range(len(preds)):
                code = int(batch["target_code"][i])
                pred_raw = preds[i].item() * collator.stds[code] + collator.means[code]
                by_code[code]["preds"].append(pred_raw)
                by_code[code]["targets"].append(batch["target_value_raw"][i].item())

    evaluator = PerformanceEvaluator()
    rows = []
    for code, data in by_code.items():
        count, min_v, max_v, mae, nmae, smape = evaluator.calculate_metrics(
            data["targets"], data["preds"]
        )
        name = code_name.get(code, str(code))
        bl   = baseline.get(_norm(name), {})

        t = np.array(data["targets"])
        p = np.array(data["preds"])
        target_std = float(np.std(t))
        pred_std   = float(np.std(p))
        if target_std > 0 and pred_std > 0:
            corr = float(np.corrcoef(t, p)[0, 1])
        else:
            corr = float("nan")

        rows.append({
            "name":       name,
            "unit":       code_unit.get(code, ""),
            "count":      count,
            "mae":        mae,
            "nmae":       nmae,
            "smape":      smape,
            "target_std": target_std,
            "pred_std":   pred_std,
            "corr":       corr,
            "bl_nmae":    bl.get("nmae",  float("nan")),
            "bl_smape":   bl.get("smape", float("nan")),
        })

    df = pd.DataFrame(rows).dropna(subset=["nmae", "smape"])
    total = df["count"].sum()
    weighted_nmae  = (df["count"] * df["nmae"]).sum()  / total
    weighted_smape = (df["count"] * df["smape"]).sum() / total

    bl_df = df.dropna(subset=["bl_nmae", "bl_smape"])
    bl_total = bl_df["count"].sum()
    bl_weighted_nmae  = (bl_df["count"] * bl_df["bl_nmae"]).sum()  / bl_total if bl_total > 0 else float("nan")
    bl_weighted_smape = (bl_df["count"] * bl_df["bl_smape"]).sum() / bl_total if bl_total > 0 else float("nan")

    avg_corr     = df["corr"].mean()
    std_ratio    = (df["pred_std"] / df["target_std"].replace(0, float("nan"))).mean()

    print(f"\n=== test results ===")
    print(f"  codes evaluated : {len(df)}")
    print(f"  total samples   : {total}")
    print(f"  weighted NMAE   : {weighted_nmae:.4f}   (baseline: {bl_weighted_nmae:.4f})")
    print(f"  weighted SMAPE  : {weighted_smape:.4f}%  (baseline: {bl_weighted_smape:.4f}%)")
    print(f"  avg correlation : {avg_corr:.4f}  (1.0 = perfect, 0 = no signal)")
    print(f"  pred/target std : {std_ratio:.4f}  (1.0 = good spread, <<1 = mean regression)")
    print()

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 40)
    print(df[["name", "unit", "count", "nmae", "smape", "target_std", "pred_std", "corr", "bl_nmae", "bl_smape"]]
          .sort_values("nmae")
          .to_string(index=False))

    # per-code sample predictions
    print("\n=== sample predictions per code ===")
    for code, data in sorted(by_code.items(), key=lambda x: code_name.get(x[0], "")):
        name = code_name.get(code, str(code))
        unit = code_unit.get(code, "")
        samples = list(zip(data["targets"], data["preds"]))[:5]
        print(f"\n  [{name} ({unit})]")
        for tgt, pred in samples:
            print(f"    pred={pred:.3f}  target={tgt:.3f}")


if __name__ == "__main__":
    main()
