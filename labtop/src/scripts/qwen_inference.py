"""
Qwen 2.5 VL 3B inference on MIMIC/eICU test prompts via vLLM.
Reads qwen_test_prompt_dataset_4096, decodes input_ids to text, sends to
vLLM /v1/completions, parses numeric output, classifies low/normal/high.

Start vLLM server first (separate terminal):
    export CUDA_VISIBLE_DEVICES=3
    python -m vllm.entrypoints.openai.api_server \\
        --model {DATA_ROOT}/hf_cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 \\
        --served-model-name qwen2.5-vl-3b \\
        --port 8000 --max-model-len 4096 --dtype bfloat16

Usage:
    python scripts/qwen_inference.py --data mimic
    python scripts/qwen_inference.py --data eicu
    python scripts/qwen_inference.py --data mimic --max-samples 10000  # quick test
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import re
import json
import math
import argparse
import asyncio
import aiohttp
import numpy as np
import pandas as pd
from datasets import load_from_disk
from transformers import AutoTokenizer
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

from core.data.reference_ranges import lookup as _rr_lookup, lookup_eicu as _rr_lookup_eicu

# ── CLI ───────────────────────────────────────────────────────────────────────
_p = argparse.ArgumentParser()
_p.add_argument("--data",          choices=["mimic", "eicu"], required=True)
_p.add_argument("--vllm-url",      default="http://localhost:8000")
_p.add_argument("--max-new-tokens",type=int, default=20)
_p.add_argument("--concurrency",   type=int, default=128,
                help="Max concurrent batch requests to vLLM")
_p.add_argument("--batch-size",    type=int, default=32,
                help="Prompts per vLLM request")
_p.add_argument("--max-samples",   type=int, default=0,
                help="Limit samples for testing (0 = all)")
_p.add_argument("--timeout",       type=int, default=120,
                help="Per-request timeout in seconds")
_p.add_argument("--shard-idx",     type=int, default=0,
                help="Which shard to process (0-indexed)")
_p.add_argument("--num-shards",    type=int, default=1,
                help="Total number of shards")
args = _p.parse_args()

# ── paths ─────────────────────────────────────────────────────────────────────
_DATA_TAG = {
    "eicu":  "eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime",
    "mimic": "mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime",
}
_ROOTS = {
    "eicu":  f"{DATA_ROOT}/eicu",
    "mimic": f"{DATA_ROOT}/mimic/3.1",
}
_TOK_ROOTS = {
    "eicu":  f"{DATA_ROOT}/eicu",
    "mimic": f"{DATA_ROOT}/mimic",
}

DATA_DIR    = os.path.join(_ROOTS[args.data], _DATA_TAG[args.data])
SRC_DATASET = os.path.join(DATA_DIR, "qwen_test_prompt_dataset_4096")
QWEN_TOK    = f"{DATA_ROOT}/hf_cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
_shard_suffix = f"_shard{args.shard_idx}of{args.num_shards}" if args.num_shards > 1 else ""
SAVE_JSON   = f"{OUTPUT_ROOT}/labtop/qwen_results_{args.data}{_shard_suffix}.json"
os.makedirs(os.path.dirname(SAVE_JSON), exist_ok=True)

COMPLETIONS_URL = f"{args.vllm_url}/v1/completions"
MODEL_NAME      = "qwen2.5-vl-3b"
CLASS_NAMES     = ["low", "normal", "high"]

# ── reference ranges ──────────────────────────────────────────────────────────
_lookup_fn = _rr_lookup if args.data == "mimic" else _rr_lookup_eicu


def _thresholds(lab_name: str):
    ref = _lookup_fn(lab_name)
    if ref is None:
        return None
    lo = (ref["male"][0] + ref["female"][0]) / 2
    hi = (ref["male"][1] + ref["female"][1]) / 2
    return lo, hi


def classify(val: float, lab_name: str):
    t = _thresholds(lab_name)
    if t is None or not math.isfinite(val):
        return None
    lo, hi = t
    return 0 if val < lo else (2 if val > hi else 1)


# ── parse predicted value from model output ───────────────────────────────────
_NUM_RE = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def parse_value(text: str) -> float:
    m = _NUM_RE.search(text.strip())
    return float(m.group()) if m else float("nan")


# ── async vLLM inference ──────────────────────────────────────────────────────
async def run_inference(ds, tok) -> list[str]:
    """Batched vLLM inference: decode in parallel, send batches of prompts per request."""
    import concurrent.futures
    MAX_IN = 4096 - args.max_new_tokens - 40
    BS = args.batch_size

    def _decode_one(ids):
        if len(ids) > MAX_IN:
            ids = ids[:200] + ids[-(MAX_IN - 200):]
        return tok.decode(ids, skip_special_tokens=False)

    sem = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency + 10)
    n = len(ds)
    results = [""] * n
    pbar = tqdm(total=n, desc="vLLM inference", ncols=100)
    loop = asyncio.get_event_loop()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=32)

    async def _process_batch(session, start_idx: int, ids_list: list):
        # decode all sequences in this batch concurrently
        decoded = await asyncio.gather(*[
            loop.run_in_executor(executor, _decode_one, ids)
            for ids in ids_list
        ])
        payload = {
            "model":       MODEL_NAME,
            "prompt":      list(decoded),
            "max_tokens":  args.max_new_tokens,
            "temperature": 0.0,
            "stop":        ["|endofevent|", "\n\n"],
        }
        timeout = aiohttp.ClientTimeout(total=args.timeout)
        async with sem:
            try:
                async with session.post(COMPLETIONS_URL, json=payload, timeout=timeout) as resp:
                    data = await resp.json()
                    for j, choice in enumerate(data.get("choices", [])):
                        results[start_idx + j] = choice.get("text", "")
            except Exception:
                pass
        pbar.update(len(ids_list))

    async with aiohttp.ClientSession(connector=connector) as session:
        SUBMIT_BATCH = args.concurrency * BS * 2
        for start in range(0, n, SUBMIT_BATCH):
            end       = min(start + SUBMIT_BATCH, n)
            chunk_ids = ds[start:end]["input_ids"]
            tasks = [
                _process_batch(session, start + b, chunk_ids[b: b + BS])
                for b in range(0, end - start, BS)
            ]
            await asyncio.gather(*tasks)

    pbar.close()
    executor.shutdown(wait=False)
    return results


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    # 1. load dataset
    print(f"[1/4] loading {SRC_DATASET} …")
    ds = load_from_disk(SRC_DATASET)
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    if args.num_shards > 1:
        ds = ds.shard(num_shards=args.num_shards, index=args.shard_idx)
    print(f"  {len(ds):,} rows  (shard {args.shard_idx}/{args.num_shards})  cols={ds.column_names}")

    lab_names = list(ds["lab_name"])
    lab_vals  = list(ds["lab_value"])

    # 2. load tokenizer (decode happens lazily inside run_inference)
    print(f"[2/4] loading Qwen tokenizer …")
    tok = AutoTokenizer.from_pretrained(QWEN_TOK)

    # 3. run inference
    print(f"[3/4] running vLLM inference (concurrency={args.concurrency}) …")
    completions = asyncio.run(run_inference(ds, tok))
    print(f"  done — {sum(1 for c in completions if c.strip()):,} non-empty responses")

    # preview a few
    for i in [0, 1, 2]:
        print(f"\n--- sample {i} ---")
        print(f"  lab_name : {lab_names[i]}")
        print(f"  lab_value: {lab_vals[i]}")
        print(f"  completion: {completions[i]!r}")

    # 4. classify and evaluate
    print(f"\n[4/4] classifying and evaluating …")
    true_cls_all  = []
    pred_cls_all  = []
    by_lab: dict[str, dict] = defaultdict(lambda: {"true": [], "pred": []})
    n_parse_fail = 0

    for lab_name, true_val, completion in zip(lab_names, lab_vals, completions):
        # strip temporal tokens ([DAY_X] [MON] [HHh] [MMm]) and event-type prefix
        clean_name = re.sub(r"^(\[.*?\]\s*)+", "", lab_name).strip()
        for _pfx in ("labevents ", "lab ", "emar ", "inputevents "):
            if clean_name.startswith(_pfx):
                clean_name = clean_name[len(_pfx):]
                break

        true_cls = classify(float(true_val), clean_name)
        if true_cls is None:
            continue
        pred_val = parse_value(completion)
        pred_cls = classify(pred_val, clean_name)
        if pred_cls is None:
            n_parse_fail += 1
            pred_cls = 1  # fallback: predict normal

        true_cls_all.append(true_cls)
        pred_cls_all.append(pred_cls)
        by_lab[clean_name]["true"].append(true_cls)
        by_lab[clean_name]["pred"].append(pred_cls)

    t = np.array(true_cls_all)
    p = np.array(pred_cls_all)
    acc = accuracy_score(t, p)
    mf1 = f1_score(t, p, average="macro",    labels=[0, 1, 2], zero_division=0)
    wf1 = f1_score(t, p, average="weighted", labels=[0, 1, 2], zero_division=0)

    print(f"\n{'='*55}")
    print(f"  QWEN 2.5 VL 3B  ({args.data.upper()})  n={len(t):,}")
    print(f"{'='*55}")
    print(f"  accuracy      : {acc:.4f}")
    print(f"  macro F1      : {mf1:.4f}")
    print(f"  weighted F1   : {wf1:.4f}")
    print(f"  parse failures: {n_parse_fail:,} ({100*n_parse_fail/max(len(t),1):.1f}%)")
    print(f"\n  per-class:")
    for c, name in enumerate(CLASS_NAMES):
        mask = t == c
        if not mask.any():
            continue
        ca  = (p[mask] == c).mean()
        cf1 = f1_score(t == c, p == c, zero_division=0)
        print(f"    {name:6s}  support={mask.sum():6d}  acc={ca:.4f}  f1={cf1:.4f}")

    rows = []
    for lab, d in by_lab.items():
        lt = np.array(d["true"]); lp = np.array(d["pred"])
        rows.append({
            "lab":      lab,
            "n":        len(lt),
            "acc":      float(accuracy_score(lt, lp)),
            "macro_f1": float(f1_score(lt, lp, average="macro", labels=[0,1,2], zero_division=0)),
        })
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print(f"\n  per-lab (top 15 by macro-F1):")
    print(df[["lab", "n", "acc", "macro_f1"]].head(15).to_string(index=False))

    # save raw predictions for bootstrap CI and post-hoc analysis
    npz_path = SAVE_JSON.replace(".json", "_preds.npz")
    np.savez(npz_path,
             true_cls=t,
             pred_cls=p,
             lab_names=np.array([r["lab"] for r in rows for _ in range(r["n"])],  # per-row lab name
                                dtype=object))
    # simpler: save flat arrays aligned with by_lab
    # Re-save aligned arrays
    true_flat, pred_flat, name_flat = [], [], []
    for lab_name, true_val, completion in zip(lab_names, lab_vals, completions):
        clean = re.sub(r"^(\[.*?\]\s*)+", "", lab_name).strip()
        for _pfx in ("labevents ", "lab ", "emar ", "inputevents "):
            if clean.startswith(_pfx):
                clean = clean[len(_pfx):]
                break
        true_cls_v = classify(float(true_val), clean)
        if true_cls_v is None:
            continue
        pred_val = parse_value(completion)
        pred_cls_v = classify(pred_val, clean)
        if pred_cls_v is None:
            pred_cls_v = 1
        true_flat.append(true_cls_v)
        pred_flat.append(pred_cls_v)
        name_flat.append(clean)
    np.savez(npz_path,
             true_cls=np.array(true_flat, dtype=np.int8),
             pred_cls=np.array(pred_flat, dtype=np.int8),
             lab_names=np.array(name_flat, dtype=object))
    print(f"Raw preds → {npz_path}")

    # save summary JSON
    out = {
        "model":   "qwen2.5-vl-3b",
        "data":    args.data,
        "n":       int(len(t)),
        "overall": {"accuracy": float(acc), "macro_f1": float(mf1), "weighted_f1": float(wf1)},
        "per_lab": {
            r["lab"]: {"n": r["n"], "accuracy": r["acc"], "macro_f1": r["macro_f1"]}
            for r in rows
        },
    }
    with open(SAVE_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Summary  → {SAVE_JSON}")


if __name__ == "__main__":
    main()
