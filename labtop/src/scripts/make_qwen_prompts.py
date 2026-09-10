"""
Preprocess test_prompt_dataset_4096 for Qwen 2.5 VL inference.

For every row in the dataset:
  1. Decode prompt_tokens + lab_tokens (code part) with the LabTOP tokenizer
  2. Construct the GenHPF-style prompt string
  3. Encode with the Qwen 2.5 VL chat template / tokenizer

Output dataset columns:
  icu_id, lab_value, lab_name (decoded), input_ids, attention_mask

Run:
    python scripts/make_qwen_prompts.py --data eicu
    python scripts/make_qwen_prompts.py --data mimic
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import re
import argparse
from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer
from tqdm import tqdm

# ── CLI ───────────────────────────────────────────────────────────────────────
_p = argparse.ArgumentParser()
_p.add_argument("--data", choices=["eicu", "mimic"], required=True)
_p.add_argument("--max-length", type=int, default=4096,
                help="Max Qwen input_ids length (truncate if exceeded)")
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
SRC_DATASET = os.path.join(DATA_DIR, "test_prompt_dataset_4096")
DST_DATASET = os.path.join(DATA_DIR, "qwen_test_prompt_dataset_4096")
LABTOP_TOK  = os.path.join(_TOK_ROOTS[args.data], "tokenizer_with_ts")
QWEN_TOK    = f"{DATA_ROOT}/hf_cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"

SYSTEM_MSG = (
    "You are an AI model that predicts lab test values based on ICU medical history. "
    "Given a series of medical events recorded in the ICU (provided in the \"Prompt\"), "
    "predict the most likely value for each specified lab item at the last recorded time.\n"
    "Use medical knowledge and reasonable assumptions based on typical ICU patient trends. "
    "The names of lab items are separated with |endofevent|. "
    "Each output of item should follow the format: <value> |endofevent|\n"
    "Ensure that the predicted lab values are presented in the exact order in which the "
    "lab items appear in the Question section."
)

# ── load tokenizers ───────────────────────────────────────────────────────────
print(f"[1/3] loading tokenizers …")
labtop_tok = AutoTokenizer.from_pretrained(LABTOP_TOK)
qwen_tok   = AutoTokenizer.from_pretrained(QWEN_TOK)
print(f"  LabTOP vocab_size : {labtop_tok.vocab_size}")
print(f"  Qwen   vocab_size : {qwen_tok.vocab_size}")

# ── load source dataset ───────────────────────────────────────────────────────
print(f"[2/3] loading {SRC_DATASET} …")
src_ds = load_from_disk(SRC_DATASET)
print(f"  {len(src_ds):,} rows  cols={src_ds.column_names}")


# ── process ───────────────────────────────────────────────────────────────────
def process_batch(batch):
    out_icu_ids   = []
    out_lab_vals  = []
    out_lab_names = []
    out_input_ids = []
    out_attn_mask = []

    B = len(batch["icu_id"])
    for i in range(B):
        # ── Step 1: decode ────────────────────────────────────────────────────
        history_text = labtop_tok.decode(
            batch["prompt_tokens"][i], skip_special_tokens=False
        )

        # Extract lab name: type=0 tokens = timestamp+"lab", type=1 tokens = name+value+units+|endofevent|
        # We want timestamp + "lab" + item name, but NOT the numeric value or units.
        lab_toks  = batch["lab_tokens"][i]
        lab_types = batch["lab_types"][i]

        type0_text = labtop_tok.decode(
            [lab_toks[j] for j, t in enumerate(lab_types) if t == 0],
            skip_special_tokens=False
        ).strip()

        type1_text = labtop_tok.decode(
            [lab_toks[j] for j, t in enumerate(lab_types) if t == 1],
            skip_special_tokens=False
        )
        # type1_text is "bedside glucose 130. 0 mg / dl |endofevent|"
        # Strip the numeric value and everything after it (value, units, separator)
        name_only = re.sub(r"\s+[-+]?\d[\s\d.]*.*", "", type1_text).strip()

        lab_name = f"{type0_text} {name_only}".strip()

        # ── Step 2: construct prompt ──────────────────────────────────────────
        user_content = (
            f"[Prompt Begin]\n"
            f"{history_text}\n"
            f"[Prompt End]\n"
            f"Question:\n"
            f"{lab_name}\n"
            f"Output"
        )

        messages = [
            {"role": "system",  "content": SYSTEM_MSG},
            {"role": "user",    "content": user_content},
        ]

        # ── preview first few prompts before encoding ─────────────────────────
        global _preview_done
        abs_idx = len(_preview_done)  # approximate; good enough for preview
        if abs_idx not in _preview_done and abs_idx in _PREVIEW_ROWS:
            _preview_done.add(abs_idx)
            print(f"\n{'='*70}")
            print(f"PREVIEW row ~{abs_idx} | icu_id={batch['icu_id'][i]} | true_val={batch['lab_value'][i]}")
            print(f"{'='*70}")
            print(f"SYSTEM:\n{SYSTEM_MSG}\n")
            print(f"USER:\n{user_content}")
            print(f"{'='*70}\n")

        # ── Step 3: encode with Qwen chat template ────────────────────────────
        encoded = qwen_tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,          # returns plain Python lists
            max_length=args.max_length,
            truncation=True,
        )
        # apply_chat_template with tokenize=True returns just input_ids (list)
        input_ids = encoded if isinstance(encoded, list) else encoded["input_ids"]
        attn_mask = [1] * len(input_ids)

        out_icu_ids.append(batch["icu_id"][i])
        out_lab_vals.append(batch["lab_value"][i])
        out_lab_names.append(lab_name)
        out_input_ids.append(input_ids)
        out_attn_mask.append(attn_mask)

    return {
        "icu_id":         out_icu_ids,
        "lab_value":      out_lab_vals,
        "lab_name":       out_lab_names,
        "input_ids":      out_input_ids,
        "attention_mask": out_attn_mask,
    }


_PREVIEW_ROWS = [0, 1,2, 100, 500, 1000]
_preview_done = set()

print(f"[3/3] processing {len(src_ds):,} rows …")
dst_ds = src_ds.map(
    process_batch,
    batched=True,
    batch_size=512,
    remove_columns=src_ds.column_names,
    desc="decode → construct → encode",
    num_proc=1,
)

dst_ds.save_to_disk(DST_DATASET)
print(f"\nSaved → {DST_DATASET}")
print(f"  {len(dst_ds):,} rows  cols={dst_ds.column_names}")

# ── sanity check ──────────────────────────────────────────────────────────────
r = dst_ds[0]
print(f"\n--- sanity check (row 0) ---")
print(f"  icu_id    : {r['icu_id']}")
print(f"  lab_name  : {r['lab_name']}")
print(f"  lab_value : {r['lab_value']}")
print(f"  input_ids : {len(r['input_ids'])} tokens")
print(f"  decoded   :\n{qwen_tok.decode(r['input_ids'])[:600]}")
