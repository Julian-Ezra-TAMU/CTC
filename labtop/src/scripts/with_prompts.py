import sys
import os

# Add project root to PYTHONPATH
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import torch
import re
from tqdm import tqdm
import hydra
from datasets import load_from_disk
from core.utils.helpers import get_tokenizer
from transformers import AutoTokenizer

def format_value(value, unit):
    # format number
    val = f"{value:.3f}".replace(".", " . ")

    # normalize unit spacing for tokenizer
    if unit:
        unit = unit.replace("/", " / ")
        return f"{val} {unit}"
    else:
        return val

# ==========================================
# PARSE CODE NAME
# ==========================================
def parse_code_name(code_name):
    unit_match = re.search(r"\((.*?)\)", code_name)
    unit = unit_match.group(1).strip() if unit_match else ""

    name = re.sub(r"\(.*?\)", "", code_name).strip()
    name = re.sub(r"\s+", " ", name)

    tokens = name.split()
    if len(tokens) > 1:
        name = " ".join(tokens[::-1])

    return name, unit


# ==========================================
# PROMPT
# ==========================================
def build_prompt(name, unit):
    if unit:
        return f"history: <|ts|> predict {name} ({unit}). Answer:"
    else:
        return f"history: <|ts|> predict {name}. Answer:"


# ==========================================
# VALUE FORMAT
# ==========================================
def format_value(val, unit):
    val_str = f"{val:.4f}"
    spaced = " ".join(list(val_str))

    if unit:
        return f"{spaced} {unit}"
    else:
        return spaced


# ==========================================
# PREPROCESS WRAPPER (IMPORTANT)
# ==========================================
def get_preprocess_fn(tok, code_map, max_length=32):

    def preprocess(example):

        target_code = example["target_code"]
        target_value = example["target_value"]

        if target_code not in code_map:
            return {}

        meta = code_map[target_code]

        name = meta["name"]
        unit = meta["unit"]

        # =========================
        # BUILD PROMPT
        # =========================
        if unit:
            prompt = f"<|ts|> {name} ({unit}):"
        else:
            prompt = f"<|ts|> {name}:"

        # =========================
        # BUILD VALUE (ONLY NUMERIC)
        # =========================
        value_str = f"{target_value:.4f}"

        # keep your spaced-digit format (since your tokenizer expects it)
        value_str_spaced = " ".join(list(value_str))

        # =========================
        # OPTIONAL UNIT STRING
        # =========================
        unit_str = unit if unit else ""

        # =========================
        # TOKENIZE SEPARATELY
        # =========================
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        value_ids  = tok(value_str_spaced, add_special_tokens=False)["input_ids"]
        unit_ids   = tok(unit_str, add_special_tokens=False)["input_ids"] if unit_str else []

        eos_id = tok.eos_token_id

        # =========================
        # BUILD INPUT IDS
        # =========================
        input_ids = prompt_ids + value_ids + unit_ids + [eos_id]

        # =========================
        # BUILD LABELS
        # =========================
        labels = (
            [-100] * len(prompt_ids) +   # mask prompt
            value_ids +                  # learn value
            unit_ids +                   # LEARN UNIT
            [eos_id]                     # learn EOS
        )

        # =========================
        # TRUNCATE IF TOO LONG
        # =========================
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

        # =========================
        # PAD
        # =========================
        pad_len = max_length - len(input_ids)

        input_ids = input_ids + [tok.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

        attention_mask = [1] * (max_length - pad_len) + [0] * pad_len

        # =========================
        # TS FEATURES
        # =========================
        codes = example["codes"]
        values = example["values"]
        times = example["times"]

        # =========================
        # DEBUG (optional)
        # =========================
        # if torch.rand(1).item() < 0.001:
        #     print("\n===== DEBUG SAMPLE =====")
        #     print("PROMPT:", prompt)
        #     print("VALUE:", value_str_spaced)
        #     print("UNIT:", unit_str)

        #     print("\nDECODED INPUT:")
        #     print(tok.decode(input_ids, skip_special_tokens=False))

        #     active_positions = [i for i, l in enumerate(labels) if l != -100]
        #     print("\nACTIVE TOKENS (LOSS APPLIED):")
        #     print(tok.decode([input_ids[i] for i in active_positions]))

        #     print("===== END DEBUG =====\n")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,

            "code": codes,
            "time_delta_days": times,
            "numeric_value": values,
            "numeric_value_mask": [v != 0 for v in values],
            "static_mask": [0] * len(values),
            "time_values": times,
        }

    return preprocess


# ==========================================
# MAIN
# ==========================================
@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):

    TRAIN_PATH = "/ssd-shared/julian_data/mimic/train_hf"
    VAL_PATH   = "/ssd-shared/julian_data/mimic/val_hf"

    OUTPUT_TRAIN = "/ssd-shared/julian_data/mimic/final_train_dataset"
    OUTPUT_VAL   = "/ssd-shared/julian_data/mimic/final_val_dataset"
    #TOKENIZER_PATH = "/ssd-shared/julian_data/mimic/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
    STATS_PATH = "/ssd-shared/julian_data/mimic/event_code_stats.json"
    TOKENIZER_SAVE_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"
    # ======================================
    # TOKENIZER
    # ======================================
    #tok = get_tokenizer(cfg)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_SAVE_PATH)
    if "<|ts|>" not in tok.get_vocab():
        tok.add_special_tokens({
            "additional_special_tokens": ["<|ts|>"]
        })
        print("Added <|ts|> token")
    if tok.eos_token_id is None:
        tok.add_special_tokens({"eos_token": "[EOS]"})
    
    #tok.save_pretrained(TOKENIZER_SAVE_PATH)

    #print("Tokenizer saved to:", TOKENIZER_SAVE_PATH)
    print("Tokenizer vocab size:", len(tok))
    print("EOS token:", tok.eos_token)
    print("EOS token id:", tok.eos_token_id)
    # ======================================
    # LOAD DATA (ARROW)
    # ======================================
    print("\nLoading Arrow datasets...")
    train_dataset = load_from_disk(TRAIN_PATH)
    val_dataset   = load_from_disk(VAL_PATH)

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))

    # ======================================
    # LOAD STATS
    # ======================================
    with open(STATS_PATH, "r") as f:
        stats = json.load(f)

    code_map = {}

    for entry in stats:
        code_id = entry["code_id"]
        name, unit = parse_code_name(entry["code_name"])

        code_map[code_id] = {
            "name": name,
            "unit": entry.get("unit", ""),
            "mean": entry["mean"],
            "std": entry["std"]
        }

    print("Loaded code_map with", len(code_map), "entries")

    # ======================================
    # PREPROCESS FUNCTION
    # ======================================
    preprocess_fn = get_preprocess_fn(tok, code_map)

    # ======================================
    # APPLY MAP (FAST + PARALLEL)
    # ======================================
    print("\nProcessing TRAIN dataset...")
    train_dataset = train_dataset.map(
        preprocess_fn,
        remove_columns=train_dataset.column_names,
        desc="Processing TRAIN",
        num_proc=16,   
    )

    print("\nProcessing VAL dataset...")
    val_dataset = val_dataset.map(
        preprocess_fn,
        remove_columns=val_dataset.column_names,
        desc="Processing VAL",
        num_proc=16,
    )

    # ======================================
    # SAVE
    # ======================================
    print("\nSaving processed datasets...")
    train_dataset.save_to_disk(OUTPUT_TRAIN)
    val_dataset.save_to_disk(OUTPUT_VAL)

    print("Saved train dataset to:", OUTPUT_TRAIN)
    print("Saved val dataset to:", OUTPUT_VAL)


# ==========================================
# DIAGNOSTIC: check EOS in saved dataset
# ==========================================
def check_eos(n=20):
    from datasets import load_from_disk
    from transformers import AutoTokenizer

    TOKENIZER_SAVE_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"
    DATASET_PATH        = "/ssd-shared/julian_data/mimic/final_train_dataset"

    tok = AutoTokenizer.from_pretrained(TOKENIZER_SAVE_PATH)
    ds  = load_from_disk(DATASET_PATH)

    eos_id = tok.eos_token_id
    print(f"EOS token: {tok.eos_token!r}  id: {eos_id}\n")

    has_eos = 0
    for i, ex in enumerate(ds.select(range(n))):
        input_ids = ex["input_ids"]
        labels    = ex["labels"]

        active_ids    = [input_ids[j] for j, l in enumerate(labels) if l != -100]
        decoded_full  = tok.decode(input_ids,  skip_special_tokens=False)
        decoded_target = tok.decode(active_ids, skip_special_tokens=False)
        ends_with_eos = (labels[-1] != -100 and labels[-1] == eos_id) or \
                        (eos_id in active_ids and active_ids[-1] == eos_id)

        if ends_with_eos:
            has_eos += 1

        print(f"[{i}] full    : {decoded_full!r}")
        print(f"[{i}] target  : {decoded_target!r}  | ends_with_eos={ends_with_eos}")
        print()

    print(f"EOS present at end of target: {has_eos}/{n}")


# ==========================================
# ENTRY
# ==========================================
if __name__ == "__main__":
    check_eos()