import sys
import os

# Add project root to PYTHONPATH
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import re
import hydra
from datasets import load_from_disk
from transformers import AutoTokenizer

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
# PREPROCESS FUNCTION (TEST VERSION)
# ==========================================
def get_preprocess_fn(tok, code_map, max_length=32):

    def preprocess(example):
        target_code = example["target_code"]
        meta = code_map[target_code]
        name = meta["name"]
        unit = meta["unit"]

        if unit:
            prompt = f"<|ts|> {name} ({unit}):"
        else:
            prompt = f"<|ts|> {name}:"

        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        prompt_ids = prompt_ids[:max_length]
        
        pad_len = max_length - len(prompt_ids)
        input_ids = prompt_ids + [tok.pad_token_id] * pad_len
        attention_mask = [1] * len(prompt_ids) + [0] * pad_len

        # Extract time series fields
        codes = example["codes"]
        values = example["values"]
        times = example["times"]
        
        # Create masks
        numeric_value_mask = [1 if v != 0 else 0 for v in values]
        static_mask = [0] * len(values)
        ts_attn_mask = [1.0] * len(codes)  # 1 for all valid tokens

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "code": codes,
            "numeric_value": values,
            "time_values": times,
            "time_delta_days": times,
            "numeric_value_mask": numeric_value_mask,
            "static_mask": static_mask,
            "ts_attn_mask": ts_attn_mask,
            "target_code": example["target_code"],
            "target_value": example["target_value"],
            "target_time": example["target_time"],
            "unit": "" if unit is None else unit
        }

    return preprocess


# ==========================================
# MAIN
# ==========================================
@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):

    TEST_PATH = "/ssd-shared/julian_data/mimic/test_hf"
    OUTPUT_TEST = "/ssd-shared/julian_data/mimic/final_test_dataset"

    STATS_PATH = "/ssd-shared/julian_data/mimic/event_code_stats.json"
    TOKENIZER_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"

    # ======================================
    # TOKENIZER
    # ======================================
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

    if "<|ts|>" not in tok.get_vocab():
        tok.add_special_tokens({
            "additional_special_tokens": ["<|ts|>"]
        })
        print("Added <|ts|> token")

    if tok.eos_token_id is None:
        tok.add_special_tokens({"eos_token": "[EOS]"})

    print("Tokenizer vocab size:", len(tok))
    print("EOS token id:", tok.eos_token_id)

    # ======================================
    # LOAD DATA
    # ======================================
    print("\nLoading TEST dataset...")
    test_dataset = load_from_disk(TEST_PATH)
    print("Test size:", len(test_dataset))

    # ======================================
    # LOAD CODE MAP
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
    # PREPROCESS
    # ======================================
    preprocess_fn = get_preprocess_fn(tok, code_map)
    # test_dataset = test_dataset.filter(
    # lambda x: x["target_code"] in code_map
    # )
    print("\nProcessing TEST dataset...")
    test_dataset = test_dataset.map(
        preprocess_fn,
        remove_columns=test_dataset.column_names,
        desc="Processing TEST",
        num_proc=16,
    )

    # ======================================
    # SAVE
    # ======================================
    print("\nSaving TEST dataset...")
    test_dataset.save_to_disk(OUTPUT_TEST)

    print("Saved test dataset to:", OUTPUT_TEST)


# ==========================================
# ENTRY
# ==========================================
if __name__ == "__main__":
    main()