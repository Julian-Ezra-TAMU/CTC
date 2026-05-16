import os
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer
import re
import json


#/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/test_prompt_dataset_4096
#/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/test_prompt_dataset_4096
# =========================================================
# PATHS
# =========================================================
TEST_DATASET_DIR = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/test_prompt_dataset_4096"
OUTPUT_PATH = "/ssd-shared/julian_data/mimic/test_hf"
TOKENIZER_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"
CODE_MAP_PATH = "/ssd-shared/julian_data/mimic/event_code_stats.json"

EPS = 1e-6

# =========================================================
# PRECOMPILED REGEX (FASTER)
# =========================================================
PAREN_RE = re.compile(r"\(.*?\)")
SPACE_RE = re.compile(r"\s+")

# =========================================================
# NORMALIZATION
# =========================================================
def normalize_name(name):
    name = name.lower().strip()
    name = PAREN_RE.sub("", name)
    name = SPACE_RE.sub(" ", name)
    return name.strip()

# =========================================================
# PARSING
# =========================================================
def parse_event_text(event_text):
    parts = event_text.split()
    time_tokens, rest = [], []
    for p in parts:
        if p.startswith("[") and p.endswith("]"):
            time_tokens.append(p[1:-1])
        else:
            rest.append(p)
    return {"time_tokens": time_tokens, "rest_tokens": rest}

def decode_body_to_events(body):
    return [e.strip() for e in body.split("|endofevent|") if e.strip()]

def extract_header_and_body(text):
    idx = text.find("[DAY_")
    return (text[:idx], text[idx:]) if idx != -1 else (text, "")

def time_tokens_to_minutes(tokens):
    d, h, m = 1, 0, 0
    for t in tokens:
        if t.startswith("DAY_"):
            d = int(t.split("_")[1])
        elif t.endswith("h"):
            h = int(t[:-1])
        elif t.endswith("m"):
            m = int(t[:-1])
    return (d - 1) * 1440 + h * 60 + m

# =========================================================
# FAST FLOAT CHECK
# =========================================================
def is_float(s):
    try:
        float(s)
        return True
    except:
        return False

def parse_lab_event(rest):
    tokens = rest[1:]

    # merge decimals: 130. 0 → 130.0
    fixed = []
    i = 0
    while i < len(tokens):
        if tokens[i].endswith('.') and i+1 < len(tokens) and tokens[i+1].isdigit():
            fixed.append(tokens[i] + tokens[i+1])
            i += 2
        else:
            fixed.append(tokens[i])
            i += 1
    tokens = fixed

    # find numeric value
    val_idx = None
    for i in reversed(range(len(tokens))):
        if is_float(tokens[i]):
            val_idx = i
            break

    if val_idx is None:
        return " ".join(tokens), None

    name = " ".join(tokens[:val_idx])
    value = float(tokens[val_idx])

    return name, value

# =========================================================
# NORMALIZATION FOR VALUES
# =========================================================
def normalize_z(v, mean, std):
    return (v - mean) / (std + EPS) if std else 0.0

# =========================================================
# LOAD CODE MAP (OPTIMIZED)
# =========================================================
def load_code_map(path):
    with open(path, "r") as f:
        stats = json.load(f)

    code_map = {}
    lab_name_map = {}

    for entry in stats:
        key = (entry["event_type"], entry["code_name"])
        code_map[key] = entry

        if entry["event_type"] == "labevents":
            # store under both original and normalized key so parenthetical
            # names (e.g. "inr ( pt )") match after normalize_name strips parens
            lab_name_map[entry["code_name"]] = entry
            lab_name_map[normalize_name(entry["code_name"])] = entry

    print(f"Loaded {len(code_map)} codes")
    return code_map, lab_name_map

# =========================================================
# MATCHING (FASTER)
# =========================================================
def get_code_entry(raw_name, code_map, lab_name_map):
    name = normalize_name(raw_name)

    # exact match (fast)
    if name in lab_name_map:
        return lab_name_map[name]

    # fallback (unchanged logic)
    for cname, entry in lab_name_map.items():
        if cname in name:
            return entry

    return None

# =========================================================
# PROCESS SINGLE EXAMPLE (FOR PARALLELISM)
# =========================================================
def process_example(example, tokenizer, code_map, lab_name_map):

    text = tokenizer.decode(example["prompt_tokens"])
    header, body = extract_header_and_body(text)

    # =========================
    # PARSE EVENTS
    # =========================
    events = decode_body_to_events(body)
    parsed = [parse_event_text(e) for e in events]

    if not parsed:
        return None

    t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
    t0 = t_abs[0]

    t_delta = [0]
    for i in range(1, len(t_abs)):
        t_delta.append(t_abs[i] - t_abs[i-1])

    codes, vals, times = [], [], []

    # =========================
    # 🔥 STATIC FEATURES (NEW)
    # =========================
    parts = [p.strip() for p in header.split("|")]

    for p in parts:
        tokens = p.split()
        if len(tokens) < 2:
            continue

        etype = tokens[0].lower()

        # AGE (normalized)
        if etype == "age":
            key = ("static", "AGE")
            if key in code_map:
                try:
                    raw_age = float(tokens[1])
                except:
                    continue

                entry = code_map[key]
                val = normalize_z(raw_age, entry["mean"], entry["std"])

                codes.append(entry["code_id"])
                vals.append(val)
                times.append(-1.0)   # 🔥 static time

        # GENDER (categorical)
        elif etype == "gender":
            gender = tokens[1].upper()
            key = ("static", f"GENDER_{gender}")

            if key in code_map:
                entry = code_map[key]
                codes.append(entry["code_id"])
                vals.append(0.0)
                times.append(-1.0)

        # RACE (categorical)
        elif etype == "race":
            race = "_".join(tokens[1:]).upper()
            key = ("static", f"RACE_{race}")

            if key in code_map:
                entry = code_map[key]
                codes.append(entry["code_id"])
                vals.append(0.0)
                times.append(0.0)

    # =========================
    # TIME SERIES EVENTS
    # =========================
    for ev, t, dt in zip(parsed, t_abs, t_delta):
        rest = ev["rest_tokens"]
        if not rest:
            continue

        etype = rest[0].lower()

        if etype == "labevents":
            raw_name, raw = parse_lab_event(rest)

            entry = get_code_entry(raw_name, code_map, lab_name_map)
            if entry is None or raw is None:
                continue

            val = normalize_z(raw, entry["mean"], entry["std"])

            codes.append(entry["code_id"])
            vals.append(val)
            times.append(np.log1p(dt))

        else:
            name = normalize_name(" ".join(rest[1:]))

            key = (etype, name)
            if key not in code_map:
                continue

            entry = code_map[key]

            codes.append(entry["code_id"])
            vals.append(0.0)
            times.append(np.log1p(dt))

    if len(codes) == 0:
        return None

    # =========================
    # TARGET
    # =========================
    lab_text = tokenizer.decode(example["lab_tokens"])
    parsed_target = parse_event_text(lab_text)

    t_target = time_tokens_to_minutes(parsed_target["time_tokens"]) - t0

    rest = parsed_target["rest_tokens"]
    raw_name, raw_value = parse_lab_event(rest)

    entry = get_code_entry(raw_name, code_map, lab_name_map)
    if entry is None or raw_value is None:
        return None

    return {
        "codes":        np.array(codes, dtype=np.int32),
        "values":       np.array(vals,  dtype=np.float32),
        "times":        np.array(times, dtype=np.float32),
        "target_code":  np.int32(entry["code_id"]),
        "target_value": np.float32(raw_value),
        "target_time":  np.int32(t_target),
        "icu_id":       example["icu_id"],
    }

# =========================================================
# MAIN
# =========================================================
from datasets import Dataset

NUM_PROC = 16

# Globals set in main before map — inherited by forked workers
_tokenizer    = None
_code_map     = None
_lab_name_map = None


def _map_fn(example):
    out = process_example(example, _tokenizer, _code_map, _lab_name_map)
    if out is None:
        return {"_valid": False,
                "codes":        np.array([], dtype=np.int32),
                "values":       np.array([], dtype=np.float32),
                "times":        np.array([], dtype=np.float32),
                "target_code":  np.int32(-1),
                "target_value": np.float32(0.0),
                "target_time":  np.int32(0),
                "icu_id":       ""}
    out["_valid"] = True
    return out


def main():
    global _tokenizer, _code_map, _lab_name_map

    _tokenizer              = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)
    _code_map, _lab_name_map = load_code_map(CODE_MAP_PATH)

    ds = load_from_disk(TEST_DATASET_DIR)
    print(f"Processing {len(ds)} examples with {NUM_PROC} workers...")

    ds = ds.map(_map_fn, num_proc=NUM_PROC, desc="processing",
                remove_columns=ds.column_names)
    ds = ds.filter(lambda x: x["_valid"], num_proc=NUM_PROC, desc="filtering")
    ds = ds.remove_columns(["_valid"])

    print(f"Final dataset size: {len(ds)}")
    ds.save_to_disk(OUTPUT_PATH)
    print("DONE")

if __name__ == "__main__":
    main()