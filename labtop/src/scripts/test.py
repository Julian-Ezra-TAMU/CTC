from datasets import load_from_disk

# ds = load_from_disk(
#     "/ssd-shared/julian_data/mimic/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
# )

# import h5py

# h5_path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/eicu.h5"  # update this

# with h5py.File(h5_path, "r") as f:
#     ehr = f["ehr"]
#     stay_id = list(ehr.keys())[0]
#     g = ehr[stay_id]

#     # 🔥 base info
#     base_info = g["base_info"][()]
#     if isinstance(base_info, bytes):
#         base_info = base_info.decode()

#     print("\n=== BASE INFO ===")
#     print(base_info)

#     times = g["time"][:]
#     tablenames = g["tablename"][:]
#     itemnames = g["itemname"][:]
#     values = g["value"][:] if "value" in g else None
#     units = g["valueuom"][:] if "valueuom" in g else None

#     print("\n=== SAMPLE EVENTS ===")
#     n = len(times)

#     for i in range(min(20, n)):
#         t = times[i]
#         table = tablenames[i].decode()
#         item = itemnames[i].decode()
#         val = values[i].decode() if values is not None else ""
#         unit = units[i].decode() if units is not None else ""

#         print(f"{i:02d} | t={t} | {table} | {item} | {val} {unit}")

import sys
import os

# Add project root to PYTHONPATH
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import hydra
from omegaconf import DictConfig
from datasets import load_from_disk
from core.utils.helpers import get_tokenizer


# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg: DictConfig):

#     # Load tokenizer
#     tokenizer = get_tokenizer(cfg)

#     # Load dataset
#     #path = "/ssd-shared/julian_data/mimic/2.2/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
#     #path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_prompt_dataset_4096"
#     dataset = load_from_disk(path)

#     print(f"Dataset size: {len(dataset)}")

#     # Output file
#     output_path = "/ssd-shared/julian_data/eicu/decoded_prompts_valid_prompt_dataset_4096.txt"

#     with open(output_path, "w") as f:
#         for i in range(len(dataset)):  # change to more if needed
#             tokens = dataset[i]["tokens"]

#             # Ensure tokens are list
#             if hasattr(tokens, "tolist"):
#                 tokens = tokens.tolist()

#             decoded = tokenizer.decode(tokens, skip_special_tokens=False)

#             # Format nicely (one event per line)
#             formatted = decoded.replace("|endofevent|", "\n")

#             f.write(f"===== SAMPLE {i} =====\n")
#             f.write(formatted)
#             f.write("\n\n")

#             if i == 10:
#                 break

#     print(f"Saved decoded prompts to {output_path}")


# if __name__ == "__main__":
#     main()

# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg: DictConfig):

#     from omegaconf import OmegaConf
#     from transformers import AutoTokenizer

#     # tokenizer = AutoTokenizer.from_pretrained(
#     #     "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
#     # )
#     tokenizer = get_tokenizer(cfg)
#     print("\n===== FULL CONFIG =====")
#     print(OmegaConf.to_yaml(cfg))

#     print("\n===== TOKENIZER DEBUG =====")
#     print("Vocab size:", len(tokenizer))

#     # 🔥 CRITICAL: check if tokens exist
#     test_tokens = ["[DAY_1]", "[MON]", "[23h]", "[30m]", "|endofevent|"]

#     for tok in test_tokens:
#         ids = tokenizer.encode(tok, add_special_tokens=False)
#         decoded = tokenizer.decode(ids)
#         print(f"{tok} -> {ids} -> {decoded}")

#     # 🔥 Check if tokens are truly single tokens
#     print("\n===== TOKEN SPLIT CHECK =====")
#     for tok in test_tokens:
#         pieces = tokenizer.tokenize(tok)
#         print(f"{tok} -> {pieces}")

#     # -------------------------------
#     # LOAD DATASET
#     # -------------------------------
#     #path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/test_prompt_dataset_4096"
#     path ="/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/test_prompt_dataset_4096"
#     dataset = load_from_disk(path)

#     print(f"\nDataset size: {len(dataset)}")

#     # 🔥 Inspect raw token IDs BEFORE decoding
#     sample = dataset[0]
#     print("\n===== RAW TOKEN IDS SAMPLE =====")
#     print(sample["prompt_tokens"][:50])

#     # 🔥 Check if expected token IDs exist
#     print("\n===== CHECK TOKEN IDS FOR DAY TOKENS =====")
#     day_id = tokenizer.encode("[DAY_1]", add_special_tokens=False)
#     print("[DAY_1] id:", day_id)

#     if day_id:
#         print("Does dataset contain this id?",
#               day_id[0] in sample["prompt_tokens"])

#     # -------------------------------
#     # NORMAL DECODING
#     # -------------------------------
#     output_path = "/ssd-shared/julian_data/eicu/decoded_prompts_valid_prompt_dataset_4096.txt"

#     with open(output_path, "w") as f:
#         for i in range(len(dataset)):

#             sample = dataset[i]

#             prompt_tokens = sample["prompt_tokens"]
#             if hasattr(prompt_tokens, "tolist"):
#                 prompt_tokens = prompt_tokens.tolist()

#             prompt_text = tokenizer.decode(prompt_tokens, skip_special_tokens=False)
#             prompt_text = prompt_text.replace("|endofevent|", "\n")

#             lab_tokens = sample["lab_tokens"]
#             if hasattr(lab_tokens, "tolist"):
#                 lab_tokens = lab_tokens.tolist()

#             lab_text = tokenizer.decode(lab_tokens, skip_special_tokens=False)

#             prev_tokens = sample["previous_value_tokens"]
#             if hasattr(prev_tokens, "tolist"):
#                 prev_tokens = prev_tokens.tolist()

#             if len(prev_tokens) > 0:
#                 prev_text = tokenizer.decode(prev_tokens, skip_special_tokens=False)
#                 prev_text = prev_text.replace("|endofevent|", "\n")
#             else:
#                 prev_text = "None"

#             f.write(f"===== SAMPLE {i} =====\n")
#             f.write("\n--- PROMPT ---\n")
#             f.write(prompt_text + "\n")
#             f.write("\n--- TARGET LAB ---\n")
#             f.write(lab_text + "\n")
#             f.write("\n--- TRUE VALUE ---\n")
#             f.write(str(sample["lab_value"]) + "\n")
#             f.write("\n--- PREVIOUS VALUES ---\n")
#             f.write(prev_text + "\n\n")

#     print(f"\nSaved decoded prompts to {output_path}")
# if __name__ == "__main__":
#     main()
# import pandas as pd

# df = pd.read_csv("/hdd-data/physionet.org/files/eicu-crd/2.0/lab.csv", nrows=0)
# print(df.columns.tolist())
# from datasets import load_from_disk

# path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/test_prompt_dataset_4096"

# dataset = load_from_disk(path)

# print("Total samples:", len(dataset))
# import h5py
# import numpy as np
# from collections import Counter

# h5_path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/eicu.h5"   # <-- change this

# def decode(x):
#     if isinstance(x, bytes):
#         return x.decode("utf-8")
#     return x

# with h5py.File(h5_path, "r") as f:
#     print("\n=== Top-level keys ===")
#     print(list(f.keys()))

#     ehr = f["ehr"]
#     stay_ids = list(ehr.keys())

#     print(f"\nTotal stays: {len(stay_ids)}")

#     # pick a few stays to inspect
#     sample_stays = stay_ids[:3]

#     for stay_id in sample_stays:
#         print(f"\n=== Stay ID: {stay_id} ===")
#         stay = ehr[stay_id]

#         print("Keys:", list(stay.keys()))

#         for key in stay.keys():
#             ds = stay[key]

#             if ds.shape == ():  # scalar
#                 data = ds[()]
#                 print(f"{key}: {decode(data)}")
#             else:
#                 data = ds[:5]
#                 decoded = [decode(x) for x in data]
#                 print(f"{key}: {decoded}")
#             decoded = [decode(x) for x in data]
#             print(f"{key}: {decoded}")

#     # --------------------------------------------------
#     # 🔥 VALUE ANALYSIS (IMPORTANT FOR YOUR BUG)
#     # --------------------------------------------------
#     print("\n=== VALUE ANALYSIS ===")

#     total_values = 0
#     numeric_count = 0
#     non_numeric_samples = []

#     for stay_id in stay_ids[:100]:  # sample first 100 stays
#         stay = ehr[stay_id]

#         if "value" not in stay:
#             continue

#         values = [decode(x) for x in stay["value"][:]]

#         for v in values:
#             total_values += 1

#             try:
#                 float(str(v).replace(",", "").strip())
#                 numeric_count += 1
#             except:
#                 if len(non_numeric_samples) < 20:
#                     non_numeric_samples.append(v)

#     print(f"Total values checked: {total_values}")
#     print(f"Numeric values: {numeric_count}")
#     print(f"Non-numeric values: {total_values - numeric_count}")
#     print(f"Numeric %: {numeric_count / max(total_values,1) * 100:.2f}%")

#     print("\nSample non-numeric values:")
#     for v in non_numeric_samples:
#         print(v)

#     # --------------------------------------------------
#     # 🔥 TABLE DISTRIBUTION
#     # --------------------------------------------------
#     print("\n=== TABLE DISTRIBUTION ===")

#     table_counter = Counter()

#     for stay_id in stay_ids[:100]:
#         stay = ehr[stay_id]
#         if "tablename" in stay:
#             tables = [decode(x) for x in stay["tablename"][:]]
#             table_counter.update(tables)

#     print(table_counter.most_common(10))

#     # --------------------------------------------------
#     # 🔥 CHECK EMPTY / BAD STAYS
#     # --------------------------------------------------
#     print("\n=== EMPTY / BAD STAYS CHECK ===")

#     empty_count = 0

#     for stay_id in stay_ids[:100]:
#         stay = ehr[stay_id]
#         if len(stay["time"]) == 0:
#             empty_count += 1

#     print(f"Empty stays (sample): {empty_count}")

# import json
# import math
# import re
# from collections import defaultdict
# from pathlib import Path

# from datasets import load_from_disk
# from transformers import AutoTokenizer

# # ---------------- CONFIG ----------------
# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"

# TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"

# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/eicu/event_code_stats_zscore.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/eicu/train_supervised.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/eicu/val_supervised.json"

# MAX_ROWS = 10   # 🔥 set None for full run
# EPS = 1e-6
# TIME_MODE = "prev"
# # ----------------------------------------

# # ---------- Static mappings ----------
# GENDER_MAP = {"male": 0, "female": 1}
# RACE_LIST = ["white", "black", "asian", "hispanic", "other"]

# digit_or_dot = re.compile(r"^[\d\.\-]+$")


# # =========================================================
# # 🧩 BASIC PARSING
# # =========================================================

# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     if idx == -1:
#         return text, ""
#     return text[:idx], text[idx:]


# def decode_body_to_events(body_text):
#     return [e.strip() for e in body_text.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     day, hour, minute = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             try:
#                 day = int(t.split("_")[1])
#             except:
#                 pass
#         elif t.endswith("h"):
#             try:
#                 hour = int(t[:-1])
#             except:
#                 pass
#         elif t.endswith("m"):
#             try:
#                 minute = int(t[:-1])
#             except:
#                 pass
#     return (day - 1) * 1440 + hour * 60 + minute


# def parse_lab_event(rest_tokens):
#     if len(rest_tokens) < 2:
#         return "", None

#     tail = rest_tokens[1:]
#     for i, tok in enumerate(tail):
#         if digit_or_dot.match(tok):
#             name = " ".join(tail[:i])
#             try:
#                 val = float(tok)
#             except:
#                 val = None
#             return name.lower().strip(), val

#     return " ".join(tail).lower().strip(), None


# def parse_other(rest_tokens):
#     return " ".join(rest_tokens[1:]).lower().strip()


# def normalize_z(value, mean, std):
#     if std is None or std <= 0:
#         return 0.0
#     return (value - mean) / (std + EPS)


# def parse_static_header(header):
#     header = header.lower()
#     parts = [p.strip() for p in header.split("|")]

#     age_raw = None
#     gender = None
#     race = None

#     for p in parts:
#         if p.startswith("age"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 try:
#                     age_raw = float(toks[1])
#                 except:
#                     pass
#         elif p.startswith("gender"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 gender = toks[1]
#         elif p.startswith("race"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 race = toks[1]

#     age_norm = age_raw / 100.0 if age_raw is not None else None
#     gender_id = GENDER_MAP.get(gender, -1)
#     race_id = RACE_LIST.index(race) if race in RACE_LIST else len(RACE_LIST) - 1

#     return {
#         "age_raw": age_raw,
#         "age_norm": age_norm,
#         "gender_id": gender_id,
#         "race_id": race_id,
#     }


# # =========================================================
# # 🟦 PASS 1: COMPUTE STATS
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     stats = defaultdict(list)

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)
#     print(f"PASS1: {n} rows")

#     for i in range(n):
#         tokens = ds[i]["tokens"]
#         if hasattr(tokens, "tolist"):
#             tokens = tokens.tolist()

#         text = tokenizer.decode(tokens)
#         _, body = extract_header_and_body(text)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]

#             if not rest or rest[0].lower() != "lab":
#                 continue

#             code, val = parse_lab_event(rest)
#             if val is not None:
#                 stats[code].append(val)

#     code_map = {}
#     for code, values in stats.items():
#         if len(values) < 5:
#             continue

#         mean = sum(values) / len(values)
#         var = sum((v - mean) ** 2 for v in values) / len(values)
#         std = math.sqrt(var)

#         code_map[code] = {
#             "code_id": len(code_map),
#             "mean": mean,
#             "std": std,
#         }

#     print(f"PASS1 DONE: {len(code_map)} codes")
#     return code_map


# # =========================================================
# # ➕ ADD STATIC CODES
# # =========================================================

# def add_static_codes(code_map):
#     next_id = len(code_map)

#     code_map["__age__"] = {"code_id": next_id}; next_id += 1
#     code_map["__gender_male__"] = {"code_id": next_id}; next_id += 1
#     code_map["__gender_female__"] = {"code_id": next_id}; next_id += 1

#     for r in RACE_LIST:
#         code_map[f"__race_{r}__"] = {"code_id": next_id}
#         next_id += 1

#     return code_map


# # =========================================================
# # 🟩 PASS 2: BUILD DATASET
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     all_samples = []

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)
#     print(f"PASS2 {label}: {n} rows")

#     for i in range(n):
#         row = ds[i]
#         icu_id = row.get("icu_id", f"{label}_{i}")

#         tokens = row["tokens"]
#         if hasattr(tokens, "tolist"):
#             tokens = tokens.tolist()

#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static_feats = parse_static_header(header)

#         events = decode_body_to_events(body)
#         parsed_events = [parse_event_text(e) for e in events]

#         if not parsed_events:
#             continue

#         t_abs = [time_tokens_to_minutes(ev["time_tokens"]) for ev in parsed_events]

#         if TIME_MODE == "prev":
#             t_delta = [0] + [t_abs[j] - t_abs[j-1] for j in range(1, len(t_abs))]
#         else:
#             t0 = t_abs[0]
#             t_delta = [t - t0 for t in t_abs]

#         t_log = [math.log(x + EPS) for x in t_delta]

#         # ---------- INIT HISTORY WITH STATIC ----------
#         codes_hist, values_hist, times_hist = [], [], []

#         # Age
#         if static_feats["age_norm"] is not None:
#             codes_hist.append(code_map["__age__"]["code_id"])
#             values_hist.append(static_feats["age_norm"])
#             times_hist.append(0.0)

#         # Gender
#         if static_feats["gender_id"] == 0:
#             codes_hist.append(code_map["__gender_male__"]["code_id"])
#             values_hist.append(0.0)
#             times_hist.append(0.0)
#         elif static_feats["gender_id"] == 1:
#             codes_hist.append(code_map["__gender_female__"]["code_id"])
#             values_hist.append(0.0)
#             times_hist.append(0.0)

#         # Race
#         race_name = RACE_LIST[static_feats["race_id"]]
#         race_key = f"__race_{race_name}__"
#         if race_key in code_map:
#             codes_hist.append(code_map[race_key]["code_id"])
#             values_hist.append(0.0)
#             times_hist.append(0.0)

#         # ---------- MAIN LOOP ----------
#         for ev, t in zip(parsed_events, t_log):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype == "lab":
#                 code_name, raw_val = parse_lab_event(rest)
#             else:
#                 code_name = parse_other(rest)
#                 raw_val = None

#             if code_name not in code_map:
#                 continue

#             entry = code_map[code_name]
#             code_id = entry["code_id"]

#             value_norm = 0.0
#             if raw_val is not None and "mean" in entry:
#                 value_norm = normalize_z(raw_val, entry["mean"], entry["std"])

#             # CREATE SAMPLE
#             if etype == "lab" and raw_val is not None and len(codes_hist) > 0:
#                 sample = {
#                     "icu_id": icu_id,
#                     "events": {
#                         "codes": codes_hist.copy(),
#                         "values": values_hist.copy(),
#                         "times": times_hist.copy(),
#                     },
#                     "target": {
#                         "code": code_id,
#                         "value": value_norm,
#                         "time": t,
#                     },
#                 }
#                 all_samples.append(sample)

#                 if MAX_ROWS is not None and len(all_samples) == 1:
#                     print("\n🔍 SAMPLE:")
#                     print(json.dumps(sample, indent=2))

#             # append AFTER
#             codes_hist.append(code_id)
#             values_hist.append(value_norm)
#             times_hist.append(t)

#     print(f"PASS2 {label} DONE: {len(all_samples)} samples")
#     return all_samples


# # =========================================================
# # 🚀 MAIN
# # =========================================================

# def main():
#     tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     # PASS 1
#     code_map = pass1_compute_stats(train_ds, tokenizer)
#     code_map = add_static_codes(code_map)

#     Path(OUTPUT_STATS_PATH).parent.mkdir(parents=True, exist_ok=True)
#     with open(OUTPUT_STATS_PATH, "w") as f:
#         json.dump(code_map, f, indent=2)

#     # PASS 2
#     train_samples = process_dataset(train_ds, tokenizer, code_map, "train")
#     val_samples   = process_dataset(val_ds, tokenizer, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train_samples, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val_samples, f)

#     print("\n✅ DONE")


# if __name__ == "__main__":
#     main()

# import pandas as pd

# df = pd.read_csv("/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/eicu_cohort.csv")

# print(df.columns)

# print("\n--- Split counts (stays) ---")
# print(df['split_42'].value_counts())

# print("\n--- Percentages ---")
# print((df['split_42'].value_counts(normalize=True) * 100).round(2))

# print("\n--- Unique patients per split ---")
# print(df.groupby('split_42')['uniquepid'].nunique())

# import json
# import math
# import re
# from collections import defaultdict
# from pathlib import Path

# from datasets import load_from_disk
# from transformers import AutoTokenizer

# # ---------------- CONFIG ----------------
# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"

# TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"

# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/eicu/event_code_stats.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/eicu/train_supervised.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/eicu/val_supervised.json"

# MAX_ROWS = None   # set None for full run
# EPS = 1e-6
# TIME_MODE = "prev"

# GENDER_MAP = {"male": 0, "female": 1}
# RACE_LIST = ["white", "black", "asian", "hispanic", "other"]

# digit_or_dot = re.compile(r"^[\d\.\-]+$")


# # =========================================================
# # PARSING
# # =========================================================

# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     if idx == -1:
#         return text, ""
#     return text[:idx], text[idx:]


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     day, hour, minute = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             try:
#                 day = int(t.split("_")[1])
#             except:
#                 pass
#         elif t.endswith("h"):
#             try:
#                 hour = int(t[:-1])
#             except:
#                 pass
#         elif t.endswith("m"):
#             try:
#                 minute = int(t[:-1])
#             except:
#                 pass
#     return (day - 1) * 1440 + hour * 60 + minute


# def parse_lab_event(rest):
#     tail = rest[1:]
#     for i, tok in enumerate(tail):
#         if digit_or_dot.match(tok):
#             name = " ".join(tail[:i])
#             try:
#                 val = float(tok)
#             except:
#                 val = None
#             return name.lower().strip(), val
#     return " ".join(tail).lower().strip(), None


# def parse_other(rest):
#     return " ".join(rest[1:]).lower().strip()


# def normalize_z(v, mean, std):
#     if std is None or std <= 0:
#         return 0.0
#     return (v - mean) / (std + EPS)


# def parse_static_header(header):
#     parts = [p.strip() for p in header.lower().split("|")]

#     age_raw, gender, race = None, None, None

#     for p in parts:
#         if p.startswith("age"):
#             try:
#                 age_raw = float(p.split()[1])
#             except:
#                 pass
#         elif p.startswith("gender"):
#             gender = p.split()[1]
#         elif p.startswith("race"):
#             race = p.split()[1]

#     age_norm = age_raw / 100.0 if age_raw is not None else None
#     gender_id = GENDER_MAP.get(gender, -1)
#     race_id = RACE_LIST.index(race) if race in RACE_LIST else 4

#     return {
#         "age_norm": age_norm,
#         "gender_id": gender_id,
#         "race_id": race_id,
#     }


# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         tokens = ds[i]["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens
#         text = tokenizer.decode(tokens)

#         _, body = extract_header_and_body(text)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype == "lab":
#                 name, val = parse_lab_event(rest)
#             else:
#                 name = parse_other(rest)
#                 val = None

#             if not name:
#                 continue

#             key = (etype, name)
#             counts[key] += 1

#             if val is not None:
#                 value_stats[key].append(val)

#     entries = []

#     for (etype, name), count in counts.items():
#         values = value_stats.get((etype, name), [])

#         if len(values) >= 5:
#             mean = sum(values) / len(values)
#             std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
#         else:
#             mean, std = None, None

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "count": count,
#             "mean": mean,
#             "std": std,
#         })

#     # sort by event_type
#     entries.sort(key=lambda x: x["event_type"])

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e

#     print(f"PASS1 DONE: {len(code_map)} codes")
#     return code_map


# # =========================================================
# # STATIC CODES
# # =========================================================

# def add_static_codes(code_map):
#     next_id = len(code_map)

#     code_map[("static", "age")] = {"code_id": next_id}; next_id += 1
#     code_map[("static", "gender_MALE")] = {"code_id": next_id}; next_id += 1
#     code_map[("static", "gender_FEMALE")] = {"code_id": next_id}; next_id += 1

#     for r in RACE_LIST:
#         code_map[("static", f"race_{r}")] = {"code_id": next_id}
#         next_id += 1

#     return code_map


# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     all_samples = []

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         row = ds[i]
#         tokens = row["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens

#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         events = decode_body_to_events(body)
#         parsed = [parse_event_text(e) for e in events]

#         if not parsed:
#             continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
#         t_delta = [0] + [t_abs[j]-t_abs[j-1] for j in range(1,len(t_abs))]
#         t_log = [math.log(x+EPS) for x in t_delta]

#         codes, values, times = [], [], []

#         # ---------- STATIC ----------
#         if static["age_norm"] is not None:
#             codes.append(code_map[("static","age")]["code_id"])
#             values.append(static["age_norm"])
#             times.append(0.0)

#         if static["gender_id"] == 0:
#             codes.append(code_map[("static","gender_MALE")]["code_id"])
#         elif static["gender_id"] == 1:
#             codes.append(code_map[("static","gender_FEMALE")]["code_id"])
#         values.append(0.0); times.append(0.0)

#         race = RACE_LIST[static["race_id"]]
#         codes.append(code_map[("static",f"race_{race}")]["code_id"])
#         values.append(0.0); times.append(0.0)

#         # ---------- EVENTS ----------
#         for ev, t in zip(parsed, t_log):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype == "lab":
#                 name, raw = parse_lab_event(rest)
#             else:
#                 name = parse_other(rest)
#                 raw = None

#             key = (etype, name)
#             if key not in code_map:
#                 continue

#             entry = code_map[key]
#             cid = entry["code_id"]

#             val = 0.0
#             if raw is not None and entry["mean"] is not None:
#                 val = normalize_z(raw, entry["mean"], entry["std"])

#             # create sample
#             if etype == "lab" and raw is not None and len(codes) > 0:
#                 all_samples.append({
#                     "events": {
#                         "codes": codes.copy(),
#                         "values": values.copy(),
#                         "times": times.copy()
#                     },
#                     "target": {
#                         "code": cid,
#                         "value": val,
#                         "time": t
#                     }
#                 })

#             codes.append(cid)
#             values.append(val)
#             times.append(t)

#     print(f"{label}: {len(all_samples)} samples")
#     return all_samples


# # =========================================================
# # MAIN
# # =========================================================

# def main():
#     tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     code_map = pass1_compute_stats(train_ds, tokenizer)
#     code_map = add_static_codes(code_map)

#     with open(OUTPUT_STATS_PATH, "w") as f:
#         stats_list = []

#         for (etype, name), entry in code_map.items():
#             stats_list.append({
#                 "event_type": etype,
#                 "code_name": name,
#                 "code_id": entry["code_id"],
#                 "mean": entry.get("mean"),
#                 "std": entry.get("std"),
#                 "count": entry.get("count"),
#             })

#         # optional: sort nicely
#         stats_list.sort(key=lambda x: (x["event_type"], x["code_id"]))

#         with open(OUTPUT_STATS_PATH, "w") as f:
#             json.dump(stats_list, f, indent=2)

#     train = process_dataset(train_ds, tokenizer, code_map, "train")
#     val   = process_dataset(val_ds, tokenizer, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val, f)

#     print("DONE")


# if __name__ == "__main__":
#     main()


# import json
# import math
# import re
# from collections import defaultdict
# from pathlib import Path

# from datasets import load_from_disk
# from transformers import AutoTokenizer

# # # =========================================================
# # # 🔧 CONFIG
# # # =========================================================

# DATASET_NAME = "eicu"   # 🔥 "eicu" or "mimic"

# BASE_PATH = "/ssd-shared/julian_data"

# TRAIN_DATASET_DIR = f"/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = f"/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"
# TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"

# OUTPUT_STATS_PATH = f"{BASE_PATH}/{DATASET_NAME}/event_code_stats_debug.json"
# OUTPUT_TRAIN_JSON = f"{BASE_PATH}/{DATASET_NAME}/train_supervised_debug.json"
# OUTPUT_VAL_JSON   = f"{BASE_PATH}/{DATASET_NAME}/val_supervised_debug.json"

# MAX_ROWS = 10
# EPS = 1e-6
# TIME_MODE = "prev"

# GENDER_MAP = {
#     "male": 0,
#     "m": 0,
#     "female": 1,
#     "f": 1
# }
# RACE_LIST = ["white", "black", "asian", "hispanic", "other"]

# digit_or_dot = re.compile(r"^[\d\.\-]+$")

# # =========================================================
# # 🔥 DATASET-SPECIFIC CONFIG
# # =========================================================

# if DATASET_NAME == "mimic":
#     LAB_EVENT_TYPES = {
#         "labevents",
#         "microbiologyevents"
#     }
# elif DATASET_NAME == "eicu":
#     LAB_EVENT_TYPES = {
#         "lab",
#         "microlab"
#     }
# else:
#     raise ValueError(f"Unknown DATASET_NAME: {DATASET_NAME}")


# # =========================================================
# # PARSING
# # =========================================================

# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     if idx == -1:
#         return text, ""
#     return text[:idx], text[idx:]


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     day, hour, minute = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             try:
#                 day = int(t.split("_")[1])
#             except:
#                 pass
#         elif t.endswith("h"):
#             try:
#                 hour = int(t[:-1])
#             except:
#                 pass
#         elif t.endswith("m"):
#             try:
#                 minute = int(t[:-1])
#             except:
#                 pass
#     return (day - 1) * 1440 + hour * 60 + minute


# def clean_name(name):
#     name = name.lower().strip()
#     name = re.sub(r"\s+", " ", name)
#     return name


# def parse_lab_event(rest):
#     tail = rest[1:]
#     for i, tok in enumerate(tail):
#         if digit_or_dot.match(tok):
#             name = " ".join(tail[:i])
#             try:
#                 val = float(tok)
#             except:
#                 val = None
#             return clean_name(name), val
#     return clean_name(" ".join(tail)), None


# def parse_other(rest):
#     return clean_name(" ".join(rest[1:]))


# def normalize_z(v, mean, std):
#     if std is None or std <= 0:
#         return 0.0
#     return (v - mean) / (std + EPS)


# def parse_static_header(header):
#     parts = [p.strip() for p in header.lower().split("|")]
#     age_raw, gender, race = None, None, None

#     for p in parts:
#         if p.startswith("age"):
#             try:
#                 age_raw = float(p.split()[1])
#             except:
#                 pass
#         elif p.startswith("gender"):
#             gender = p.split()[1]
#         elif p.startswith("race"):
#             race = p.split()[1]

#     age_norm = age_raw / 100.0 if age_raw is not None else None
#     gender_id = GENDER_MAP.get(gender, -1)
#     race_id = RACE_LIST.index(race) if race in RACE_LIST else 4

#     return {
#         "age_norm": age_norm,
#         "gender_id": gender_id,
#         "race_id": race_id,
#     }


# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     age_values = []
#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         tokens = ds[i]["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens
#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         # collect raw age
#         if static["age_norm"] is not None:
#             age_values.append(static["age_norm"] * 100.0)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]

#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 name, val = parse_lab_event(rest)
#             else:
#                 name = parse_other(rest)
#                 val = None

#             if not name:
#                 continue

#             key = (etype, name)
#             counts[key] += 1

#             if val is not None:
#                 value_stats[key].append(val)

#     entries = []

#     for (etype, name), count in counts.items():
#         values = value_stats.get((etype, name), [])

#         if etype in LAB_EVENT_TYPES:
#             if len(values) < 5:
#                 continue   # ❌ discard bad lab completely

#             mean = sum(values) / len(values)
#             std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

#         else:
#             mean, std = None, None

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "count": count,
#             "mean": mean,
#             "std": std,
#         })

#     entries.sort(key=lambda x: x["event_type"])

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e
#     if len(age_values) > 0:
#         age_mean = sum(age_values) / len(age_values)
#         age_std = math.sqrt(sum((v - age_mean) ** 2 for v in age_values) / len(age_values))
#     else:
#         age_mean, age_std = None, None

#     # store temporarily inside code_map (will be used later)
    
#     return code_map, age_mean, age_std, len(age_values)


# # =========================================================
# # STATIC CODES
# # =========================================================

# def add_static_codes(code_map, age_mean, age_std, age_count):
#     next_id = len(code_map)

#     code_map[("static", "age")] = {
#         "code_id": next_id,
#         "mean": age_mean,
#         "std": age_std,
#         "count": age_count
#     }
#     next_id += 1

#     code_map[("static", "gender_MALE")] = {"code_id": next_id}
#     next_id += 1

#     code_map[("static", "gender_FEMALE")] = {"code_id": next_id}
#     next_id += 1

#     for r in RACE_LIST:
#         code_map[("static", f"race_{r}")] = {"code_id": next_id}
#         next_id += 1

#     return code_map


# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     all_samples = []

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         row = ds[i]
#         tokens = row["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens

#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         events = decode_body_to_events(body)
#         parsed = [parse_event_text(e) for e in events]

#         if not parsed:
#             continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
#         t_delta = [0] + [t_abs[j]-t_abs[j-1] for j in range(1,len(t_abs))]
#         t_log = [math.log(x+EPS) for x in t_delta]

#         codes, values, times = [], [], []

#         # STATIC
#         if static["age_norm"] is not None:
#             codes.append(code_map[("static","age")]["code_id"])

#             age_raw = static["age_norm"] * 100.0
#             entry = code_map[("static","age")]

#             age_val = normalize_z(age_raw, entry["mean"], entry["std"]) if entry["mean"] else 0.0

#             values.append(age_val)
#             times.append(0.0)

#         if static["gender_id"] == 0:
#             codes.append(code_map[("static","gender_MALE")]["code_id"])
#             values.append(0.0); times.append(0.0)
#         elif static["gender_id"] == 1:
#             codes.append(code_map[("static","gender_FEMALE")]["code_id"])
#             values.append(0.0); times.append(0.0)

#         race = RACE_LIST[static["race_id"]]
#         codes.append(code_map[("static",f"race_{race}")]["code_id"])
#         values.append(0.0); times.append(0.0)

#         for ev, t in zip(parsed, t_log):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 name, raw = parse_lab_event(rest)
#             else:
#                 name = parse_other(rest)
#                 raw = None

#             key = (etype, name)
#             if key not in code_map:
#                 continue

#             entry = code_map[key]
#             cid = entry["code_id"]

#             val = 0.0
#             if raw is not None and entry["mean"] is not None:
#                 val = normalize_z(raw, entry["mean"], entry["std"])

#             if etype in LAB_EVENT_TYPES and raw is not None and len(codes) > 0:
#                 all_samples.append({
#                     "events": {
#                         "codes": codes.copy(),
#                         "values": values.copy(),
#                         "times": times.copy()
#                     },
#                     "target": {
#                         "code": cid,
#                         "value": val,
#                         "time": t
#                     }
#                 })

#             codes.append(cid)
#             values.append(val)
#             times.append(t)

#     print(f"{label}: {len(all_samples)} samples")
#     return all_samples


# # =========================================================
# # MAIN
# # =========================================================
# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg):
#     tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
#     #tokenizer = get_tokenizer(cfg)
#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     code_map, age_mean, age_std, age_count = pass1_compute_stats(train_ds, tokenizer)

#     code_map = add_static_codes(code_map, age_mean, age_std, age_count)

#     stats_list = []
#     for (etype, name), entry in code_map.items():
#         if "code_id" not in entry:
#             continue
#         stats_list.append({
#             "event_type": etype,
#             "code_name": name,
#             "code_id": entry["code_id"],
#             "mean": entry.get("mean"),
#             "std": entry.get("std"),
#             "count": entry.get("count"),
#         })

#     stats_list.sort(key=lambda x: (x["event_type"], x["code_id"]))

#     with open(OUTPUT_STATS_PATH, "w") as f:
#         json.dump(stats_list, f, indent=2)

#     train = process_dataset(train_ds, tokenizer, code_map, "train")
#     val   = process_dataset(val_ds, tokenizer, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val, f)

#     print("DONE")


# if __name__ == "__main__":
#     main()

# =========================================================
# STRICT LAB MAP (eICU)
# =========================================================

LAB_MAP = {
    "bedside glucose": ("bedside glucose", "mg/dL"),
    "potassium": ("potassium", "mmol/L"),
    "sodium": ("sodium", "mmol/L"),
    "glucose": ("glucose", "mg/dL"),
    "hgb": ("hgb", "g/dL"),
    "chloride": ("chloride", "mmol/L"),
    "creatinine": ("creatinine", "mg/dL"),
    "hct": ("hct", "%"),
    "bun": ("bun", "mg/dL"),
    "calcium": ("calcium", "mg/dL"),
    "bicarbonate": ("bicarbonate", "mmol/L"),
    "platelets x 1000": ("platelets x 1000", "K/mcL"),
    "wbc x 1000": ("wbc x 1000", "K/mcL"),
    "rbc": ("rbc", "M/mcL"),
    "mcv": ("mcv", "fL"),
    "mchc": ("mchc", "g/dL"),
    "mch": ("mch", "pg"),
    "rdw": ("rdw", "%"),
    "anion gap": ("anion gap", ""),
    "magnesium": ("magnesium", "mg/dL"),
    "mpv": ("mpv", "fL"),
    "pao2": ("pao2", "mm Hg"),
    "paco2": ("paco2", "mm Hg"),
    "ph": ("ph", ""),
    "monos": ("monos", "%"),
    "lymphs": ("lymphs", "%"),
    "hco3": ("hco3", "mmol/L"),
    "phosphate": ("phosphate", "mg/dL"),
    "polys": ("polys", "%"),
    "fio2": ("fio2", "%"),
    "albumin": ("albumin", "g/dL"),
    "base excess": ("base excess", "mEq/L"),
    "o2 sat": ("o2 sat", "%"),
    "ast": ("ast", "Units/L"),
    "total protein": ("total protein", "g/dL"),
    "alt": ("alt", "Units/L"),
    "alkaline phos": ("alkaline phos", "Units/L"),
    "total bilirubin": ("total bilirubin", "mg/dL"),
    "pt - inr": ("pt - inr", "ratio"),
    "eos": ("eos", "%"),
    "basos": ("basos", "%"),
}
# import json
# import math
# import re
# from collections import defaultdict
# from pathlib import Path

# from datasets import load_from_disk
# from transformers import AutoTokenizer

# # =========================================================
# # CONFIG
# # =========================================================

# DATASET_NAME = "mimic"   # 🔥 "eicu" or "mimic"

# BASE_PATH = "/ssd-shared/julian_data"

# TRAIN_DATASET_DIR = f"/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = f"/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/valid_dataset_4096"


# OUTPUT_STATS_PATH = f"{BASE_PATH}/{DATASET_NAME}/event_code_stats.json"
# OUTPUT_TRAIN_JSON = f"{BASE_PATH}/{DATASET_NAME}/train_supervised.json"
# OUTPUT_VAL_JSON   = f"{BASE_PATH}/{DATASET_NAME}/val_supervised.json"

# MAX_ROWS = None
# EPS = 1e-6

# GENDER_MAP = {"male": 0, "female": 1}
# RACE_LIST = ["white", "black", "asian", "hispanic", "other"]

# digit_or_dot = re.compile(r"^[\d\.\-]+$")

# # dataset-specific lab types
# if DATASET_NAME == "mimic":
#     LAB_EVENT_TYPES = {"labevents", "microbiologyevents"}
# elif DATASET_NAME == "eicu":
#     LAB_EVENT_TYPES = {"lab", "microlab"}
# else:
#     raise ValueError


# # =========================================================
# # PARSING
# # =========================================================

# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     return (text[:idx], text[idx:]) if idx != -1 else (text, "")


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     d, h, m = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             d = int(t.split("_")[1])
#         elif t.endswith("h"):
#             h = int(t[:-1])
#         elif t.endswith("m"):
#             m = int(t[:-1])
#     return (d - 1) * 1440 + h * 60 + m


# def clean_name(x):
#     return re.sub(r"\s+", " ", x.lower().strip())


# def parse_lab_event(rest):
#     tail = rest[1:]
#     for i, tok in enumerate(tail):
#         if digit_or_dot.match(tok):
#             return clean_name(" ".join(tail[:i])), float(tok)
#     return clean_name(" ".join(tail)), None


# def parse_other(rest):
#     return clean_name(" ".join(rest[1:]))


# def normalize_z(v, mean, std):
#     return (v - mean) / (std + EPS) if std else 0.0


# def parse_static_header(header):
#     parts = [p.strip() for p in header.lower().split("|")]
#     age, gender, race = None, None, None

#     for p in parts:
#         if p.startswith("age"):
#             try: age = float(p.split()[1])
#             except: pass
#         elif p.startswith("gender"):
#             gender = p.split()[1]
#         elif p.startswith("race"):
#             race = p.split()[1]

#     return {
#         "age_raw": age,
#         "gender_id": GENDER_MAP.get(gender, -1),
#         "race_id": RACE_LIST.index(race) if race in RACE_LIST else 4
#     }


# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     age_values = []

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         tokens = ds[i]["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens
#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         if static["age_raw"] is not None:
#             age_values.append(static["age_raw"])

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest: continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 name, val = parse_lab_event(rest)
#             else:
#                 name, val = parse_other(rest), None

#             if not name: continue

#             key = (etype, name)
#             counts[key] += 1

#             if val is not None:
#                 value_stats[key].append(val)

#     # age stats
#     age_mean = sum(age_values)/len(age_values)
#     age_std = math.sqrt(sum((v-age_mean)**2 for v in age_values)/len(age_values))

#     entries = []

#     for (etype, name), count in counts.items():
#         vals = value_stats.get((etype, name), [])

#         # 🔥 DROP bad lab events
#         if etype in LAB_EVENT_TYPES and len(vals) < 5:
#             continue

#         if len(vals) >= 5:
#             mean = sum(vals)/len(vals)
#             std = math.sqrt(sum((v-mean)**2 for v in vals)/len(vals))
#         else:
#             mean, std = None, None

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "count": count,
#             "mean": mean,
#             "std": std
#         })

#     entries.sort(key=lambda x: x["event_type"])

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e

#     return code_map, age_mean, age_std, len(age_values)


# # =========================================================
# # STATIC CODES
# # =========================================================

# def add_static_codes(code_map, age_mean, age_std, age_count):
#     nid = len(code_map)

#     code_map[("static","age")] = {
#         "code_id": nid, "mean": age_mean, "std": age_std, "count": age_count
#     }; nid+=1

#     code_map[("static","gender_MALE")] = {"code_id": nid}; nid+=1
#     code_map[("static","gender_FEMALE")] = {"code_id": nid}; nid+=1

#     for r in RACE_LIST:
#         code_map[("static",f"race_{r}")] = {"code_id": nid}; nid+=1

#     return code_map


# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     out = []

#     n = len(ds) if MAX_ROWS is None else min(len(ds), MAX_ROWS)

#     for i in range(n):
#         tokens = ds[i]["tokens"]
#         tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens

#         text = tokenizer.decode(tokens)

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         parsed = [parse_event_text(e) for e in decode_body_to_events(body)]
#         if not parsed: continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
#         t_delta = [0]+[t_abs[i]-t_abs[i-1] for i in range(1,len(t_abs))]
#         t_log = [math.log(x+EPS) for x in t_delta]

#         codes, vals, times = [], [], []

#         # -------- AGE (z-score)
#         if static["age_raw"] is not None:
#             entry = code_map[("static","age")]
#             codes.append(entry["code_id"])
#             vals.append(normalize_z(static["age_raw"], entry["mean"], entry["std"]))
#             times.append(0.0)

#         # -------- GENDER
#         if static["gender_id"] == 0:
#             codes.append(code_map[("static","gender_MALE")]["code_id"])
#             vals.append(0.0); times.append(0.0)
#         elif static["gender_id"] == 1:
#             codes.append(code_map[("static","gender_FEMALE")]["code_id"])
#             vals.append(0.0); times.append(0.0)

#         # -------- RACE
#         race = RACE_LIST[static["race_id"]]
#         codes.append(code_map[("static",f"race_{race}")]["code_id"])
#         vals.append(0.0); times.append(0.0)

#         # -------- EVENTS
#         for ev, t in zip(parsed, t_log):
#             rest = ev["rest_tokens"]
#             if not rest: continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 name, raw = parse_lab_event(rest)
#             else:
#                 name, raw = parse_other(rest), None

#             key = (etype, name)
#             if key not in code_map: continue

#             entry = code_map[key]
#             cid = entry["code_id"]

#             val = normalize_z(raw, entry["mean"], entry["std"]) if raw and entry["mean"] else 0.0

#             if etype in LAB_EVENT_TYPES and raw is not None and len(codes)>0:
#                 out.append({
#                     "events": {"codes": codes.copy(), "values": vals.copy(), "times": times.copy()},
#                     "target": {"code": cid, "value": val, "time": t}
#                 })

#             codes.append(cid); vals.append(val); times.append(t)

#     print(f"{label}: {len(out)} samples")
#     return out


# # =========================================================
# # MAIN
# # =========================================================
# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg):
#     #tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
#     tok = get_tokenizer(cfg)
#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     code_map, age_mean, age_std, age_count = pass1_compute_stats(train_ds, tok)
#     code_map = add_static_codes(code_map, age_mean, age_std, age_count)

#     stats = [
#         {
#             "event_type": et,
#             "code_name": nm,
#             "code_id": e["code_id"],
#             "mean": e.get("mean"),
#             "std": e.get("std"),
#             "count": e.get("count"),
#         }
#         for (et,nm), e in code_map.items()
#     ]

#     stats.sort(key=lambda x:(x["event_type"],x["code_id"]))

#     with open(OUTPUT_STATS_PATH,"w") as f:
#         json.dump(stats,f,indent=2)

#     train = process_dataset(train_ds, tok, code_map, "train")
#     val   = process_dataset(val_ds, tok, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON,"w") as f:
#         json.dump(train,f)

#     with open(OUTPUT_VAL_JSON,"w") as f:
#         json.dump(val,f)

#     print("DONE")


# if __name__=="__main__":
#     main()

# import json
# import re
# import argparse


# def parse_code_name(code_name):
#     unit_match = re.search(r"\((.*?)\)", code_name)
#     unit = unit_match.group(1).strip() if unit_match else ""

#     name = re.sub(r"\(.*?\)", "", code_name).strip()
#     name = re.sub(r"\s+", " ", name)

#     return name, unit


# def main(args):
#     with open(args.stats_path, "r") as f:
#         stats = json.load(f)

#     print("\n========== LAB EVENTS ONLY ==========\n")

#     lab_stats = [e for e in stats if e.get("event_type") == "lab"]

#     for entry in lab_stats:
#         code_id = entry["code_id"]
#         code_name = entry["code_name"]

#         name, unit = parse_code_name(code_name)

#         mean = entry["mean"]
#         std = entry["std"]
#         count = entry.get("count", 0)

#         print(f"ID: {code_id}")
#         print(f"Name: {name}")
#         print(f"Unit: {unit if unit else 'MISSING'}")
#         print(f"Mean: {mean if mean is not None else 'MISSING'}")
#         print(f"Std: {std if std is not None else 'MISSING'}")
#         print(f"Count: {count}")
#         print("-" * 40)

#     # ======================================
#     # SUMMARY
#     # ======================================

#     print("\n========== LAB SUMMARY ==========\n")

#     total = len(lab_stats)
#     missing_units = sum(1 for e in lab_stats if "(" not in e["code_name"])
#     missing_mean = sum(1 for e in lab_stats if e["mean"] is None)
#     missing_std = sum(1 for e in lab_stats if e["std"] is None)

#     print(f"Total lab codes: {total}")
#     print(f"Missing units: {missing_units}")
#     print(f"Missing mean: {missing_mean}")
#     print(f"Missing std: {missing_std}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--stats_path", type=str, required=True)
#     args = parser.parse_args()

#     main(args)


# import json
# import math
# import re
# from collections import defaultdict
# import hydra

# from datasets import load_from_disk
# from core.utils.helpers import get_tokenizer
# from transformers import AutoTokenizer
# # =========================================================
# # CONFIG
# # =========================================================

# DATASET_NAME = "eicu"

# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"

# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/eicu/event_code_stats_debug2.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/eicu/train_supervised_debug2.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/eicu/val_supervised_debug2.json"
# TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
# MAX_ROWS = None
# EPS = 1e-6

# digit_or_dot = re.compile(r"^[\d\.\-]+$")

# LAB_EVENT_TYPES = {"lab", "microlab"}

# GENDER_MAP = {"male": 0, "female": 1}
# RACE_LIST = ["white", "black", "asian", "hispanic", "other"]

# # =========================================================
# # LAB MAP (STRICT)
# # =========================================================

# LAB_MAP = {
#     "bedside glucose": ("bedside glucose", "mg/dL"),
#     "potassium": ("potassium", "mmol/L"),
#     "sodium": ("sodium", "mmol/L"),
#     "glucose": ("glucose", "mg/dL"),
#     "hgb": ("hgb", "g/dL"),
#     "chloride": ("chloride", "mmol/L"),
#     "creatinine": ("creatinine", "mg/dL"),
#     "hct": ("hct", "%"),
#     "bun": ("bun", "mg/dL"),
#     "calcium": ("calcium", "mg/dL"),
#     "bicarbonate": ("bicarbonate", "mmol/L"),
#     "platelets x 1000": ("platelets x 1000", "K/mcL"),
#     "wbc x 1000": ("wbc x 1000", "K/mcL"),
#     "rbc": ("rbc", "M/mcL"),
#     "mcv": ("mcv", "fL"),
#     "mchc": ("mchc", "g/dL"),
#     "mch": ("mch", "pg"),
#     "rdw": ("rdw", "%"),
#     "anion gap": ("anion gap", ""),  # no unit
#     "magnesium": ("magnesium", "mg/dL"),
#     "mpv": ("mpv", "fL"),
#     "pao2": ("pao2", "mm Hg"),
#     "paco2": ("paco2", "mm Hg"),
#     "ph": ("ph", ""),  # no unit
#     "monos": ("monos", "%"),
#     "lymphs": ("lymphs", "%"),
#     "hco3": ("hco3", "mmol/L"),
#     "phosphate": ("phosphate", "mg/dL"),
#     "polys": ("polys", "%"),
#     "fio2": ("fio2", "%"),
#     "albumin": ("albumin", "g/dL"),
#     "base excess": ("base excess", "mEq/L"),
#     "o2 sat": ("o2 sat", "%"),
#     "ast": ("ast", "Units/L"),
#     "total protein": ("total protein", "g/dL"),
#     "alt": ("alt", "Units/L"),
#     "alkaline phos": ("alkaline phos", "Units/L"),
#     "total bilirubin": ("total bilirubin", "mg/dL"),
#     "pt - inr": ("pt - inr", "ratio"),
#     "eos": ("eos", "%"),
#     "basos": ("basos", "%"),
# }

# # =========================================================
# # HELPERS
# # =========================================================

# def normalize_name(name):
#     name = name.lower()

#     # 🔥 add synonym fixes
#     name = name.replace("lymphocytes", "lymphs")
#     name = name.replace("alkaline phosphatase", "alkaline phos")
#     name = name.replace("phosphorus", "phosphate")
#     name = name.replace("pt inr", "pt - inr")
#     name = name.replace("inr", "pt - inr")

#     name = re.sub(r"\(.*?\)", "", name)
#     name = re.sub(r"[^\w\s]", " ", name)
#     name = re.sub(r"\s+", " ", name).strip()

#     return name


# def match_lab(name):
#     name = normalize_name(name)
#     tokens = set(name.split())

#     best_match = None
#     best_score = 0

#     for k in LAB_MAP:
#         k_norm = normalize_name(k)
#         k_tokens = set(k_norm.split())

#         overlap = len(tokens & k_tokens)

#         # require at least 1 meaningful token overlap
#         if overlap == 0:
#             continue

#         # prefer stronger matches
#         score = overlap / len(k_tokens)

#         if score > best_score:
#             best_score = score
#             best_match = k

#     # threshold to avoid bad matches
#     if best_match and best_score >= 0.5:
#         return LAB_MAP[best_match]
#     return None, None


# def parse_lab_event(rest):
#     tokens = rest[1:]

#     val_idx = None
#     for i in reversed(range(len(tokens))):
#         if digit_or_dot.match(tokens[i]):
#             val_idx = i
#             break

#     if val_idx is None:
#         return " ".join(tokens), None

#     name_tokens = tokens[:val_idx]
#     val_token = tokens[val_idx]

#     # 🔥 FIX: avoid "1000" bug
#     if val_token in {"1000", "100"} and "x" in name_tokens:
#         return " ".join(tokens), None

#     try:
#         value = float(val_token)
#     except:
#         value = None

#     name = " ".join(name_tokens)
#     return name, value


# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     return (text[:idx], text[idx:]) if idx != -1 else (text, "")


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     d, h, m = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             d = int(t.split("_")[1])
#         elif t.endswith("h"):
#             h = int(t[:-1])
#         elif t.endswith("m"):
#             m = int(t[:-1])
#     return (d - 1) * 1440 + h * 60 + m


# def parse_static_header(header):
#     parts = header.lower().split("|")
#     age, gender, race = None, None, None

#     for p in parts:
#         if "age" in p:
#             try: age = float(p.split()[1])
#             except: pass
#         elif "gender" in p:
#             gender = p.split()[1]
#         elif "race" in p:
#             race = p.split()[1]

#     return {
#         "age_raw": age,
#         "gender_id": GENDER_MAP.get(gender, -1),
#         "race_id": RACE_LIST.index(race) if race in RACE_LIST else 4
#     }


# def normalize_z(v, mean, std):
#     return (v - mean) / (std + EPS) if std else 0.0


# # =========================================================
# # PASS 1
# # =========================================================
# unknown_labs = defaultdict(int)

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     age_values = []

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         if static["age_raw"] is not None:
#             age_values.append(static["age_raw"])

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, val = parse_lab_event(rest)

#                 canon_name, unit = match_lab(raw_name)
#                 if canon_name is None:
#                     unknown_labs[normalize_name(raw_name)] += 1
#                     continue

#                 name = canon_name
#             else:
#                 continue

#             key = (etype, name)
#             counts[key] += 1

#             if val is not None:
#                 value_stats[key].append(val)

#     entries = []

#     for (etype, name), count in counts.items():
#         vals = value_stats.get((etype, name), [])

#         if len(vals) < 5:
#             continue

#         mean = sum(vals)/len(vals)
#         std = math.sqrt(sum((v-mean)**2 for v in vals)/len(vals))

#         unit = LAB_MAP[name][1]

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "unit": unit,
#             "count": count,
#             "mean": mean,
#             "std": std
#         })

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e

#     return code_map


# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     out = []

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])

#         header, body = extract_header_and_body(text)
#         static = parse_static_header(header)

#         parsed = [parse_event_text(e) for e in decode_body_to_events(body)]
#         if not parsed:
#             continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
#         t_log = [math.log(x+EPS) for x in t_abs]

#         codes, vals, times = [], [], []

#         for ev, t in zip(parsed, t_log):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, raw = parse_lab_event(rest)

#                 canon_name, unit = match_lab(raw_name)
#                 if canon_name is None:
#                     continue

#                 key = (etype, canon_name)
#                 if key not in code_map:
#                     continue

#                 entry = code_map[key]

#                 val = normalize_z(raw, entry["mean"], entry["std"])

#                 out.append({
#                     "events": {
#                         "codes": codes.copy(),
#                         "values": vals.copy(),
#                         "times": times.copy()
#                     },
#                     "target": {
#                         "code": entry["code_id"],
#                         "value": val,
#                         "time": t
#                     }
#                 })

#                 codes.append(entry["code_id"])
#                 vals.append(val)
#                 times.append(t)

#     print(f"{label}: {len(out)} samples")
#     return out


# # =========================================================
# # MAIN
# # =========================================================

# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg):
#     #tok = get_tokenizer(cfg)
#     tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     #code_map = pass1_compute_stats(train_ds, tok)

#     #stats = list(code_map.values())
    
#     print("\n========== PASS 1 SUMMARY ==========")

#     # total labs (after filtering)
#     # num_labs = len([k for k in code_map if k[0] in LAB_EVENT_TYPES])
#     # print(f"Number of lab types: {num_labs}")

#     # # optional: list them
#     # print("\nLab names:")
#     # for (etype, name), entry in code_map.items():
#     #     if etype in LAB_EVENT_TYPES:
#     #         print(f"- {name} ({entry['unit']})")

#     # with open(OUTPUT_STATS_PATH, "w") as f:
#     #     json.dump(stats, f, indent=2)

#     # train = process_dataset(train_ds, tok, code_map, "train")
#     # val   = process_dataset(val_ds, tok, code_map, "val")

#     # with open(OUTPUT_TRAIN_JSON, "w") as f:
#     #     json.dump(train, f)

#     # with open(OUTPUT_VAL_JSON, "w") as f:
#     #     json.dump(val, f)
#     # ======================================
# #    SAVE UNKNOWN LABS TO TXT
# # ======================================

#     unknown_path = "/ssd-shared/julian_data/eicu/unknown_labs.txt"

#     #sorted_unknown = sorted(unknown_labs.items(), key=lambda x: -x[1])

#     # with open(unknown_path, "w") as f:
#     #     for name, count in sorted_unknown:
#     #         f.write(f"{name} ({count})\n")

#     print(f"\nSaved unknown labs → {unknown_path}")
#     print(f"Total unknown lab types: {len(sorted_unknown)}")
#     print("DONE")


# if __name__ == "__main__":
#     main()


# import json
# import math
# import re
# from collections import defaultdict
# import hydra

# from datasets import load_from_disk
# from core.utils.helpers import get_tokenizer
# from transformers import AutoTokenizer
# # =========================================================
# # CONFIG
# # =========================================================

# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"
# TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/eicu/event_code_stats.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/eicu/train_supervised.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/eicu/val_supervised.json"
# IGNORED_LABS_PATH = "/ssd-shared/julian_data/eicu/unknown_labs.txt"

# EPS = 1e-6
# digit_or_dot = re.compile(r"^[\d\.\-]+$")

# LAB_EVENT_TYPES = {"lab", "microlab"}

# # =========================================================
# # LAB MAP (41 labs)
# # =========================================================

# LAB_MAP = {
#     "bedside glucose": ("bedside glucose", "mg/dL"),
#     "potassium": ("potassium", "mmol/L"),
#     "sodium": ("sodium", "mmol/L"),
#     "glucose": ("glucose", "mg/dL"),
#     "hgb": ("hgb", "g/dL"),
#     "chloride": ("chloride", "mmol/L"),
#     "creatinine": ("creatinine", "mg/dL"),
#     "hct": ("hct", "%"),
#     "bun": ("bun", "mg/dL"),
#     "calcium": ("calcium", "mg/dL"),
#     "bicarbonate": ("bicarbonate", "mmol/L"),
#     "platelets x 1000": ("platelets x 1000", "K/mcL"),
#     "wbc x 1000": ("wbc x 1000", "K/mcL"),
#     "rbc": ("rbc", "M/mcL"),
#     "mcv": ("mcv", "fL"),
#     "mchc": ("mchc", "g/dL"),
#     "mch": ("mch", "pg"),
#     "rdw": ("rdw", "%"),
#     "anion gap": ("anion gap", ""),
#     "magnesium": ("magnesium", "mg/dL"),
#     "mpv": ("mpv", "fL"),
#     "pao2": ("pao2", "mm Hg"),
#     "paco2": ("paco2", "mm Hg"),
#     "ph": ("ph", ""),
#     "monos": ("monos", "%"),
#     "lymphocytes": ("lymphocytes", "%"),
#     "hco3": ("hco3", "mmol/L"),
#     "phosphate": ("phosphate", "mg/dL"),
#     "polys": ("polys", "%"),
#     "fio2": ("fio2", "%"),
#     "albumin": ("albumin", "g/dL"),
#     "base excess": ("base excess", "mEq/L"),
#     "o2 sat": ("o2 sat", "%"),
#     "ast": ("ast", "Units/L"),
#     "total protein": ("total protein", "g/dL"),
#     "alt": ("alt", "Units/L"),
#     "alkaline phos": ("alkaline phos", "Units/L"),
#     "total bilirubin": ("total bilirubin", "mg/dL"),
#     "pt - inr": ("pt - inr", "ratio"),
#     "eos": ("eos", "%"),
#     "basos": ("basos", "%"),
# }

# # =========================================================
# # NORMALIZATION
# # =========================================================

# def normalize_name(name):
#     name = name.lower()

#     name = name.replace("lymphocytes", "lymphs")
#     name = name.replace("alkaline phosphatase", "alkaline phos")
#     name = name.replace("phosphorus", "phosphate")
#     name = name.replace("pt inr", "pt - inr")

#     name = re.sub(r"\(.*?\)", "", name)
#     name = re.sub(r"[^\w\s]", " ", name)
#     name = re.sub(r"\s+", " ", name).strip()

#     return name


# def match_lab(name):
#     name = normalize_name(name)
#     tokens = set(name.split())

#     best_match = None
#     best_score = 0

#     for k in LAB_MAP:
#         k_tokens = set(normalize_name(k).split())

#         overlap = len(tokens & k_tokens)
#         if overlap == 0:
#             continue

#         score = overlap / len(k_tokens)

#         if score > best_score:
#             best_score = score
#             best_match = k

#     if best_match and best_score >= 0.5:
#         return LAB_MAP[best_match]

#     return None, None

# # =========================================================
# # PARSING
# # =========================================================

# def parse_lab_event(rest):
#     tokens = rest[1:]

#     val_idx = None
#     for i in reversed(range(len(tokens))):
#         if digit_or_dot.match(tokens[i]):
#             val_idx = i
#             break

#     if val_idx is None:
#         return " ".join(tokens), None

#     name_tokens = tokens[:val_idx]
#     val_token = tokens[val_idx]

#     if val_token in {"1000", "100"} and "x" in name_tokens:
#         return " ".join(tokens), None

#     try:
#         value = float(val_token)
#     except:
#         value = None

#     return " ".join(name_tokens), value


# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     return (text[:idx], text[idx:]) if idx != -1 else (text, "")


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     d, h, m = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             d = int(t.split("_")[1])
#         elif t.endswith("h"):
#             h = int(t[:-1])
#         elif t.endswith("m"):
#             m = int(t[:-1])
#     return (d - 1) * 1440 + h * 60 + m


# def parse_other(rest):
#     return normalize_name(" ".join(rest[1:]))

# def normalize_z(v, mean, std):
#     return (v - mean) / (std + EPS) if std else 0.0

# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     unknown_labs = defaultdict(int)

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])
#         _, body = extract_header_and_body(text)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, val = parse_lab_event(rest)
#                 canon_name, unit = match_lab(raw_name)

#                 if canon_name is None:
#                     unknown_labs[normalize_name(raw_name)] += 1
#                     continue

#                 key = (etype, canon_name)
#                 counts[key] += 1

#                 if val is not None:
#                     value_stats[key].append(val)

#             else:
#                 name = parse_other(rest)
#                 key = (etype, name)
#                 counts[key] += 1

#     entries = []

#     for (etype, name), count in counts.items():

#         if etype in LAB_EVENT_TYPES:
#             vals = value_stats.get((etype, name), [])
            
#             if len(vals) < 5:
#                 continue

#             mean = sum(vals)/len(vals)
#             std = math.sqrt(sum((v-mean)**2 for v in vals)/len(vals))
#             unit = LAB_MAP[name][1]

#         else:
#             mean, std, unit = None, None, None

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "unit": unit,
#             "count": count,
#             "mean": mean,
#             "std": std
#         })

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e

#     # DEBUG
#     num_labs = len([k for k in code_map if k[0] in LAB_EVENT_TYPES])
#     print("\n========== PASS 1 SUMMARY ==========")
#     print(f"Number of lab types: {num_labs}")

#     # save unknown labs
#     with open(IGNORED_LABS_PATH, "w") as f:
#         for name, count in sorted(unknown_labs.items(), key=lambda x: -x[1]):
#             f.write(f"{name} ({count})\n")

#     return code_map

# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     out = []

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])
#         _, body = extract_header_and_body(text)

#         parsed = [parse_event_text(e) for e in decode_body_to_events(body)]
#         if not parsed:
#             continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]

#         codes, vals, times = [], [], []

#         for ev, t in zip(parsed, t_abs):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, raw = parse_lab_event(rest)
#                 canon_name, _ = match_lab(raw_name)

#                 if canon_name is None:
#                     continue

#                 key = (etype, canon_name)
#                 if key not in code_map:
#                     continue

#                 entry = code_map[key]

#                 if raw is None:
#                     continue
                    
#                 val = normalize_z(raw, entry["mean"], entry["std"])

#                 if len(codes) > 0:
#                     out.append({
#                         "events": {
#                             "codes": codes.copy(),
#                             "values": vals.copy(),
#                             "times": times.copy()
#                         },
#                         "target": {
#                             "code": entry["code_id"],
#                             "value": val,
#                             "time": t
#                         }
#                     })

#                 codes.append(entry["code_id"])
#                 vals.append(val)
#                 times.append(t)

#             else:
#                 name = parse_other(rest)
#                 key = (etype, name)

#                 if key not in code_map:
#                     continue

#                 entry = code_map[key]

#                 codes.append(entry["code_id"])
#                 vals.append(0.0)
#                 times.append(t)

#     print(f"{label}: {len(out)} samples")
#     return out

# # =========================================================
# # MAIN
# # =========================================================

# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg):
#     #tok = get_tokenizer(cfg)
#     tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)
    
#     code_map = pass1_compute_stats(train_ds, tok)

#     stats = list(code_map.values())

#     with open(OUTPUT_STATS_PATH, "w") as f:
#         json.dump(stats, f, indent=2)

#     train = process_dataset(train_ds, tok, code_map, "train")
#     val   = process_dataset(val_ds, tok, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val, f)

#     print("\nDONE")

# if __name__ == "__main__":
#     main()


# import json
# import math
# import re
# from collections import defaultdict
# import hydra

# from datasets import load_from_disk
# from core.utils.helpers import get_tokenizer

# # =========================================================
# # CONFIG
# # =========================================================

# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/valid_dataset_4096"

# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/mimic/event_code_stats_debug.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/mimic/train_supervised_debug.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/mimic/val_supervised_debug.json"
# UNKNOWN_LABS_PATH = "/ssd-shared/julian_data/mimic/unknown_labs.txt"

# EPS = 1e-6
# digit_or_dot = re.compile(r"^[\d\.\-]+$")

# LAB_EVENT_TYPES = {"labevents"}

# # =========================================================
# # LAB MAP (MIMIC)
# # =========================================================

# LAB_MAP = {
#     "glucose": ("glucose", "mg/dL"),
#     "sodium": ("sodium", "mEq/L"),
#     "potassium": ("potassium", "mEq/L"),
#     "ph": ("ph", "units"),
#     "chloride": ("chloride", "mEq/L"),
#     "hemoglobin": ("hemoglobin", "g/dL"),
#     "bicarbonate": ("bicarbonate", "mEq/L"),
#     "hematocrit": ("hematocrit", "%"),
#     "anion gap": ("anion gap", "mEq/L"),
#     "urea nitrogen": ("urea nitrogen", "mg/dL"),
#     "creatinine": ("creatinine", "mg/dL"),
#     "magnesium": ("magnesium", "mg/dL"),
#     "phosphate": ("phosphate", "mg/dL"),
#     "calcium total": ("calcium total", "mg/dL"),
#     "platelet count": ("platelet count", "K/uL"),
#     "po2": ("po2", "mm Hg"),
#     "base excess": ("base excess", "mEq/L"),
#     "pco2": ("pco2", "mm Hg"),
#     "calculated total co2": ("calculated total co2", "mEq/L"),
#     "white blood cells": ("white blood cells", "K/uL"),
#     "red blood cells": ("red blood cells", "m/uL"),
#     "mch": ("mch", "pg"),
#     "rdw": ("rdw", "%"),
#     "mchc": ("mchc", "g/dL"),
#     "mcv": ("mcv", "fL"),
#     "ptt": ("ptt", "sec"),
#     "inr pt": ("inr pt", "ratio"),
#     "pt": ("pt", "sec"),
#     "l": ("l", "U"),
#     "lactate": ("lactate", "mmol/L"),
#     "h": ("h", "U"),
#     "rdw sd": ("rdw sd", "fL"),
#     "free calcium": ("free calcium", "mmol/L"),
#     "i": ("i", "U"),
#     "oxygen saturation": ("oxygen saturation", "%"),
#     "potassium whole blood": ("potassium whole blood", "mEq/L"),
#     "ast": ("ast", "IU/L"),
#     "alkaline phosphatase": ("alkaline phosphatase", "IU/L"),
#     "alt": ("alt", "IU/L"),
#     "bilirubin total": ("bilirubin total", "mg/dL"),
#     "temperature": ("temperature", "°C"),
#     "ld": ("ld", "IU/L"),
#     "albumin": ("albumin", "g/dL"),
#     "lymphocytes": ("lymphocytes", "%"),
# }
# # =========================================================
# # NORMALIZATION
# # =========================================================

# def normalize_name(name):
#     name = name.lower()

#     # EXACT conversions only
#     name = name.replace("calcium, total", "calcium total")
#     name = name.replace("bilirubin, total", "bilirubin total")
#     name = name.replace("inr ( pt )", "inr pt")
#     name = name.replace("rdw - sd", "rdw sd")
#     name = name.replace("potassium, whole blood", "potassium whole blood")

#     name = name.replace("asparate aminotransferase", "ast")
#     name = name.replace("alanine aminotransferase", "alt")
#     name = name.replace("lactate dehydrogenase", "ld")

#     name = re.sub(r"\(.*?\)", "", name)
#     name = re.sub(r"[^\w\s]", " ", name)
#     name = re.sub(r"\s+", " ", name).strip()

#     return name


# def match_lab(name):
#     name = normalize_name(name)

#     if name is None:
#         return None, None

#     for k in LAB_MAP:
#         if k in name:
#             return LAB_MAP[k]

#     return None, None

# # =========================================================
# # PARSING
# # =========================================================

# def parse_lab_event(rest):
#     tokens = rest[1:]

#     val_idx = None
#     for i in reversed(range(len(tokens))):
#         if digit_or_dot.match(tokens[i]):
#             val_idx = i
#             break

#     if val_idx is None:
#         return " ".join(tokens), None

#     name_tokens = tokens[:val_idx]
#     val_token = tokens[val_idx]

#     try:
#         value = float(val_token)
#     except:
#         value = None

#     return " ".join(name_tokens), value


# def extract_header_and_body(text):
#     idx = text.find("[DAY_")
#     return (text[:idx], text[idx:]) if idx != -1 else (text, "")


# def decode_body_to_events(body):
#     return [e.strip() for e in body.split("|endofevent|") if e.strip()]


# def parse_event_text(event_text):
#     parts = event_text.split()
#     time_tokens, rest = [], []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])
#         else:
#             rest.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest}


# def time_tokens_to_minutes(tokens):
#     d, h, m = 1, 0, 0
#     for t in tokens:
#         if t.startswith("DAY_"):
#             d = int(t.split("_")[1])
#         elif t.endswith("h"):
#             h = int(t[:-1])
#         elif t.endswith("m"):
#             m = int(t[:-1])
#     return (d - 1) * 1440 + h * 60 + m


# def parse_other(rest):
#     return normalize_name(" ".join(rest[1:]))


# def normalize_z(v, mean, std):
#     return (v - mean) / (std + EPS) if std else 0.0

# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     unknown_labs = defaultdict(int)

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])
#         _, body = extract_header_and_body(text)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, val = parse_lab_event(rest)
#                 canon_name, unit = match_lab(raw_name)

#                 if canon_name is None:
#                     unknown_labs[normalize_name(raw_name)] += 1
#                     continue

#                 key = (etype, canon_name)
#                 counts[key] += 1

#                 if val is not None:
#                     value_stats[key].append(val)

#             else:
#                 name = parse_other(rest)
#                 key = (etype, name)
#                 counts[key] += 1

#     entries = []

#     for (etype, name), count in counts.items():

#         if etype in LAB_EVENT_TYPES:
#             vals = value_stats.get((etype, name), [])

#             if len(vals) < 5:
#                 continue

#             mean = sum(vals)/len(vals)
#             std = math.sqrt(sum((v-mean)**2 for v in vals)/len(vals))
#             unit = LAB_MAP[name][1]

#         else:
#             mean, std, unit = None, None, None

#         entries.append({
#             "event_type": etype,
#             "code_name": name,
#             "unit": unit,
#             "count": count,
#             "mean": mean,
#             "std": std
#         })

#     code_map = {}
#     for i, e in enumerate(entries):
#         e["code_id"] = i
#         code_map[(e["event_type"], e["code_name"])] = e

#     print("\n========== PASS 1 SUMMARY ==========")
#     print(f"Number of lab types: {len([k for k in code_map if k[0] in LAB_EVENT_TYPES])}")

#     with open(UNKNOWN_LABS_PATH, "w") as f:
#         for name, count in sorted(unknown_labs.items(), key=lambda x: -x[1]):
#             f.write(f"{name} ({count})\n")

#     return code_map

# # =========================================================
# # PASS 2
# # =========================================================

# def process_dataset(ds, tokenizer, code_map, label=""):
#     out = []

#     for i in range(len(ds)):
#         text = tokenizer.decode(ds[i]["tokens"])
#         _, body = extract_header_and_body(text)

#         parsed = [parse_event_text(e) for e in decode_body_to_events(body)]
#         if not parsed:
#             continue

#         t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]

#         codes, vals, times = [], [], []

#         for ev, t in zip(parsed, t_abs):
#             rest = ev["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 raw_name, raw = parse_lab_event(rest)
#                 canon_name, _ = match_lab(raw_name)

#                 if canon_name is None:
#                     continue

#                 key = (etype, canon_name)
#                 if key not in code_map:
#                     continue

#                 entry = code_map[key]
#                 val = normalize_z(raw, entry["mean"], entry["std"])

#                 if len(codes) > 0:
#                     out.append({
#                         "events": {
#                             "codes": codes.copy(),
#                             "values": vals.copy(),
#                             "times": times.copy()
#                         },
#                         "target": {
#                             "code": entry["code_id"],
#                             "value": val,
#                             "time": t
#                         }
#                     })

#                 codes.append(entry["code_id"])
#                 vals.append(val)
#                 times.append(t)

#             else:
#                 name = parse_other(rest)
#                 key = (etype, name)

#                 if key not in code_map:
#                     continue

#                 entry = code_map[key]

#                 codes.append(entry["code_id"])
#                 vals.append(0.0)
#                 times.append(t)

#     print(f"{label}: {len(out)} samples")
#     return out

# # =========================================================
# # MAIN
# # =========================================================

# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg):
#     tok = get_tokenizer(cfg)

#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     code_map = pass1_compute_stats(train_ds, tok)

#     with open(OUTPUT_STATS_PATH, "w") as f:
#         json.dump(list(code_map.values()), f, indent=2)

#     train = process_dataset(train_ds, tok, code_map, "train")
#     val   = process_dataset(val_ds, tok, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val, f)

#     print("\nDONE")

# if __name__ == "__main__":
#     main()

from datasets import load_from_disk
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/ssd-shared/julian_data/mimic/tokenizer_with_ts")

dataset = load_from_disk("/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/test_prompt_dataset_4096")

for i, sample in enumerate(dataset):
    decoded = tokenizer.decode(sample['lab_tokens'])
    if 'pco2' in decoded.lower():
        idx = decoded.lower().find('pco2')
        print(f"Sample {i}")
        print(sample['lab_value'])
        print(decoded[max(0, idx-200):idx+300])
        print("-" * 60)