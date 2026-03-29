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

#     tokenizer = AutoTokenizer.from_pretrained(
#         "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
#     )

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
#     path = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_prompt_dataset_4096"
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
# from pathlib import Path
# from typing import List, Dict, Any, Optional, Tuple

# from datasets import load_from_disk
# from transformers import AutoTokenizer

# # ---------------- CONFIG ----------------
# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"

# TOKENIZER_PATH    = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
# AGE_STATS_PATH    = "/ssd-shared/julian_data/eicu/age_stats.json"
# CODE_STATS_PATH   = "/ssd-shared/julian_data/eicu/event_code_stats.json"

# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/eicu/train_triplet_timeseries_prev.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/eicu/val_triplet_timeseries_prev.json"

# MAX_ROWS_TRAIN = None  # set small for debugging; None for full
# MAX_ROWS_VAL   = None
# EPS = 1e-6

# # TIME_MODE:
# #   "first" -> log minutes since first event
# #   "prev"  -> log minutes since previous event
# TIME_MODE = "prev"
# # ----------------------------------------


# # ---------- Static header parsing ----------

# GENDER_MAP = {"male": 0, "female": 1}
# RACE_MAP = {
#     "white": 0,
#     "black": 1,
#     "asian": 2,
#     "hispanic": 3,
#     "other": 4,
# }


# def extract_header_and_body(text: str) -> tuple[str, str]:
#     idx = text.find("[DAY_")
#     if idx == -1:
#         return text.strip(), ""
#     return text[:idx].strip(), text[idx:].strip()


# def parse_static_header(header: str, age_min: float, age_max: float) -> Dict[str, Any]:
#     header_lower = header.lower()
#     parts = [p.strip() for p in header_lower.split("|")]

#     age_raw = None
#     gender = None
#     race = None

#     for p in parts:
#         if p.startswith("age"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 try:
#                     age_raw = float(toks[1])
#                 except ValueError:
#                     age_raw = None
#         elif p.startswith("gender"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 gender = toks[1]
#         elif p.startswith("race"):
#             toks = p.split()
#             if len(toks) >= 2:
#                 race = toks[1]

#     age_norm = None
#     if age_raw is not None:
#         denom = (age_max - age_min + 1e-8)
#         age_norm = (age_raw - age_min) / denom

#     gender_id = GENDER_MAP.get(gender, -1) if gender is not None else -1
#     race_id = RACE_MAP.get(race, RACE_MAP["other"]) if race is not None else -1

#     return {
#         "age_raw": age_raw,
#         "age_norm": age_norm,
#         "gender": gender,
#         "gender_id": gender_id,
#         "race": race,
#         "race_id": race_id,
#     }


# # ---------- Event and time parsing ----------

# def decode_body_to_events(body_text: str) -> List[str]:
#     raw_events = body_text.split("|endofevent|")
#     return [e.strip() for e in raw_events if e.strip()]


# def parse_event_text(event_text: str) -> Dict[str, Any]:
#     parts = event_text.split()
#     time_tokens = []
#     rest_tokens = []
#     for p in parts:
#         if p.startswith("[") and p.endswith("]"):
#             time_tokens.append(p[1:-1])  # strip brackets
#         else:
#             rest_tokens.append(p)
#     return {"time_tokens": time_tokens, "rest_tokens": rest_tokens}


# def time_tokens_to_minutes(time_tokens: List[str]) -> float:
#     day = 1
#     hour = 0
#     minute = 0
#     for tok in time_tokens:
#         if tok.startswith("DAY_"):
#             try:
#                 day = int(tok.split("_")[1])
#             except Exception:
#                 pass
#         elif tok.endswith("h"):
#             try:
#                 hour = int(tok[:-1])
#             except Exception:
#                 pass
#         elif tok.endswith("m"):
#             try:
#                 minute = int(tok[:-1])
#             except Exception:
#                 pass
#     return (day - 1) * 24 * 60 + hour * 60 + minute


# # ---------- Lab parsing (as in Pass 1) ----------

# digit_or_dot = re.compile(r"^[\d\.\-]+$")


# def normalize_unit_text(unit_tokens: List[str]) -> Optional[str]:
#     if not unit_tokens:
#         return None
#     raw = " ".join(unit_tokens).strip()
#     if not raw:
#         return None
#     raw = re.sub(r"\s*/\s*", "/", raw)
#     raw = re.sub(r"\s+", " ", raw)
#     return raw


# def parse_lab_event(rest_tokens: List[str]) -> Tuple[str, Optional[float], Optional[str]]:
#     if not rest_tokens:
#         return "", None, None

#     event_type = rest_tokens[0].lower()
#     if event_type != "lab":
#         lab_name = " ".join(rest_tokens[1:]).strip()
#         return lab_name, None, None

#     tail = rest_tokens[1:]

#     # 1) numeric case
#     first_num_idx: Optional[int] = None
#     for idx, tok in enumerate(tail):
#         if digit_or_dot.match(tok):
#             first_num_idx = idx
#             break

#     if first_num_idx is not None:
#         name_tokens = tail[:first_num_idx]
#         lab_name = " ".join(name_tokens).strip()

#         numeric_pieces = []
#         j = first_num_idx
#         while j < len(tail) and digit_or_dot.match(tail[j]):
#             numeric_pieces.append(tail[j])
#             j += 1

#         joined = "".join(numeric_pieces)
#         try:
#             value_raw = float(joined)
#         except ValueError:
#             cleaned = re.sub(r"[^\d\.\-]", "", joined)
#             try:
#                 value_raw = float(cleaned)
#             except ValueError:
#                 value_raw = None

#         unit_tokens = tail[j:]
#         unit = normalize_unit_text(unit_tokens)
#         return lab_name, value_raw, unit

#     # 2) no numeric: fallback name+unit
#     if not tail:
#         return "", None, None

#     for split_back in range(min(3, len(tail)), 0, -1):
#         name_tokens = tail[:-split_back]
#         unit_tokens = tail[-split_back:]
#         if name_tokens:
#             lab_name = " ".join(name_tokens).strip()
#             unit = normalize_unit_text(unit_tokens)
#             if lab_name and unit:
#                 return lab_name, None, unit

#     lab_name = " ".join(tail).strip()
#     return lab_name, None, None


# def parse_med_or_io_event(rest_tokens: List[str]) -> str:
#     if len(rest_tokens) <= 1:
#         return ""
#     return " ".join(rest_tokens[1:]).strip()


# # ---------- Code stats & normalization ----------

# def load_age_stats(path: str) -> tuple[float, float]:
#     with open(path) as f:
#         stats = json.load(f)
#     return stats["age_min"], stats["age_max"]


# def load_code_stats(path: str) -> Dict[str, Dict[str, Any]]:
#     with open(path) as f:
#         entries = json.load(f)
#     return {e["code_name"]: e for e in entries}


# def normalize_value_minmax(value: float, vmin: float, vmax: float) -> float:
#     if vmin is None or vmax is None or vmax <= vmin:
#         return 0.0
#     return (value - vmin) / (vmax - vmin + EPS)


# # ---------- Main per-dataset processing ----------

# def process_dataset(
#     ds,
#     tokenizer,
#     age_min: float,
#     age_max: float,
#     code_map: Dict[str, Dict[str, Any]],
#     max_rows: Optional[int] = None,
#     label: str = "",
# ) -> List[Dict[str, Any]]:
#     n_rows = len(ds)
#     if max_rows is not None:
#         n_rows = min(n_rows, max_rows)
#         ds = ds.select(range(n_rows))

#     print(f"Processing {label}: {n_rows} rows")
#     all_samples = []

#     for i in range(n_rows):
#         row = ds[i]
#         icu_id = row.get("icu_id", f"{label}_row_{i}")
#         token_ids = row["tokens"]
#         if hasattr(token_ids, "tolist"):
#             token_ids = token_ids.tolist()

#         full_text = tokenizer.decode(token_ids, skip_special_tokens=False)
#         header, body_text = extract_header_and_body(full_text)
#         static_feats = parse_static_header(header, age_min, age_max)

#         events_text = decode_body_to_events(body_text)
#         parsed_events = [parse_event_text(ev) for ev in events_text]

#         t_abs = [time_tokens_to_minutes(ev["time_tokens"]) for ev in parsed_events]
#         if not t_abs:
#             all_samples.append({
#                 "icu_id": icu_id,
#                 "static": static_feats,
#                 "events": {"codes": [], "values": [], "times": []},
#             })
#             continue

#         # time deltas depending on TIME_MODE
#         if TIME_MODE == "first":
#             t0 = t_abs[0]
#             t_delta = [t - t0 for t in t_abs]  # relative to first
#         elif TIME_MODE == "prev":
#             t_delta = [0] + [t_abs[i] - t_abs[i - 1] for i in range(1, len(t_abs))]
#         else:
#             raise ValueError(f"Unknown TIME_MODE: {TIME_MODE}")

#         t_log = [math.log(dt + EPS) for dt in t_delta]

#         codes_arr: List[int] = []
#         values_arr: List[float] = []
#         times_arr: List[float] = []

#         for ev, t_log_i in zip(parsed_events, t_log):
#             rest_tokens = ev["rest_tokens"]
#             if not rest_tokens:
#                 continue

#             event_type = rest_tokens[0].lower()
#             code_name = ""
#             raw_numeric = None

#             if event_type == "lab":
#                 lab_name, numeric_value, _unit = parse_lab_event(rest_tokens)
#                 code_name = lab_name
#                 raw_numeric = numeric_value
#             elif event_type in ("medication", "intakeoutput"):
#                 code_name = parse_med_or_io_event(rest_tokens)
#             else:
#                 event_type = "unknown"
#                 code_name = " ".join(rest_tokens[1:]).strip()

#             code_name = code_name.lower().strip()

#             code_id = -1
#             value_norm = 0.0

#             if code_name in code_map:
#                 entry = code_map[code_name]
#                 code_id = entry["code_id"]
#                 stats = entry.get("numeric_stats")
#                 if raw_numeric is not None and stats is not None:
#                     vmin = stats.get("min")
#                     vmax = stats.get("max")
#                     if vmin is not None and vmax is not None:
#                         value_norm = normalize_value_minmax(raw_numeric, vmin, vmax)

#             codes_arr.append(int(code_id))
#             values_arr.append(float(value_norm))
#             times_arr.append(float(t_log_i))

#         all_samples.append({
#             "icu_id": icu_id,
#             "static": static_feats,
#             "events": {
#                 "codes": codes_arr,
#                 "values": values_arr,
#                 "times": times_arr,
#             },
#         })

#         if (i + 1) % 1000 == 0:
#             print(f"  {label}: processed {i+1}/{n_rows} rows")

#     return all_samples


# def main():
#     print(f"Loading tokenizer from {TOKENIZER_PATH} ...")
#     tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

#     print("Loading datasets ...")
#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     print(f"Loading age stats from {AGE_STATS_PATH} ...")
#     age_min, age_max = load_age_stats(AGE_STATS_PATH)
#     print(f"  age_min={age_min}, age_max={age_max}")

#     print(f"Loading code stats from {CODE_STATS_PATH} ...")
#     code_map = load_code_stats(CODE_STATS_PATH)
#     print(f"  loaded {len(code_map)} codes")

#     print(f"TIME_MODE = {TIME_MODE}")
#     train_samples = process_dataset(
#         train_ds, tokenizer, age_min, age_max, code_map,
#         max_rows=MAX_ROWS_TRAIN, label="train",
#     )
#     val_samples = process_dataset(
#         val_ds, tokenizer, age_min, age_max, code_map,
#         max_rows=MAX_ROWS_VAL, label="val",
#     )

#     Path(OUTPUT_TRAIN_JSON).parent.mkdir(parents=True, exist_ok=True)
#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train_samples, f, indent=2)
#     print(f"Saved train triplet dataset to {OUTPUT_TRAIN_JSON}")

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val_samples, f, indent=2)
#     print(f"Saved val triplet dataset to {OUTPUT_VAL_JSON}")


# if __name__ == "__main__":
#     main()

import pandas as pd

df = pd.read_csv("/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/eicu_cohort.csv")

print(df.columns)

print("\n--- Split counts (stays) ---")
print(df['split_42'].value_counts())

print("\n--- Percentages ---")
print((df['split_42'].value_counts(normalize=True) * 100).round(2))

print("\n--- Unique patients per split ---")
print(df.groupby('split_42')['uniquepid'].nunique())