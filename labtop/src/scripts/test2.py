
# import sys
# import os

# # Add project root to PYTHONPATH
# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# sys.path.insert(0, project_root)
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
#     "lactate dehydrogenase (ld)": ("ld", "IU/L"),
#     "albumin": ("albumin", "g/dL"),
#     "lymphocytes": ("lymphocytes", "%"),
# }
# # =========================================================
# # NORMALIZATION
# # =========================================================

# def normalize_name(name):
#     name = name.lower()

#     # ===== CRITICAL FIXES =====

#     # synonyms
#     name = name.replace("phosphorous", "phosphate")
#     name = name.replace("phosphorus", "phosphate")

#     name = name.replace("lactic acid", "lactate")

#     name = name.replace("o2 saturation", "oxygen saturation")
#     name = name.replace("o2 sat", "oxygen saturation")

#     name = name.replace("lymphs", "lymphocytes")

#     name = name.replace("potassium, whole blood", "potassium")
#     name = name.replace("calcium, total", "calcium total")
#     name = name.replace("bilirubin, total", "bilirubin total")

#     name = name.replace("rdw cv", "rdw")
#     name = name.replace("rdw - sd", "rdw sd")

#     name = name.replace("calculated total co2", "calculated total co2")

#     name = name.replace("asparate aminotransferase", "ast")
#     name = name.replace("alanine aminotransferase", "alt")
#     name = name.replace("lactate dehydrogenase", "ld")

#     name = name.replace("inr ( pt )", "inr pt")

#     # cleanup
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
# ignored_lab_texts = []
# all_lab_texts = []
# from tqdm import tqdm
# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)
#     unknown_labs = defaultdict(int)

#     for i in tqdm(range(len(ds)), desc=f"Processing", ncols=100):
#         text = tokenizer.decode(ds[i]["tokens"])
#         _, body = extract_header_and_body(text)

#         for ev in decode_body_to_events(body):
#             parsed = parse_event_text(ev)
#             rest = parsed["rest_tokens"]
#             if not rest:
#                 continue

#             etype = rest[0].lower()

#             if etype in LAB_EVENT_TYPES:
#                 all_lab_texts.append(ev)
#                 raw_name, val = parse_lab_event(rest)
#                 canon_name, unit = match_lab(raw_name)

#                 if canon_name is None:
#                     norm_name = normalize_name(raw_name)
#                     unknown_labs[norm_name] += 1

#                     # 🔥 capture full raw event text
#                     #print(ev)
#                     ignored_lab_texts.append(ev)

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

# =========================================================
# PASS 2
# =========================================================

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
#                 # 🔥 CRITICAL FIX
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
#     tok = get_tokenizer(cfg)

#     train_ds = load_from_disk(TRAIN_DATASET_DIR)
#     val_ds   = load_from_disk(VAL_DATASET_DIR)

#     code_map = pass1_compute_stats(train_ds, tok)
#     RAW_LABS_PATH = "/ssd-shared/julian_data/mimic/all_raw_labevents.txt"
#     IGNORED_LABS_TEXT_PATH = "/ssd-shared/julian_data/mimic/ignored_lab_texts.txt"

#     with open(IGNORED_LABS_TEXT_PATH, "w") as f:
#         for line in ignored_lab_texts:
#             f.write(line + "\n")
#     with open(OUTPUT_STATS_PATH, "w") as f:
#         json.dump(list(code_map.values()), f, indent=2)
#     with open(RAW_LABS_PATH, "w") as f:
#         for line in all_lab_texts:
#             f.write(line + "\n")
#     train = process_dataset(train_ds, tok, code_map, "train")
#     val   = process_dataset(val_ds, tok, code_map, "val")

#     with open(OUTPUT_TRAIN_JSON, "w") as f:
#         json.dump(train, f)

#     with open(OUTPUT_VAL_JSON, "w") as f:
#         json.dump(val, f)

#     print("\nDONE")

# if __name__ == "__main__":
#     main()

# import sys
# import os

# # Add project root to PYTHONPATH
# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# sys.path.insert(0, project_root)

# import json
# import math
# import re
# from collections import defaultdict
# import hydra
# from tqdm import tqdm

# from datasets import load_from_disk
# from core.utils.helpers import get_tokenizer

# # =========================================================
# # CONFIG
# # =========================================================

# TRAIN_DATASET_DIR = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
# VAL_DATASET_DIR   = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/valid_dataset_4096"

# OUTPUT_STATS_PATH = "/ssd-shared/julian_data/mimic/event_code_stats.json"
# OUTPUT_TRAIN_JSON = "/ssd-shared/julian_data/mimic/train_supervised.json"
# OUTPUT_VAL_JSON   = "/ssd-shared/julian_data/mimic/val_supervised.json"
# UNKNOWN_LABS_PATH = "/ssd-shared/julian_data/mimic/unknown_labs.txt"

# EPS = 1e-6

# LAB_EVENT_TYPES = {"labevents"}

# # =========================================================
# # LAB MAP (INCLUDING h, l, i)
# # =========================================================

# LAB_MAP = {
#     "base excess": ("base excess", "meq/l"),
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
#     "calcium, total": ("calcium, total", "mg/dL"),
#     "platelet count": ("platelet count", "K/uL"),
#     "white blood cells": ("white blood cells", "K/uL"),
#     "red blood cells": ("red blood cells", "M/uL"),
#     "mch": ("mch", "pg"),
#     "rdw": ("rdw", "%"),
#     "mchc": ("mchc", "%"),
#     "mcv": ("mcv", "fL"),
#     "ptt": ("ptt", "sec"),
#     "inr ( pt )": ("inr ( pt )", "ratio"),
#     "pt": ("pt", "sec"),
#     "lactate": ("lactate", "mmol/L"),
#     "rdw - sd": ("rdw - sd", "fL"),
#     "free calcium": ("free calcium", "mmol/L"),
#     "oxygen saturation": ("oxygen saturation", "%"),
#     "po2": ("po2", "mm Hg"),
#     "pco2": ("pco2", "mm Hg"),
#     "calculated total co2": ("calculated total co2", "mEq/L"),
#     "asparate aminotransferase ( ast )": ("asparate aminotransferase ( ast )", "IU/L"),
#     "alanine aminotransferase ( alt )": ("alanine aminotransferase ( alt )", "IU/L"),
#     "potassium, whole blood": ("potassium, whole blood", "mEq/L"),
#     "alkaline phosphatase": ("alkaline phosphatase", "IU/L"),
#     "bilirubin, total": ("bilirubin, total", "mg/dL"),
#     "temperature": ("temperature", "°C"),
#     "lactate dehydrogenase ( ld )": ("lactate dehydrogenase ( ld )", "IU/L"),
#     "albumin": ("albumin", "g/dL"),
#     "lymphocytes": ("lymphocytes", "%"),

#     # 🔥 INCLUDED AS REQUESTED
#     "h": ("h", "U"),
#     "l": ("l", "U"),
#     "i": ("i", "U"),
# }

# VALID_LABS = set(LAB_MAP.keys())

# # =========================================================
# # NORMALIZATION
# # =========================================================

# def normalize_name(name):
#     name = name.lower()

#     #name = name.replace("phosphorous", "phosphate")
#     #name = name.replace("phosphorus", "phosphate")
#     #name = name.replace("lactic acid", "lactate")

#     #name = name.replace("o2 saturation", "oxygen saturation")
#     #name = name.replace("o2 sat", "oxygen saturation")

#     #name = name.replace("lymphs", "lymphocytes")

#     #name = name.replace("potassium, whole blood", "potassium, whole blood")
#     #name = name.replace("sodium, whole blood", "sodium, whole blood")
#     #name = name.replace("calcium, total", "calcium total")
#     #name = name.replace("bilirubin, total", "bilirubin, total")

#     #name = name.replace("rdw - sd", "rdw sd")
#     #name = name.replace("rdw cv", "rdw")

#     #name = name.replace("asparate aminotransferase ( ast )", "ast")
#     #name = name.replace("alanine aminotransferase ( alt )", "alt")
#     #name = name.replace("lactate dehydrogenase ( ld )", "lactate dehydrogenase ( ld )")

#     #name = name.replace("inr ( pt )", "inr pt")

#     #name = re.sub(r"\(.*?\)", "", name)
#     #name = re.sub(r"[^\w\s]", " ", name)
#     #name = re.sub(r"\s+", " ", name).strip()

#     return name


# def match_lab(name):
#     name = normalize_name(name)
#     #print(name)
#     if name in VALID_LABS:
#         return LAB_MAP[name]
#     return None, None

# # =========================================================
# # PARSING
# # =========================================================

# def parse_lab_event(rest):
#     tokens = rest[1:]
#     #print(tokens)
#     # 🔥 FIX DECIMALS (4. 1 → 4.1)
#     fixed = []
#     i = 0
#     while i < len(tokens):
#         if tokens[i].endswith('.') and i+1 < len(tokens) and tokens[i+1].isdigit():
#             fixed.append(tokens[i] + tokens[i+1])
#             i += 2
#         else:
#             fixed.append(tokens[i])
#             i += 1

#     tokens = fixed

#     val_idx = None
#     for i in reversed(range(len(tokens))):
#         try:
#             float(tokens[i])
#             val_idx = i
#             break
#         except:
#             continue

#     if val_idx is None:
#         return " ".join(tokens), None

#     name = " ".join(tokens[:val_idx])

#     try:
#         value = float(tokens[val_idx])
#     except:
#         value = None
#     #print("final" ,value)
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


# def normalize_z(v, mean, std):
#     return (v - mean) / (std + EPS) if std else 0.0

# # =========================================================
# # PASS 1
# # =========================================================

# def pass1_compute_stats(ds, tokenizer):
#     value_stats = defaultdict(list)
#     counts = defaultdict(int)

#     for example in tqdm(ds, desc="PASS1", ncols=100):
#         text = tokenizer.decode(example["tokens"])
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
#                     continue

#                 key = (etype, canon_name)
#                 counts[key] += 1

#                 if val is not None:
#                     value_stats[key].append(val)
#             else:
#                 name = " ".join(rest[1:])  # or just rest[1]
#                 key = (etype, name)

#                 counts[key] += 1
#     entries = []

#     for (etype, name), count in counts.items():
#         vals = value_stats.get((etype, name), [])

#         # =========================
#         # LAB EVENTS
#         # =========================
#         if etype in LAB_EVENT_TYPES:
#             if len(vals) == 0:
#                 continue

#             mean = sum(vals) / len(vals)
#             std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
#             unit = LAB_MAP[name][1]

#         # =========================
#         # NON-LAB EVENTS
#         # =========================
#         else:
#             mean = None
#             std = None
#             unit = ""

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

#     print("\n===== PASS1 SUMMARY =====")
#     num_labs = sum(1 for (etype, _) in code_map if etype == "labevents")
#     print("Num labs:", num_labs)

#     return code_map

# def denormalize_z(z, mean, std):
#     return z * std + mean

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
#                 # 🔥 CRITICAL FIX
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
#                             "value": raw,
#                             "time": t
#                         }
#                     })

#                 codes.append(entry["code_id"])
#                 vals.append(val)
#                 times.append(t)

#             else:
#                 name = " ".join(rest[1:])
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
#     RAW_LABS_PATH = "/ssd-shared/julian_data/mimic/all_raw_labevents.txt"
#     IGNORED_LABS_TEXT_PATH = "/ssd-shared/julian_data/mimic/ignored_lab_texts.txt"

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



import sys
import os

# Add project root to PYTHONPATH
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import math
import re
from collections import defaultdict
import hydra
from tqdm import tqdm
import numpy as np

from datasets import load_from_disk, Dataset
from core.utils.helpers import get_tokenizer
from transformers import AutoTokenizer
# =========================================================
# CONFIG
# =========================================================
#/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime
#/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/
TRAIN_DATASET_DIR = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/train_dataset_4096"
VAL_DATASET_DIR   = "/ssd-shared/julian_data/mimic/3.1/mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime/valid_dataset_4096"


TOKENIZER_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"
CODE_MAP_PATH="/ssd-shared/julian_data/mimic/updated/event_code_stats.json"
TRAIN_HF_PATH = "/ssd-shared/julian_data/mimic/train_hf"
VAL_HF_PATH   = "/ssd-shared/julian_data/mimic/val_hf"

EPS = 1e-6
LAB_EVENT_TYPES = {"labevents"}

# =========================================================
# LAB MAP
# =========================================================
LAB_MAP = {
    "base excess": ("base excess", "meq/l"),
    "glucose": ("glucose", "mg/dL"),
    "sodium": ("sodium", "mEq/L"),
    "potassium": ("potassium", "mEq/L"),
    "ph": ("ph", "units"),
    "chloride": ("chloride", "mEq/L"),
    "hemoglobin": ("hemoglobin", "g/dL"),
    "bicarbonate": ("bicarbonate", "mEq/L"),
    "hematocrit": ("hematocrit", "%"),
    "anion gap": ("anion gap", "mEq/L"),
    "urea nitrogen": ("urea nitrogen", "mg/dL"),
    "creatinine": ("creatinine", "mg/dL"),
    "magnesium": ("magnesium", "mg/dL"),
    "phosphate": ("phosphate", "mg/dL"),
    "calcium, total": ("calcium, total", "mg/dL"),
    "platelet count": ("platelet count", "K/uL"),
    "white blood cells": ("white blood cells", "K/uL"),
    "red blood cells": ("red blood cells", "M/uL"),
    "mch": ("mch", "pg"),
    "rdw": ("rdw", "%"),
    "mchc": ("mchc", "%"),
    "mcv": ("mcv", "fL"),
    "ptt": ("ptt", "sec"),
    "inr ( pt )": ("inr ( pt )", "ratio"),
    "pt": ("pt", "sec"),
    "lactate": ("lactate", "mmol/L"),
    "rdw - sd": ("rdw - sd", "fL"),
    "free calcium": ("free calcium", "mmol/L"),
    "oxygen saturation": ("oxygen saturation", "%"),
    "po2": ("po2", "mm Hg"),
    "pco2": ("pco2", "mm Hg"),
    "calculated total co2": ("calculated total co2", "mEq/L"),
    "asparate aminotransferase ( ast )": ("asparate aminotransferase ( ast )", "IU/L"),
    "alanine aminotransferase ( alt )": ("alanine aminotransferase ( alt )", "IU/L"),
    "potassium, whole blood": ("potassium, whole blood", "mEq/L"),
    "alkaline phosphatase": ("alkaline phosphatase", "IU/L"),
    "bilirubin, total": ("bilirubin, total", "mg/dL"),
    "temperature": ("temperature", "°C"),
    "lactate dehydrogenase ( ld )": ("lactate dehydrogenase ( ld )", "IU/L"),
    "albumin": ("albumin", "g/dL"),
    "lymphocytes": ("lymphocytes", "%"),

    # 🔥 INCLUDED AS REQUESTED
    "h": ("h", "U"),
    "l": ("l", "U"),
    "i": ("i", "U"),
}
# LAB_EVENT_TYPES = {"lab"}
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
#     "alkaline phos.": ("alkaline phos.", "Units/L"),
#     "total bilirubin": ("total bilirubin", "mg/dL"),
#     "pt - inr": ("pt - inr", "ratio"),
#     "eos": ("eos", "%"),
#     "basos": ("basos", "%"),
# }


VALID_LABS = set(LAB_MAP.keys())
#RAW_EVENTS_PATH = "/ssd-shared/julian_data/eicu/all_raw_events.txt"
# =========================================================
# NORMALIZATION
# =========================================================

def normalize_name(name):
    name = name.lower().strip()

    # remove leading "-"
    # if name.startswith("-"):
    #     name = name[1:].strip()

    # # remove parentheses content
    # name = re.sub(r"\(.*?\)", "", name)

    # # DO NOT remove periods ❗ (important for your map)

    # # normalize aliases
    # name = name.replace("lymphs", "lymphocytes")

    # # normalize spacing
    # name = re.sub(r"\s+", " ", name).strip()

    return name

def match_lab(name):
    name = normalize_name(name)
    if name in VALID_LABS:
        return LAB_MAP[name]
    return None, None

# =========================================================
# PARSING
# =========================================================
def parse_other(rest):
    return normalize_name(" ".join(rest[1:]))

def parse_lab_event(rest):
    tokens = rest[1:]

    # ======================================
    # FIX 1: Merge decimals (4. 1 → 4.1)
    # ======================================
    fixed = []
    i = 0
    while i < len(tokens):
        # decimal fix
        if tokens[i].endswith('.') and i+1 < len(tokens) and tokens[i+1].isdigit():
            fixed.append(tokens[i] + tokens[i+1])
            i += 2

        # 🔥 NEGATIVE FIX: "-" + number → "-number"
        elif tokens[i] == '-' and i+1 < len(tokens):
            try:
                float(tokens[i+1])
                fixed.append('-' + tokens[i+1])
                i += 2
            except:
                fixed.append(tokens[i])
                i += 1

        else:
            fixed.append(tokens[i])
            i += 1

    tokens = fixed

    # ======================================
    # FIND VALUE
    # ======================================
    val_idx = None
    for i in reversed(range(len(tokens))):
        try:
            float(tokens[i])
            val_idx = i
            break
        except:
            continue

    if val_idx is None:
        return " ".join(tokens), None

    name = " ".join(tokens[:val_idx])
    try:
        value = float(tokens[val_idx])
    except:
        value = None

    return name, value

def extract_header_and_body(text):
    idx = text.find("[DAY_")
    return (text[:idx], text[idx:]) if idx != -1 else (text, "")

def decode_body_to_events(body):
    return [e.strip() for e in body.split("|endofevent|") if e.strip()]

def parse_event_text(event_text):
    parts = event_text.split()
    time_tokens, rest = [], []
    for p in parts:
        if p.startswith("[") and p.endswith("]"):
            time_tokens.append(p[1:-1])
        else:
            rest.append(p)
    return {"time_tokens": time_tokens, "rest_tokens": rest}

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

def normalize_z(v, mean, std):
    return (v - mean) / (std + EPS) if std else 0.0

# =========================================================
# PASS 1 (stats)
# =========================================================

def pass1_compute_stats(ds, tokenizer):
    value_stats = defaultdict(list)
    counts = defaultdict(int)
    raw_events = []
    age_values = []
    for example in tqdm(ds, desc="PASS1", ncols=100):
        text = tokenizer.decode(example["tokens"])
        header, body = extract_header_and_body(text)
        #print(header)
        # =========================
        # STATIC FEATURES
        # =========================
        parts = [p.strip() for p in header.split("|")]

        for p in parts:
            tokens = p.split()
            if len(tokens) < 2:
                continue

            etype = tokens[0].lower()

            if etype == "age":
                try:
                    age = float(tokens[1])
                    key = ("static", "AGE")
                    counts[key] += 1
                    age_values.append(age)   # ✅ collect values
                except:
                    continue

            elif etype == "gender":
                gender = tokens[1].upper()
                key = ("static", f"GENDER_{gender}")
                counts[key] += 1

            elif etype == "race":
                race = "_".join(tokens[1:]).upper()
                key = ("static", f"RACE_{race}")
                counts[key] += 1
        for ev in decode_body_to_events(body):
            raw_events.append(ev)
            parsed = parse_event_text(ev)
            rest = parsed["rest_tokens"]
            if not rest:
                continue

            etype = rest[0].lower()

            if etype in LAB_EVENT_TYPES:
                raw_name, val = parse_lab_event(rest)
                canon_name, _ = match_lab(raw_name)

                if canon_name is None:
                    continue

                key = (etype, canon_name)
                counts[key] += 1

                if val is not None:
                    value_stats[key].append(val)

            else:
                name = " ".join(rest[1:])
                key = (etype, name)
                counts[key] += 1

    entries = []
    if len(age_values) > 0:
        age_mean = sum(age_values) / len(age_values)
        age_std = math.sqrt(sum((v - age_mean) ** 2 for v in age_values) / len(age_values))
    else:
        age_mean = 0.0
        age_std = 1.0
    for (etype, name), count in counts.items():
        vals = value_stats.get((etype, name), [])

        # STATIC AGE
        if (etype, name) == ("static", "AGE"):
            if len(age_values) == 0:
                continue
            mean = age_mean
            std = age_std
            unit = ""

        # LAB EVENTS
        elif etype in LAB_EVENT_TYPES:
            if len(vals) == 0:
                continue
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            unit = LAB_MAP[name][1]

        # OTHER EVENTS
        else:
            mean, std, unit = None, None, ""

        entries.append({
            "event_type": etype,
            "code_name": name,
            "unit": unit,
            "count": count,
            "mean": mean,
            "std": std
        })

    code_map = {}
    for i, e in enumerate(entries):
        e["code_id"] = i
        code_map[(e["event_type"], e["code_name"])] = e

    print("Num labs:", sum(1 for (e, _) in code_map if e == "labevents"))

    return code_map

# =========================================================
# PASS 2 (dataset creation)
# =========================================================

def process_dataset(ds, tokenizer, code_map, label=""):
    out = []

    for example in tqdm(ds, desc=label, ncols=100):
        text = tokenizer.decode(example["tokens"])
        header, body = extract_header_and_body(text)
        
        parsed = [parse_event_text(e) for e in decode_body_to_events(body)]
        if not parsed:
            continue

        t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
        #print("abs", t_abs)
        
        # 🔥 compute delta times
        t_delta = [0]
        for i in range(1, len(t_abs)):
            dt = t_abs[i] - t_abs[i-1]
            t_delta.append(float(np.log1p(dt)))   # 🔥 log normalization
        #print("normalized,", t_delta)
        codes, vals, times = [], [], []
        
        # =========================
        # STATIC FEATURES FIRST
        # =========================
        parts = [p.strip() for p in header.split("|")]

        for p in parts:
            tokens = p.split()
            if len(tokens) < 2:
                continue

            etype = tokens[0].lower()

            if etype == "age":
                key = ("static", "AGE")
                if key in code_map:
                    codes.append(code_map[key]["code_id"])
                    try:
                        raw_age = float(tokens[1])
                    except:
                        continue
                    entry = code_map[("static", "AGE")]

                    val = normalize_z(raw_age, entry["mean"], entry["std"])
                    vals.append(val)   # ✅ REAL VALUE
                    times.append(0.0)

            elif etype == "gender":
                gender = tokens[1].upper()
                key = ("static", f"GENDER_{gender}")
                if key in code_map:
                    codes.append(code_map[key]["code_id"])
                    vals.append(0.0)
                    times.append(0.0)

            elif etype == "race":
                race = "_".join(tokens[1:]).upper()
                key = ("static", f"RACE_{race}")
                if key in code_map:
                    codes.append(code_map[key]["code_id"])
                    vals.append(0.0)
                    times.append(0.0)
        for i, (ev, t) in enumerate(zip(parsed, t_abs)):
            rest = ev["rest_tokens"]
            if not rest:
                continue

            etype = rest[0].lower()

            if etype in LAB_EVENT_TYPES:
                raw_name, raw = parse_lab_event(rest)
                canon_name, _ = match_lab(raw_name)

                if canon_name is None:
                    continue

                key = (etype, canon_name)
                if key not in code_map:
                    continue

                entry = code_map[key]

                if raw is None:
                    continue

                val = normalize_z(raw, entry["mean"], entry["std"])

                if len(codes) > 0:
                    out.append({
                        
                        "codes": np.array(codes, dtype=np.int32),
                        "values": np.array(vals, dtype=np.float32),
                        "times": np.array(times, dtype=np.float32),
                        "target_code": int(entry["code_id"]),
                        "target_value": float(raw),
                        "target_time": int(t)
                    })
                
                codes.append(entry["code_id"])
                vals.append(val)
                times.append(t_delta[i])

            else:
                name = " ".join(rest[1:])
                key = (etype, name)

                if key not in code_map:
                    continue

                entry = code_map[key]

                codes.append(entry["code_id"])
                vals.append(0.0)
                times.append(t_delta[i])

    print(f"{label}: {len(out)} samples")
    return out

# =========================================================
# SAVE HF DATASET
# =========================================================

def save_hf_dataset(data, path):
    ds = Dataset.from_list(data)
    ds.save_to_disk(path)

def save_code_map(code_map, path):
    import json

    entries = []

    for (event_type, code_name), entry in code_map.items():
        entries.append({
            "event_type": event_type,
            "code_name": code_name,
            "code_id": entry["code_id"],
            "mean": entry["mean"],
            "std": entry["std"],
            "unit": entry.get("unit", ""),
            "count": entry["count"]
        })

    # sort for reproducibility (VERY helpful)
    entries = sorted(entries, key=lambda x: x["code_id"])

    with open(path, "w") as f:
        json.dump(entries, f, indent=2)

    print(f"✅ Saved code_map with {len(entries)} entries to {path}")

# =========================================================
# MAIN
# =========================================================
def load_code_map(stats_path):
    import json

    with open(stats_path, "r") as f:
        stats = json.load(f)

    code_map = {}

    for entry in stats:
        key = (entry["event_type"], entry["code_name"])

        code_map[key] = {
            "event_type": entry["event_type"],
            "code_id": entry["code_id"],
            "mean": entry["mean"],
            "std": entry["std"],
            "unit": entry.get("unit", ""),
            "count": entry["count"],

        }
    
    print(f"Loaded {len(code_map)} entries from stats file")
    #print(code_map)
    # Optional sanity check
    num_labs = sum(1 for (etype, _) in code_map if etype == "labevents")
    print(f"Num lab types: {num_labs}")

    return code_map



@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):
    #tok = get_tokenizer(cfg)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    train_ds = load_from_disk(TRAIN_DATASET_DIR)
    val_ds   = load_from_disk(VAL_DATASET_DIR)

    code_map = pass1_compute_stats(train_ds, tok)
    save_code_map(code_map, CODE_MAP_PATH)
    code_map =load_code_map(CODE_MAP_PATH)
    #train = process_dataset(train_ds, tok, code_map, "train")
    #val   = process_dataset(val_ds, tok, code_map, "val")

    #save_hf_dataset(train, TRAIN_HF_PATH)
    #save_hf_dataset(val, VAL_HF_PATH)

    print("\nDONE")

if __name__ == "__main__":
    main()


    