"""
make_hf_datasets.py

Two-pass pipeline that computes fresh stats from training data and then
generates train_hf, val_hf, test_hf — all under a single output directory
using identical parsing logic throughout.

Pass 1  (train_dataset_4096 only)
  Scan every event in every ICU stay.
  Collect raw values for lab events and age.
  Assign deterministic code IDs.
  Write: <OUT_DIR>/event_code_stats.json

Pass 2
  Use the new stats to encode all three splits:
    train_hf   ← train_dataset_4096  (sliding window: one example per lab event)
    val_hf     ← valid_dataset_4096  (same)
    test_hf    ← test_prompt_dataset_4096 (one prompt → one target per row)
  Each split goes to its own sub-directory under <OUT_DIR>.

Output column schema (all three splits)
  codes        list[int32]   context event code IDs
  values       list[float32] context z-scored values (-1.0 for static times)
  times        list[float32] log1p(Δmin) for TS events; -1.0 for static
  target_code  int32         target lab code ID
  target_value float32       RAW (un-normalised) lab value  ← used for severity
  target_time  int32         raw minutes since first TS event in context

test_hf additionally has:
  icu_id       str

Usage
-----
  # Run from labtop/src/
  python scripts/make_hf_datasets.py            # all three splits
  python scripts/make_hf_datasets.py --train    # train only  (reuses existing stats)
  python scripts/make_hf_datasets.py --val      # val only
  python scripts/make_hf_datasets.py --test     # test only
  python scripts/make_hf_datasets.py --stats    # Pass 1 only
"""

import os
import re
import sys
import json
import math
import argparse
import numpy as np
import h5py
import pandas as pd
from datetime import datetime as _dt
from collections import defaultdict
from tqdm import tqdm
from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.data.reference_ranges import lookup as _rr_lookup, lookup_eicu as _rr_lookup_eicu

# =========================================================
# PATHS
# =========================================================
BASE_SRC = (
    "/ssd-shared/julian_data/mimic/3.1/"
    "mimiciv_labevents_emar_inputevents_procedureevents_"
    "microbiologyevents_outputevents_numeric_datetime"
)
TRAIN_SRC = BASE_SRC + "/train_dataset_4096"
VAL_SRC   = BASE_SRC + "/valid_dataset_4096"
TEST_SRC  = BASE_SRC + "/test_prompt_dataset_4096"

TOKENIZER_PATH = "/ssd-shared/julian_data/mimic/tokenizer_with_ts"

OUT_DIR       = "/ssd-shared/julian_data/mimic/updated"
STATS_PATH    = OUT_DIR + "/event_code_stats.json"
TRAIN_OUT     = OUT_DIR + "/train_hf"
VAL_OUT       = OUT_DIR + "/val_hf"
TEST_OUT      = OUT_DIR + "/test_hf"

NUM_PROC = 16
EPS = 1e-6

# =========================================================
# LAB MAP  (from test2.py — exact name → (canon_name, unit))
# =========================================================
LAB_MAP = {
    "base excess":                          ("base excess",                          "meq/l"),
    "glucose":                              ("glucose",                              "mg/dL"),
    "sodium":                               ("sodium",                               "mEq/L"),
    "potassium":                            ("potassium",                            "mEq/L"),
    "ph":                                   ("ph",                                   "units"),
    "chloride":                             ("chloride",                             "mEq/L"),
    "hemoglobin":                           ("hemoglobin",                           "g/dL"),
    "bicarbonate":                          ("bicarbonate",                          "mEq/L"),
    "hematocrit":                           ("hematocrit",                           "%"),
    "anion gap":                            ("anion gap",                            "mEq/L"),
    "urea nitrogen":                        ("urea nitrogen",                        "mg/dL"),
    "creatinine":                           ("creatinine",                           "mg/dL"),
    "magnesium":                            ("magnesium",                            "mg/dL"),
    "phosphate":                            ("phosphate",                            "mg/dL"),
    "calcium, total":                       ("calcium, total",                       "mg/dL"),
    "platelet count":                       ("platelet count",                       "K/uL"),
    "white blood cells":                    ("white blood cells",                    "K/uL"),
    "red blood cells":                      ("red blood cells",                      "M/uL"),
    "mch":                                  ("mch",                                  "pg"),
    "rdw":                                  ("rdw",                                  "%"),
    "mchc":                                 ("mchc",                                 "%"),
    "mcv":                                  ("mcv",                                  "fL"),
    "ptt":                                  ("ptt",                                  "sec"),
    "inr ( pt )":                           ("inr ( pt )",                           "ratio"),
    "pt":                                   ("pt",                                   "sec"),
    "lactate":                              ("lactate",                              "mmol/L"),
    "rdw - sd":                             ("rdw - sd",                             "fL"),
    "free calcium":                         ("free calcium",                         "mmol/L"),
    "oxygen saturation":                    ("oxygen saturation",                    "%"),
    "po2":                                  ("po2",                                  "mm Hg"),
    "pco2":                                 ("pco2",                                 "mm Hg"),
    "calculated total co2":                 ("calculated total co2",                 "mEq/L"),
    "asparate aminotransferase ( ast )":    ("asparate aminotransferase ( ast )",    "IU/L"),
    "alanine aminotransferase ( alt )":     ("alanine aminotransferase ( alt )",     "IU/L"),
    "potassium, whole blood":               ("potassium, whole blood",               "mEq/L"),
    "alkaline phosphatase":                 ("alkaline phosphatase",                 "IU/L"),
    "bilirubin, total":                     ("bilirubin, total",                     "mg/dL"),
    "temperature":                          ("temperature",                          "°C"),
    "lactate dehydrogenase ( ld )":         ("lactate dehydrogenase ( ld )",         "IU/L"),
    "albumin":                              ("albumin",                              "g/dL"),
    "lymphocytes":                          ("lymphocytes",                          "%"),
    "h":                                    ("h",                                    "U"),
    "l":                                    ("l",                                    "U"),
    "i":                                    ("i",                                    "U"),
}
VALID_LABS = set(LAB_MAP.keys())

# =========================================================
# eICU LAB MAP  (event type "lab", not "labevents")
# =========================================================
EICU_LAB_MAP = {
    "bedside glucose":   ("bedside glucose",   "mg/dL"),
    "potassium":         ("potassium",          "mmol/L"),
    "sodium":            ("sodium",             "mmol/L"),
    "glucose":           ("glucose",            "mg/dL"),
    "hgb":               ("hgb",                "g/dL"),
    "chloride":          ("chloride",           "mmol/L"),
    "creatinine":        ("creatinine",         "mg/dL"),
    "hct":               ("hct",                "%"),
    "bun":               ("bun",                "mg/dL"),
    "calcium":           ("calcium",            "mg/dL"),
    "bicarbonate":       ("bicarbonate",        "mmol/L"),
    "platelets x 1000":  ("platelets x 1000",   "K/mcL"),
    "wbc x 1000":        ("wbc x 1000",         "K/mcL"),
    "rbc":               ("rbc",                "M/mcL"),
    "mcv":               ("mcv",                "fL"),
    "mchc":              ("mchc",               "g/dL"),
    "mch":               ("mch",                "pg"),
    "rdw":               ("rdw",                "%"),
    "anion gap":         ("anion gap",          ""),
    "magnesium":         ("magnesium",          "mg/dL"),
    "mpv":               ("mpv",                "fL"),
    "pao2":              ("pao2",               "mm Hg"),
    "paco2":             ("paco2",              "mm Hg"),
    "ph":                ("ph",                 ""),
    "monos":             ("monos",              "%"),
    "lymphocytes":       ("lymphocytes",        "%"),
    "hco3":              ("hco3",               "mmol/L"),
    "phosphate":         ("phosphate",          "mg/dL"),
    "polys":             ("polys",              "%"),
    "albumin":           ("albumin",            "g/dL"),
    "base excess":       ("base excess",        "mEq/L"),
    "o2 sat":            ("o2 sat",             "%"),
    "ast":               ("ast",                "Units/L"),
    "total protein":     ("total protein",      "g/dL"),
    "alt":               ("alt",                "Units/L"),
    "alkaline phos.":    ("alkaline phos.",     "Units/L"),
    "total bilirubin":   ("total bilirubin",    "mg/dL"),
    "pt - inr":          ("pt - inr",           "ratio"),
    "eos":               ("eos",                "%"),
    "basos":             ("basos",              "%"),
}

# =========================================================
# DATASET CONFIGS
# =========================================================
_MIMIC_BASE = (
    "/ssd-shared/julian_data/mimic/3.1/"
    "mimiciv_labevents_emar_inputevents_procedureevents_"
    "microbiologyevents_outputevents_numeric_datetime"
)
_EICU_BASE = (
    "/ssd-shared/julian_data/eicu/"
    "eicu_lab_medication_infusionDrug_treatment_intakeOutput_"
    "microLab_numeric_datetime"
)

DATASET_CONFIGS = {
    "mimic": {
        "train_src":      _MIMIC_BASE + "/train_dataset_4096",
        "val_src":        _MIMIC_BASE + "/valid_dataset_4096",
        "test_src":       _MIMIC_BASE + "/test_prompt_dataset_4096",
        "tokenizer":      "/ssd-shared/julian_data/mimic/tokenizer_with_ts",
        "out_dir":        "/ssd-shared/julian_data/mimic/updated",
        "lab_event_type": "labevents",
        "lab_map":        LAB_MAP,
        "lab_aliases":    {},
        "h5_path":        _MIMIC_BASE + "/mimiciv.h5",
        "cohort_path":    _MIMIC_BASE + "/mimiciv_cohort.csv",
        "stayid_key":     "stay_id",
    },
    "eicu": {
        "train_src":      _EICU_BASE + "/train_dataset_4096",
        "val_src":        _EICU_BASE + "/valid_dataset_4096",
        "test_src":       _EICU_BASE + "/test_prompt_dataset_4096",
        "tokenizer":      "/ssd-shared/julian_data/eicu/tokenizer_with_ts",
        "out_dir":        "/ssd-shared/julian_data/eicu/updated",
        "lab_event_type": "lab",
        "lab_map":        EICU_LAB_MAP,
        "lab_aliases":    {"lymphs": "lymphocytes"},
        "h5_path":        _EICU_BASE + "/eicu.h5",
        "cohort_path":    _EICU_BASE + "/eicu_cohort.csv",
        "stayid_key":     "patientunitstayid",
    },
}

# Active globals — overwritten in main() based on --data
LAB_EVENT_TYPE = "labevents"
_LAB_ALIASES: dict = {}


def match_lab(raw_name: str):
    """Exact match of a parsed lab event name against LAB_MAP.
    Returns (canon_name, unit) or (None, None).
    """
    name = normalize_name(raw_name)
    name = _LAB_ALIASES.get(name, name)
    if name in VALID_LABS:
        return LAB_MAP[name]
    return None, None


# =========================================================
# PRECOMPILED REGEX
# =========================================================
PAREN_RE = re.compile(r"\(.*?\)")
SPACE_RE = re.compile(r"\s+")

# =========================================================
# PARSING HELPERS  (used identically by all three splits)
# =========================================================

def normalize_name(name: str) -> str:
    name = name.lower().strip()
    if LAB_EVENT_TYPE == "lab":  # eICU cleanup
        if name.startswith("-"):
            name = name[1:].strip()
        if name.endswith(" -"):
            name = name[:-2].strip()
        name = PAREN_RE.sub("", name)
        name = name.replace("lymphs", "lymphocytes")
    else:
        # MIMIC: H5 raw names use (ast)/rdw-sd; LAB_MAP uses ( ast )/rdw - sd.
        # Ensure space before ( then pad spaces inside parens and around word-hyphens.
        name = re.sub(r'(?<! )\(', ' (', name)
        name = re.sub(r'\(([^)]*)\)', lambda m: f'( {m.group(1).strip()} )', name)
        name = re.sub(r'([a-z])-([a-z])', r'\1 - \2', name)
    return SPACE_RE.sub(" ", name).strip()


def extract_header_and_body(text: str):
    idx = text.find("[DAY_")
    return (text[:idx], text[idx:]) if idx != -1 else (text, "")


def decode_body_to_events(body: str):
    return [e.strip() for e in body.split("|endofevent|") if e.strip()]


def parse_event_text(event_text: str):
    parts = event_text.split()
    time_tokens, rest = [], []
    for p in parts:
        if p.startswith("[") and p.endswith("]"):
            time_tokens.append(p[1:-1])
        else:
            rest.append(p)
    return {"time_tokens": time_tokens, "rest_tokens": rest}


def time_tokens_to_minutes(tokens) -> int:
    d, h, m = 1, 0, 0
    for t in tokens:
        if t.startswith("DAY_"):
            d = int(t.split("_")[1])
        elif t.endswith("h"):
            h = int(t[:-1])
        elif t.endswith("m"):
            m = int(t[:-1])
    return (d - 1) * 1440 + h * 60 + m


def is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def parse_lab_event(rest):
    """Returns (name_str, float_value_or_None).

    Handles decimal splits ('7. 49' → 7.49) and negatives ('- 3' → -3.0).
    """
    tokens = rest[1:]

    fixed = []
    i = 0
    while i < len(tokens):
        if tokens[i].endswith(".") and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            fixed.append(tokens[i] + tokens[i + 1])
            i += 2
        elif tokens[i] == "-" and i + 1 < len(tokens):
            try:
                float(tokens[i + 1])
                fixed.append("-" + tokens[i + 1])
                i += 2
            except Exception:
                fixed.append(tokens[i])
                i += 1
        else:
            fixed.append(tokens[i])
            i += 1
    tokens = fixed

    val_idx = None
    for idx in reversed(range(len(tokens))):
        if is_float(tokens[idx]):
            val_idx = idx
            break

    if val_idx is None:
        return " ".join(tokens), None
    return " ".join(tokens[:val_idx]), float(tokens[val_idx])


def normalize_z(v: float, mean: float, std: float) -> float:
    return (v - mean) / (std + EPS) if std else 0.0


# =========================================================
# PASS 1 — compute stats from training data
# =========================================================

def _parse_header_stats(header: str, age_values: list):
    """Collect age values from the static header; return list of static keys seen."""
    static_keys = []
    for p in (x.strip() for x in header.split("|")):
        tokens = p.split()
        if len(tokens) < 2:
            continue
        etype = tokens[0].lower()
        if etype == "age":
            try:
                age_values.append(float(tokens[1]))
                static_keys.append(("static", "AGE"))
            except Exception:
                pass
        elif etype == "gender":
            static_keys.append(("static", f"GENDER_{tokens[1].upper()}"))
        elif etype == "race":
            static_keys.append(("static", f"RACE_{'_'.join(tokens[1:]).upper()}"))
    return static_keys


def compute_stats(train_src_path: str, tokenizer) -> list:
    """
    Pass 1: scan all training sequences and return a list of stat entries.

    Returns a list of dicts:
      {event_type, code_name, code_id, mean, std, count}
    """
    print(f"\n[Pass 1] Loading {train_src_path} …")
    ds = load_from_disk(train_src_path)
    print(f"[Pass 1] {len(ds):,} ICU stays to scan …")

    lab_values  = defaultdict(list)   # normalized lab name → [raw values]
    event_counts = defaultdict(int)   # (event_type, name) → count
    age_values  = []

    for example in tqdm(ds, desc="Pass 1 scan", ncols=100):
        text = tokenizer.decode(example["tokens"])
        header, body = extract_header_and_body(text)

        # --- static features ---
        for key in _parse_header_stats(header, age_values):
            event_counts[key] += 1

        # --- time-series events ---
        for ev_str in decode_body_to_events(body):
            parsed = parse_event_text(ev_str)
            rest = parsed["rest_tokens"]
            if not rest:
                continue
            etype = rest[0].lower()

            if etype == LAB_EVENT_TYPE:
                raw_name, raw_value = parse_lab_event(rest)
                canon_name, _ = match_lab(raw_name)
                if canon_name is None:
                    continue
                key = (LAB_EVENT_TYPE, canon_name)
                event_counts[key] += 1
                if raw_value is not None:
                    lab_values[canon_name].append(raw_value)
            else:
                name = normalize_name(" ".join(rest[1:]))
                if not name:
                    continue
                key = (etype, name)
                event_counts[key] += 1

    # --- build stat entries ---
    entries = []
    code_id = 0

    # static AGE (continuous)
    if age_values:
        mu  = sum(age_values) / len(age_values)
        var = sum((v - mu) ** 2 for v in age_values) / len(age_values)
        std = math.sqrt(var)
        entries.append({
            "event_type": "static",
            "code_name":  "AGE",
            "code_id":    code_id,
            "mean":       mu,
            "std":        std,
            "count":      event_counts[("static", "AGE")],
        })
        code_id += 1

    # other static (categorical)
    for (etype, name), count in sorted(event_counts.items()):
        if etype != "static" or name == "AGE":
            continue
        entries.append({
            "event_type": etype,
            "code_name":  name,
            "code_id":    code_id,
            "mean":       None,
            "std":        None,
            "count":      count,
        })
        code_id += 1

    # lab events (continuous) — iterate in LAB_MAP order for stable code_ids
    for name in LAB_MAP:
        key = (LAB_EVENT_TYPE, name)
        if key not in event_counts:
            continue
        count = event_counts[key]
        vals  = lab_values.get(name, [])
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
        clipped = arr[(arr >= lo) & (arr <= hi)]
        if len(clipped) == 0:
            clipped = arr
        mu  = float(np.mean(clipped))
        std = float(np.std(clipped))
        entries.append({
            "event_type": LAB_EVENT_TYPE,
            "code_name":  name,
            "code_id":    code_id,
            "mean":       mu,
            "std":        std,
            "unit":       LAB_MAP[name][1],
            "count":      count,
        })
        code_id += 1

    # all other event types (categorical / binary)
    for (etype, name), count in sorted(event_counts.items()):
        if etype in ("static", LAB_EVENT_TYPE):
            continue
        entries.append({
            "event_type": etype,
            "code_name":  name,
            "code_id":    code_id,
            "mean":       None,
            "std":        None,
            "count":      count,
        })
        code_id += 1

    print(f"[Pass 1] {code_id} unique event codes found")
    lab_n = sum(1 for e in entries if e["event_type"] == LAB_EVENT_TYPE)
    print(f"[Pass 1]   {lab_n} lab codes")
    return entries


# =========================================================
# CODE MAP  (built from stats list)
# =========================================================

def build_code_map(stats: list):
    code_map     = {}
    lab_name_map = {}
    for entry in stats:
        key = (entry["event_type"], entry["code_name"])
        code_map[key] = entry
        if entry["event_type"] == LAB_EVENT_TYPE:
            lab_name_map[entry["code_name"]] = entry
            lab_name_map[normalize_name(entry["code_name"])] = entry
    return code_map, lab_name_map


def load_stats(path: str):
    with open(path) as f:
        return json.load(f)


def save_stats(stats: list, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[Pass 1] Stats saved → {path}")


# =========================================================
# CODE ENTRY LOOKUP
# =========================================================

def get_code_entry(raw_name: str, code_map, lab_name_map):
    name = normalize_name(raw_name)
    if name in lab_name_map:
        return lab_name_map[name]
    for cname, entry in lab_name_map.items():
        if cname in name:
            return entry
    return None


# =========================================================
# STATIC FEATURE ENCODING  (shared by sequence and test paths)
# =========================================================

def encode_static_features(header: str, code_map):
    codes, vals, times = [], [], []
    for p in (x.strip() for x in header.split("|")):
        tokens = p.split()
        if len(tokens) < 2:
            continue
        etype = tokens[0].lower()
        if etype == "age":
            key = ("static", "AGE")
            if key not in code_map:
                continue
            try:
                raw_age = float(tokens[1])
            except Exception:
                continue
            entry = code_map[key]
            codes.append(entry["code_id"])
            vals.append(normalize_z(raw_age, entry["mean"], entry["std"]))
            times.append(-1.0)
        elif etype == "gender":
            key = ("static", f"GENDER_{tokens[1].upper()}")
            if key in code_map:
                entry = code_map[key]
                codes.append(entry["code_id"])
                vals.append(0.0)
                times.append(-1.0)
        elif etype == "race":
            key = ("static", f"RACE_{'_'.join(tokens[1:]).upper()}")
            if key in code_map:
                entry = code_map[key]
                codes.append(entry["code_id"])
                vals.append(0.0)
                times.append(-1.0)
    return codes, vals, times


# =========================================================
# PASS 2A — sliding-window encoding for train / val
# =========================================================

def _process_sequence(tokens_ids, tokenizer, code_map, lab_name_map):
    """Yield one prediction record per lab event in a full ICU sequence."""
    text = tokenizer.decode(tokens_ids)
    header, body = extract_header_and_body(text)

    events = decode_body_to_events(body)
    parsed = [parse_event_text(e) for e in events]
    if not parsed:
        return

    t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
    t0    = t_abs[0]

    dt_log = [0.0]
    for i in range(1, len(t_abs)):
        dt_log.append(float(np.log1p(t_abs[i] - t_abs[i - 1])))

    s_codes, s_vals, s_times = encode_static_features(header, code_map)
    ctx_codes = list(s_codes)
    ctx_vals  = list(s_vals)
    ctx_times = list(s_times)

    for ev, t, dlog in zip(parsed, t_abs, dt_log):
        rest = ev["rest_tokens"]
        if not rest:
            continue
        etype = rest[0].lower()

        if etype == LAB_EVENT_TYPE:
            raw_name, raw_value = parse_lab_event(rest)
            canon_name, _ = match_lab(raw_name)
            if canon_name is None or raw_value is None:
                continue
            entry = code_map.get((LAB_EVENT_TYPE, canon_name))
            if entry is None:
                continue

            if ctx_codes:
                yield {
                    "codes":        np.array(ctx_codes, dtype=np.int32),
                    "values":       np.array(ctx_vals,  dtype=np.float32),
                    "times":        np.array(ctx_times, dtype=np.float32),
                    "target_code":  np.int32(entry["code_id"]),
                    "target_value": np.float32(raw_value),
                    "target_time":  np.int32(t - t0),
                }

            ctx_codes.append(entry["code_id"])
            ctx_vals.append(normalize_z(raw_value, entry["mean"], entry["std"]))
            ctx_times.append(dlog)

        else:
            name = normalize_name(" ".join(rest[1:]))
            key  = (etype, name)
            if key not in code_map:
                continue
            entry = code_map[key]
            ctx_codes.append(entry["code_id"])
            ctx_vals.append(0.0)
            ctx_times.append(dlog)


# Globals for forked workers (set in main before any map/generator calls)
_tokenizer    = None
_code_map     = None
_lab_name_map = None


def _gen_sequence_split(source_path: str):
    """Generator: yields one prediction record per lab event per ICU stay."""
    src = load_from_disk(source_path)
    for ex in tqdm(src, desc="expand", ncols=100):
        yield from _process_sequence(ex["tokens"], _tokenizer, _code_map, _lab_name_map)


# =========================================================
# PASS 2B — 1:1 encoding for test split
# =========================================================

def _process_test_example(example):
    text = _tokenizer.decode(example["prompt_tokens"])
    header, body = extract_header_and_body(text)

    events = decode_body_to_events(body)
    parsed = [parse_event_text(e) for e in events]
    if not parsed:
        return None

    t_abs = [time_tokens_to_minutes(e["time_tokens"]) for e in parsed]
    t0    = t_abs[0]

    dt = [0] + [t_abs[i] - t_abs[i - 1] for i in range(1, len(t_abs))]

    codes, vals, times = encode_static_features(header, _code_map)

    for ev, delta in zip(parsed, dt):
        rest = ev["rest_tokens"]
        if not rest:
            continue
        etype = rest[0].lower()

        if etype == LAB_EVENT_TYPE:
            raw_name, raw = parse_lab_event(rest)
            canon_name, _ = match_lab(raw_name)
            if canon_name is None or raw is None:
                continue
            entry = _code_map.get((LAB_EVENT_TYPE, canon_name))
            if entry is None:
                continue
            codes.append(entry["code_id"])
            vals.append(normalize_z(raw, entry["mean"], entry["std"]))
            times.append(float(np.log1p(delta)))
        else:
            name = normalize_name(" ".join(rest[1:]))
            key  = (etype, name)
            if key not in _code_map:
                continue
            entry = _code_map[key]
            codes.append(entry["code_id"])
            vals.append(0.0)
            times.append(float(np.log1p(delta)))

    if not codes:
        return None

    lab_text = _tokenizer.decode(example["lab_tokens"])
    parsed_target = parse_event_text(lab_text)
    t_target  = time_tokens_to_minutes(parsed_target["time_tokens"]) - t0
    raw_name, raw_value = parse_lab_event(parsed_target["rest_tokens"])
    canon_name, _ = match_lab(raw_name)
    if canon_name is None or raw_value is None:
        return None
    entry = _code_map.get((LAB_EVENT_TYPE, canon_name))
    if entry is None:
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


def _map_test(example):
    out = _process_test_example(example)
    if out is None:
        return {
            "_valid":       False,
            "codes":        np.array([], dtype=np.int32),
            "values":       np.array([], dtype=np.float32),
            "times":        np.array([], dtype=np.float32),
            "target_code":  np.int32(-1),
            "target_value": np.float32(0.0),
            "target_time":  np.int32(0),
            "icu_id":       "",
        }
    out["_valid"] = True
    return out


# =========================================================
# BUILD HELPERS
# =========================================================

def build_sequence_split(src_path: str, out_path: str, label: str):
    # Count stays for the log message before the generator consumes the dataset
    src = load_from_disk(src_path)
    n_stays = len(src)
    del src
    print(f"\n[{label}] {n_stays:,} ICU stays → sliding-window expansion …")

    # Dataset.from_generator correctly handles 1:N (many examples per ICU stay)
    # without the batched-map / remove_columns interaction bug.
    ds = Dataset.from_generator(
        _gen_sequence_split,
        gen_kwargs={"source_path": src_path},
    )

    os.makedirs(out_path, exist_ok=True)
    print(f"[{label}] {len(ds):,} examples → {out_path}")
    ds.save_to_disk(out_path)
    print(f"[{label}] saved.")


def build_test_split(src_path: str, out_path: str):
    print(f"\n[test] Loading {src_path} …")
    src = load_from_disk(src_path)
    print(f"[test] {len(src):,} rows …")

    ds = src.map(_map_test, num_proc=NUM_PROC,
                 remove_columns=src.column_names, desc="test")
    ds = ds.filter(lambda x: x["_valid"], num_proc=NUM_PROC, desc="test filter")
    ds = ds.remove_columns(["_valid"])

    os.makedirs(out_path, exist_ok=True)
    print(f"[test] {len(ds):,} examples → {out_path}")
    ds.save_to_disk(out_path)
    print("[test] saved.")


# =========================================================
# H5-BASED FULL-STAY PIPELINE (no context-window crop)
# =========================================================

def _decode_h5_row(v):
    return v.decode() if isinstance(v, bytes) else v


def compute_stats_from_h5(h5_path: str, cohort_path: str, stayid_key: str) -> list:
    """Pass 1 equivalent: compute event code stats directly from H5 training data."""
    cohort = pd.read_csv(cohort_path)
    train_ids = set(cohort[cohort["split_42"] == "train"][stayid_key].astype(str).values)

    lab_values   = defaultdict(list)
    event_counts = defaultdict(int)
    age_values   = []

    with h5py.File(h5_path, "r") as f:
        ehr_grp  = f["ehr"]
        stay_ids = [sid for sid in ehr_grp.keys() if sid in train_ids]
        print(f"[Pass 1 H5] {len(stay_ids):,} training stays …")
        for icu_id in tqdm(stay_ids, desc="Pass 1 H5 scan", ncols=100):
            ehr = ehr_grp[icu_id]
            # demographics
            base_info = _decode_h5_row(ehr["base_info"][()]) if "base_info" in ehr else ""
            for part in base_info.split("|"):
                toks = part.strip().split()
                if len(toks) < 2:
                    continue
                et = toks[0].lower()
                if et == "age":
                    try:
                        age_values.append(float(toks[1]))
                        event_counts[("static", "AGE")] += 1
                    except ValueError:
                        pass
                elif et == "gender":
                    event_counts[("static", f"GENDER_{toks[1].upper()}")] += 1
                elif et == "race":
                    event_counts[("static", f"RACE_{'_'.join(toks[1:]).upper()}")] += 1

            tablenames = [_decode_h5_row(t) for t in ehr["tablename"][:]]
            itemnames  = [_decode_h5_row(t) for t in ehr["itemname"][:]]
            vals       = [_decode_h5_row(t) for t in ehr["value"][:]] if "value" in ehr else [""] * len(tablenames)

            for tname, iname, val_str in zip(tablenames, itemnames, vals):
                if tname == LAB_EVENT_TYPE:
                    canon_name, _ = match_lab(iname)
                    if canon_name is None:
                        continue
                    event_counts[(LAB_EVENT_TYPE, canon_name)] += 1
                    if val_str not in ("", "nan", "None"):
                        try:
                            lab_values[canon_name].append(float(val_str))
                        except ValueError:
                            pass
                else:
                    name = normalize_name(iname)
                    if name:
                        event_counts[(tname, name)] += 1

    # build stat entries (same order as compute_stats)
    entries  = []
    code_id  = 0

    if age_values:
        mu  = sum(age_values) / len(age_values)
        std = math.sqrt(sum((v - mu) ** 2 for v in age_values) / len(age_values))
        entries.append({"event_type": "static", "code_name": "AGE", "code_id": code_id,
                        "mean": mu, "std": std, "count": event_counts[("static", "AGE")]})
        code_id += 1

    for (etype, name), count in sorted(event_counts.items()):
        if etype != "static" or name == "AGE":
            continue
        entries.append({"event_type": etype, "code_name": name, "code_id": code_id,
                        "mean": None, "std": None, "count": count})
        code_id += 1

    for name in LAB_MAP:
        key = (LAB_EVENT_TYPE, name)
        if key not in event_counts:
            continue
        vals_list = lab_values.get(name, [])
        if not vals_list:
            continue
        arr    = np.array(vals_list, dtype=np.float64)
        lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
        clipped = arr[(arr >= lo) & (arr <= hi)]
        if len(clipped) == 0:
            clipped = arr
        entries.append({"event_type": LAB_EVENT_TYPE, "code_name": name, "code_id": code_id,
                        "mean": float(np.mean(clipped)), "std": float(np.std(clipped)),
                        "unit": LAB_MAP[name][1], "count": event_counts[key]})
        code_id += 1

    for (etype, name), count in sorted(event_counts.items()):
        if etype in ("static", LAB_EVENT_TYPE):
            continue
        entries.append({"event_type": etype, "code_name": name, "code_id": code_id,
                        "mean": None, "std": None, "count": count})
        code_id += 1

    print(f"[Pass 1 H5] {code_id} unique event codes found")
    return entries


def _process_h5_stay(icu_id: str, ehr, code_map: dict, data: str) -> list:
    """Yield one TS record per reference-range lab event in a full ICU stay (no crop)."""
    ref_fn = _rr_lookup_eicu if data == "eicu" else _rr_lookup

    tablenames = [_decode_h5_row(t) for t in ehr["tablename"][:]]
    itemnames  = [_decode_h5_row(t) for t in ehr["itemname"][:]]
    times_raw  = [_decode_h5_row(t) for t in ehr["time"][:]]
    vals_raw   = [_decode_h5_row(t) for t in ehr["value"][:]] if "value" in ehr else [""] * len(tablenames)
    base_info  = _decode_h5_row(ehr["base_info"][()]) if "base_info" in ehr else ""

    # Convert times to absolute minutes
    if data == "eicu":
        t_abs = [float(t) for t in times_raw]
    else:
        dts = []
        for t in times_raw:
            try:
                dts.append(_dt.fromisoformat(t))
            except Exception:
                dts.append(None)
        t0 = next((d for d in dts if d is not None), None)
        t_abs = [(d - t0).total_seconds() / 60 if d is not None else 0.0 for d in dts]

    ctx_codes, ctx_vals, ctx_times = encode_static_features(base_info, code_map)

    results = []
    for i, (tname, iname) in enumerate(zip(tablenames, itemnames)):
        val_str = vals_raw[i]
        t_i     = t_abs[i]
        dt      = max(t_i - t_abs[i - 1], 0.0) if i > 0 else 0.0

        if tname == LAB_EVENT_TYPE:
            canon_name, _ = match_lab(iname)
            if canon_name is None:
                continue
            entry = code_map.get((LAB_EVENT_TYPE, canon_name))
            if entry is None:
                continue

            raw_value = None
            if val_str not in ("", "nan", "None"):
                try:
                    raw_value = float(val_str)
                except ValueError:
                    pass
            if raw_value is None:
                continue

            # Only emit as prediction target if lab has a reference range
            if ref_fn(canon_name) is not None and ctx_codes:
                target_time_enc = float(np.log1p(t_i))
                results.append({
                    "codes":        np.array(ctx_codes + [entry["code_id"]], dtype=np.int32),
                    "values":       np.array(ctx_vals  + [0.0],             dtype=np.float32),
                    "times":        np.array(ctx_times + [target_time_enc], dtype=np.float32),
                    "query_idx":    len(ctx_codes),
                    "target_code":  np.int32(entry["code_id"]),
                    "target_value": np.float32(raw_value),
                    "icu_id":       str(icu_id),
                })

            ctx_codes.append(entry["code_id"])
            ctx_vals.append(normalize_z(raw_value, entry["mean"], entry["std"]))
            ctx_times.append(float(np.log1p(dt)))
        else:
            name = normalize_name(iname)
            key  = (tname, name)
            if key not in code_map:
                continue
            entry = code_map[key]
            ctx_codes.append(entry["code_id"])
            ctx_vals.append(0.0)
            ctx_times.append(float(np.log1p(dt)))

    return results


def build_split_from_h5(split: str, h5_path: str, cohort_path: str, stayid_key: str,
                         code_map: dict, out_path: str, data: str):
    """Build a full-stay TS dataset for any split directly from H5 (no context-window crop).

    split: "train" | "valid" | "test"
    Only reference-range labs appear as prediction targets.
    Uses a generator to avoid PyArrow int32 overflow on large datasets.
    """
    cohort    = pd.read_csv(cohort_path)
    split_ids = set(cohort[cohort["split_42"] == split][stayid_key].astype(str).values)

    def _gen():
        with h5py.File(h5_path, "r") as f:
            ehr_grp  = f["ehr"]
            stay_ids = [sid for sid in ehr_grp.keys() if sid in split_ids]
            print(f"[{split} H5] {len(stay_ids):,} stays …")
            for icu_id in tqdm(stay_ids, desc=f"{split} from H5", ncols=100):
                yield from _process_h5_stay(icu_id, ehr_grp[icu_id], code_map, data)

    cache_dir = os.path.join(os.path.dirname(out_path), ".hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ds = Dataset.from_generator(_gen, cache_dir=cache_dir)
    os.makedirs(out_path, exist_ok=True)
    ds.save_to_disk(out_path)
    print(f"[{split} H5] {len(ds):,} examples → {out_path}")


# =========================================================
# INPUT VALIDATION
# =========================================================

def _check_inputs():
    """Load a single row from each source and print column/type info."""
    checks = [
        ("train", TRAIN_SRC, ["icu_id", "tokens", "types"]),
        ("valid", VAL_SRC,   ["icu_id", "tokens", "types"]),
        ("test",  TEST_SRC,  ["icu_id", "prompt_tokens", "lab_tokens", "lab_value"]),
    ]
    ok = True
    for label, path, required_cols in checks:
        try:
            ds = load_from_disk(path)
        except Exception as e:
            print(f"  [ERROR] cannot load {label}: {e}")
            ok = False
            continue
        ex = ds[0]
        print(f"  {label}: {len(ds):,} rows  cols={ds.column_names}")
        for k, v in ex.items():
            if isinstance(v, list):
                print(f"    {k}: list[{len(v)}]  dtype={type(v[0]).__name__ if v else 'empty'}")
            else:
                print(f"    {k}: {type(v).__name__} = {repr(v)[:60]}")
        missing = [c for c in required_cols if c not in ds.column_names]
        if missing:
            print(f"  [ERROR] {label} missing required columns: {missing}")
            ok = False
        del ds
    if not ok:
        raise RuntimeError("Input dataset check failed — see errors above.")
    print("  All inputs OK.\n")


# =========================================================
# MAIN
# =========================================================

def main():
    global _tokenizer, _code_map, _lab_name_map
    global LAB_MAP, VALID_LABS, LAB_EVENT_TYPE, _LAB_ALIASES
    global TRAIN_SRC, VAL_SRC, TEST_SRC, TOKENIZER_PATH, OUT_DIR
    global STATS_PATH, TRAIN_OUT, VAL_OUT, TEST_OUT

    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     choices=["mimic", "eicu"], default="mimic",
                        help="Which dataset to process (default: mimic)")
    parser.add_argument("--train",    action="store_true", help="Generate train_hf only")
    parser.add_argument("--val",      action="store_true", help="Generate val_hf only")
    parser.add_argument("--test",     action="store_true", help="Generate test_hf only")
    parser.add_argument("--stats",    action="store_true", help="Run Pass 1 (stats) only")
    parser.add_argument("--no-stats", action="store_true",
                        help="Skip Pass 1 — reuse existing stats file (must already exist)")
    parser.add_argument("--from-h5",  action="store_true",
                        help="Build full-stay TS dataset directly from H5 (no context-window crop)")
    parser.add_argument("--src-seq-len", type=int, default=4096,
                        help="Context window used during LabTOP preprocessing (default: 4096). "
                             "Controls which train_dataset_<N> folder is read as source.")
    args = parser.parse_args()
    run_all = not (args.train or args.val or args.test or args.stats)

    # ---- Apply dataset config ----
    cfg = DATASET_CONFIGS[args.data]
    _seq = args.src_seq_len
    # replace 4096 suffix with the requested seq len in src paths
    TRAIN_SRC       = cfg["train_src"].replace("_4096", f"_{_seq}")
    VAL_SRC         = cfg["val_src"].replace("_4096", f"_{_seq}")
    TEST_SRC        = cfg["test_src"].replace("_4096", f"_{_seq}")
    TOKENIZER_PATH  = cfg["tokenizer"]
    _seq_tag        = f"_{_seq}" if _seq != 4096 else ""
    OUT_DIR         = cfg["out_dir"] + _seq_tag
    LAB_EVENT_TYPE  = cfg["lab_event_type"]
    LAB_MAP         = cfg["lab_map"]
    VALID_LABS      = set(LAB_MAP.keys())
    _LAB_ALIASES    = cfg["lab_aliases"]
    STATS_PATH      = OUT_DIR + "/event_code_stats.json"
    TRAIN_OUT       = OUT_DIR + "/train_hf"
    VAL_OUT         = OUT_DIR + "/val_hf"
    TEST_OUT        = OUT_DIR + "/test_hf"
    print(f"Dataset: {args.data}  |  lab_event_type: {LAB_EVENT_TYPE}  |  {len(LAB_MAP)} labs")

    os.makedirs(OUT_DIR, exist_ok=True)

    # =========================================================
    # H5 PATH (full-stay pipeline)
    # =========================================================
    if args.from_h5:
        h5_path       = cfg["h5_path"]
        cohort_path   = cfg["cohort_path"]
        stayid_key    = cfg["stayid_key"]
        h5_stats_path = OUT_DIR + "/event_code_stats_full.json"
        h5_train_out  = OUT_DIR + "/ts_train_dataset_full"
        h5_val_out    = OUT_DIR + "/ts_val_dataset_full"
        h5_test_out   = OUT_DIR + "/ts_test_dataset_full"

        # ---- stats from H5 ----
        if not args.no_stats:
            stats = compute_stats_from_h5(h5_path, cohort_path, stayid_key)
            save_stats(stats, h5_stats_path)
            print(f"[H5] Stats saved → {h5_stats_path}")
        else:
            if not os.path.exists(h5_stats_path):
                raise FileNotFoundError(f"--no-stats but {h5_stats_path} not found")
            print(f"[H5] Loading stats …", flush=True)
            stats = load_stats(h5_stats_path)
            print(f"[H5] Reusing stats → {h5_stats_path}", flush=True)

        if args.stats:
            print("Stats-only run complete.")
            return

        print(f"[H5] Building code_map …", flush=True)
        code_map, _ = build_code_map(stats)
        print(f"[H5] code_map built ({len(code_map)} entries)", flush=True)

        # ---- splits from H5 (no crop, reference labs only as targets) ----
        if run_all or args.train:
            build_split_from_h5("train", h5_path, cohort_path, stayid_key,
                                 code_map, h5_train_out, args.data)
        if run_all or args.val:
            build_split_from_h5("valid", h5_path, cohort_path, stayid_key,
                                 code_map, h5_val_out, args.data)
        if run_all or args.test:
            build_split_from_h5("test", h5_path, cohort_path, stayid_key,
                                 code_map, h5_test_out, args.data)

        print(f"\n=== H5 pipeline done ===")
        print(f"  stats → {h5_stats_path}")
        if run_all or args.train:
            print(f"  train → {h5_train_out}")
        if run_all or args.val:
            print(f"  val   → {h5_val_out}")
        if run_all or args.test:
            print(f"  test  → {h5_test_out}")
        return

    # =========================================================
    # STANDARD PIPELINE (tokenizer-based, 4096-token crop)
    # =========================================================

    # ---- Verify input files before doing any work ----
    print("Checking input datasets …")
    _check_inputs()

    print("Loading tokenizer …")
    _tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

    # ---- Pass 1: compute or load stats ----
    skip_stats = args.no_stats or (not run_all and not args.stats)
    if skip_stats:
        if not os.path.exists(STATS_PATH):
            raise FileNotFoundError(
                f"--no-stats requested but stats file not found: {STATS_PATH}\n"
                f"Run without --no-stats first to generate it."
            )
        print(f"[Pass 1] Skipping — reusing {STATS_PATH}")
        stats = load_stats(STATS_PATH)
    else:
        stats = compute_stats(TRAIN_SRC, _tokenizer)
        save_stats(stats, STATS_PATH)

    if args.stats:
        print("Stats-only run complete.")
        return

    _code_map, _lab_name_map = build_code_map(stats)
    print(f"Code map: {len(_code_map)} entries, {len(set(id(v) for v in _lab_name_map.values()))} lab names")

    # ---- Pass 2: generate datasets ----
    if run_all or args.train:
        build_sequence_split(TRAIN_SRC, TRAIN_OUT, "train")

    if run_all or args.val:
        build_sequence_split(VAL_SRC, VAL_OUT, "val")

    if run_all or args.test:
        build_test_split(TEST_SRC, TEST_OUT)

    print("\n=== All done ===")
    print(f"  stats   → {STATS_PATH}")
    if run_all or args.train:
        print(f"  train   → {TRAIN_OUT}")
    if run_all or args.val:
        print(f"  val     → {VAL_OUT}")
    if run_all or args.test:
        print(f"  test    → {TEST_OUT}")


if __name__ == "__main__":
    main()
