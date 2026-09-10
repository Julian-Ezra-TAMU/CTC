"""
probe_interactions.py

Perturbation analysis for lab-to-lab relationships in TSClassifierModel.

For each target lab, find N test samples where the target is normal and all
context labs appear in the patient history. For each sample, jointly modify
all context labs to extreme values (push_low / push_high) and measure whether
the model predicts the expected direction.

Statistical tests per scenario:
  - One-sample t-test: mean p(correct class) vs 1/3 (chance)
  - Binomial test: n_correct / n vs p=1/3, one-sided (greater)

Usage:
    python scripts/probe_interactions.py --data mimic
    python scripts/probe_interactions.py --data mimic --n-samples 500
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os, json, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from scipy import stats as scipy_stats

from core.models.ts_model import TSClassifierModel
from core.data.ts_collate import TSCollator

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--data",      choices=["mimic", "eicu"], default="mimic")
p.add_argument("--ckpt",      default="", help="Path to best_model.pt (auto-detected if empty)")
p.add_argument("--n-samples", type=int, default=5, help="Samples per interaction")
p.add_argument("--seed",      type=int, default=0)
args = p.parse_args()

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH      = 64
CLASS_NAMES = ["low", "normal", "high"]

# ── paths ─────────────────────────────────────────────────────────────────────
_DIRS = {
    "mimic": f"{DATA_ROOT}/mimic/updated",
    "eicu":  f"{DATA_ROOT}/eicu/updated",
}
DIR        = _DIRS[args.data]
TEST_DATA  = f"{DIR}/ts_test_dataset_full_maxlen2048"
STATS_PATH = f"{DIR}/event_code_stats_full.json"
CKPT_BASE  = f"{OUTPUT_ROOT}/labtop/ts_classifier/{args.data}"
SAVE_JSON  = f"{OUTPUT_ROOT}/labtop/probe_interactions_{args.data}.json"
os.makedirs(os.path.dirname(SAVE_JSON), exist_ok=True)

# ── auto-detect checkpoint ────────────────────────────────────────────────────
if not args.ckpt:
    import glob
    candidates = sorted(glob.glob(f"{CKPT_BASE}/clf_dim256_h2_l2_*maxlen2048*/best_model.pt"))
    if not candidates:
        raise FileNotFoundError(f"No maxlen2048 checkpoint found under {CKPT_BASE}")
    best, best_acc = candidates[0], 0.0
    for c in candidates:
        acc = torch.load(c, map_location="cpu").get("val_acc", 0.0)
        if acc > best_acc:
            best, best_acc = c, acc
    args.ckpt = best
    print(f"[auto] using checkpoint: {args.ckpt}  (val_acc={best_acc:.4f})")

# ── load stats ────────────────────────────────────────────────────────────────
with open(STATS_PATH) as f:
    stats = json.load(f)
code_info  = {s["code_id"]: s for s in stats}
name_to_id = {s["code_name"]: s["code_id"] for s in stats}
num_codes  = len(stats)

def _id(name):
    cid = name_to_id.get(name)
    if cid is None:
        raise KeyError(f"Code not found: {name!r}")
    return cid

def _zscore(raw_val, code_id):
    info = code_info[code_id]
    mu, std = info.get("mean") or 0.0, info.get("std") or 1.0
    return (raw_val - mu) / (std + 1e-6)

# ── reference ranges (MIMIC) ─────────────────────────────────────────────────
REF = {
    "ph":               (7.35,   7.45),
    "bicarbonate":      (22.0,   29.0),
    "pco2":             (35.0,   45.0),
    "creatinine":       (0.665,  1.195),
    "urea nitrogen":    (7.0,    22.5),
    "hemoglobin":       (13.15,  16.4),
    "hematocrit":       (38.4,   47.3),
    "calcium, total":   (8.5,    10.5),
    "phosphate":        (2.5,    4.5),
    "glucose":          (70.0,   125.0),
    "ptt":              (25.0,   35.0),
    "potassium":        (3.5,    5.2),
    "sodium":           (136.0,  145.0),
    "chloride":         (98.0,   107.0),
    "albumin":          (3.5,    5.0),
    "lactate":          (0.5,    2.0),
    "red blood cells":  (4.2,    5.8),
    "pt":               (11.0,   13.5),
    "inr ( pt )":       (0.9,    1.1),
    "base excess":                        (-2.0,   2.0),
    "magnesium":                          (1.7,    2.2),
    "white blood cells":                  (4.5,    11.0),
    "temperature":                        (36.0,   37.5),
    "mcv":                                (80.0,   100.0),
    "mch":                                (27.0,   32.0),
    "rdw":                                (11.5,   14.5),
    "bilirubin, total":                   (0.1,    1.2),
    "alanine aminotransferase ( alt )":   (7.0,    56.0),
    "asparate aminotransferase ( ast )":  (10.0,   40.0),
    "lactate dehydrogenase ( ld )":       (140.0,  280.0),
    "free calcium":                       (1.15,   1.35),
    "anion gap":                          (8.0,    12.0),
    "alkaline phosphatase":               (44.0,   147.0),
    "platelet count":                     (150.0,  400.0),
    "po2":                                (75.0,   100.0),
    "oxygen saturation":                  (95.0,   100.0),
    "lymphocytes":                        (1.0,    4.8),
    "rdw - sd":                           (37.0,   54.0),
    "mchc":                               (31.5,   35.7),
    "calculated total co2":               (23.0,   29.0),
    # eICU-specific names
    "paco2":             (35.0,   45.0),
    "pao2":              (75.0,  100.0),
    "o2 sat":            (95.0,  100.0),
    "hgb":               (13.15,  16.4),
    "hct":               (38.4,   47.3),
    "rbc":               (4.2,    5.8),
    "bun":               (7.0,    22.5),
    "calcium":           (8.5,   10.5),
    "total bilirubin":   (0.1,    1.2),
    "alt":               (7.0,    56.0),
    "ast":               (10.0,   40.0),
    "alkaline phos.":    (44.0,  147.0),
    "pt - inr":          (0.9,    1.1),
    "wbc x 1000":        (4.5,   11.0),
    "platelets x 1000":  (150.0, 400.0),
    "polys":             (1.8,    7.7),
    "mpv":               (7.5,   12.5),
    "bedside glucose":   (70.0,  125.0),
    "total protein":     (6.3,    8.2),
    "hco3":              (22.0,   29.0),
    "monos":             (0.2,    1.0),
    "eos":               (0.0,    0.5),
    "basos":             (0.0,    0.1),
}

def _perturb_values(name):
    lo, hi = REF[name]
    span = hi - lo
    # abnormal-but-possible: 1 full range-span outside reference limits
    low_val  = lo - span
    high_val = hi + span
    # physiological hard caps for specific labs
    _caps = {
        "hemoglobin":    (2.0,  22.0),
        "hematocrit":    (10.0, 65.0),
        "ph":            (6.8,   7.8),
        "sodium":        (110.0, 170.0),
        "potassium":     (1.5,   9.0),
        "glucose":       (20.0,  600.0),
        "oxygen saturation": (50.0, 100.0),
        "po2":           (20.0,  600.0),
        "o2 sat":        (50.0, 100.0),
        "pao2":          (20.0,  600.0),
        "paco2":         (10.0,  150.0),
        "hgb":           (2.0,   22.0),
        "hct":           (10.0,  65.0),
        "bedside glucose": (20.0, 600.0),
        "pt - inr":      (0.5,   10.0),
        "platelets x 1000": (5.0, 1000.0),
        "wbc x 1000":    (0.1,   100.0),
    }
    if name in _caps:
        cap_lo, cap_hi = _caps[name]
        low_val  = max(low_val,  cap_lo)
        high_val = min(high_val, cap_hi)
    return (
        low_val,            # clearly low, physiologically possible
        (lo + hi) / 2.0,    # normal midpoint
        high_val,           # clearly high, physiologically possible
    )

# ── interaction definitions ───────────────────────────────────────────────────
# (context_lab, direction, description)   direction: "same" | "inverse"
LAB_TARGETS_EICU = {
    # ── Acid-base ────────────────────────────────────────────────────────────
    "ph": [
        ("paco2",       "inverse", "PCO2 up → respiratory acidosis → pH down"),
        ("bicarbonate", "same",    "Bicarb is primary metabolic buffer for pH"),
        ("base excess", "same",    "Base excess mirrors metabolic pH status"),
        ("potassium",   "inverse", "Acidosis → K+ shifts out of cells → hyperkalemia"),
    ],
    "paco2": [
        ("ph",          "inverse", "pH and PCO2 inversely related (Henderson-Hasselbalch)"),
        ("bicarbonate", "same",    "Both CO2 forms rise together in hypoventilation"),
    ],
    "bicarbonate": [
        ("paco2",       "same",    "Both CO2 forms rise together in hypoventilation"),
        ("base excess", "same",    "Both reflect metabolic acid-base status"),
        ("chloride",    "inverse", "Chloride-bicarb reciprocal exchange"),
        ("creatinine",  "inverse", "AKI → creatinine up, bicarb down (metabolic acidosis)"),
    ],
    "base excess": [
        ("bicarbonate", "same",    "Both reflect metabolic acid-base; co-directional"),
        ("ph",          "same",    "Base excess mirrors metabolic pH status"),
    ],
    # ── Oxygenation ──────────────────────────────────────────────────────────
    "pao2": [
        ("o2 sat",      "same",    "PO2 and O2 saturation track together (oxyhemoglobin curve)"),
        ("hgb",         "same",    "Severe anemia → less O2 carrier → lower PO2"),
    ],
    "o2 sat": [
        ("pao2",        "same",    "PO2 and O2 saturation track together"),
        ("paco2",       "inverse", "Hypoventilation: paCO2 up, O2 sat down"),
    ],
    # ── Electrolytes ─────────────────────────────────────────────────────────
    "sodium": [
        ("chloride",    "same",    "Primary extracellular cation/anion; move together"),
        ("bicarbonate", "same",    "Hyperchloremic acidosis: sodium and bicarb co-vary"),
    ],
    "chloride": [
        ("sodium",      "same",    "Primary extracellular cation/anion; move together"),
        ("bicarbonate", "inverse", "Chloride-bicarb reciprocal exchange (saline acidosis)"),
    ],
    "potassium": [
        ("magnesium",   "same",    "Both depleted together (GI loss, diuretics)"),
        ("creatinine",  "same",    "AKI → creatinine up and hyperkalemia together"),
        ("glucose",     "inverse", "Insulin drives K+ into cells; hyperglycemia → K+ shifts out"),
        ("ph",          "inverse", "Acidosis → K+ shifts out of cells → hyperkalemia"),
    ],
    "magnesium": [
        ("potassium",   "same",    "Both depleted together (GI loss, diuretics)"),
    ],
    "calcium": [
        ("albumin",     "same",    "Albumin carries ~40% of Ca; low albumin → low total Ca"),
        ("phosphate",   "inverse", "PTH/vitamin D: Ca up → phosphate down (inverse product)"),
    ],
    "phosphate": [
        ("calcium",     "inverse", "PTH/vitamin D: Ca up → phosphate down (inverse product)"),
        ("creatinine",  "same",    "CKD/AKI: creatinine and phosphate both accumulate"),
    ],
    "anion gap": [
        ("sodium",      "inverse", "Hyponatremia can falsely lower anion gap"),
        ("bun",         "same",    "Uremia contributes to high anion gap acidosis"),
        ("albumin",     "inverse", "Hypoalbuminemia lowers anion gap"),
    ],
    # ── Renal ────────────────────────────────────────────────────────────────
    "creatinine": [
        ("bun",         "same",    "Both rise in AKI / decreased GFR"),
        ("potassium",   "same",    "AKI → creatinine up and hyperkalemia together"),
        ("phosphate",   "same",    "CKD/AKI: creatinine and phosphate both accumulate"),
        ("bicarbonate", "inverse", "AKI → creatinine up, bicarb down"),
    ],
    "bun": [
        ("creatinine",  "same",    "Both rise in AKI / decreased GFR"),
        ("anion gap",   "same",    "Uremia can contribute to high anion gap acidosis"),
    ],
    # ── Liver ────────────────────────────────────────────────────────────────
    "albumin": [
        ("calcium",         "same",    "Albumin carries ~40% of Ca; low albumin → low total Ca"),
        ("total bilirubin", "inverse", "Severe liver disease: albumin down, bilirubin up"),
        ("pt - inr",        "inverse", "Advanced liver disease: PT up as albumin down"),
    ],
    "total bilirubin": [
        ("albumin",         "inverse", "Liver failure: bilirubin up as albumin down"),
        ("alkaline phos.",  "same",    "Cholestasis → bilirubin and ALP rise together"),
    ],
    "alt": [
        ("ast",             "same",    "Both hepatocellular injury markers; rise together"),
        ("alkaline phos.",  "same",    "In cholestatic disease both rise"),
    ],
    "ast": [
        ("alt",             "same",    "Both hepatocellular injury markers; rise together"),
    ],
    "alkaline phos.": [
        ("alt",             "same",    "In cholestatic disease both rise"),
        ("total bilirubin", "same",    "Cholestasis → bilirubin and ALP rise together"),
    ],
    "pt - inr": [
        ("albumin",         "inverse", "Advanced liver disease: PT up as albumin down"),
    ],
    # ── CBC ──────────────────────────────────────────────────────────────────
    "hgb": [
        ("hct",             "same",    "Hct ≈ 3 × Hgb; inseparable"),
        ("rbc",             "same",    "RBC count co-directional with Hgb"),
        ("pao2",            "same",    "Severe anemia → less O2 carrier → lower PO2"),
    ],
    "hct": [
        ("hgb",             "same",    "Hct ≈ 3 × Hgb; inseparable"),
        ("mchc",            "inverse", "In iron deficiency: hematocrit falls, MCHC may fall"),
    ],
    "rbc": [
        ("hgb",             "same",    "Hemoglobin and RBC count co-directional"),
    ],
    "mcv": [
        ("mch",             "same",    "Larger cells (MCV up) carry more Hb (MCH up)"),
        ("rdw",             "same",    "Macrocytic anemias: MCV up with high variation (RDW up)"),
    ],
    "mch": [
        ("mcv",             "same",    "Larger cells (MCV up) carry more Hb (MCH up)"),
    ],
    "mchc": [
        ("hct",             "inverse", "In iron deficiency: hematocrit falls, MCHC may fall"),
    ],
    "rdw": [
        ("mcv",             "same",    "Macrocytic anemias: MCV up with high variation (RDW up)"),
    ],
    "wbc x 1000": [
        ("platelets x 1000","inverse", "In DIC / sepsis: WBC up, platelets consumed down"),
        ("lymphocytes",     "same",    "Lymphocytes are a component of WBC; co-directional"),
        ("polys",           "same",    "Neutrophilia drives WBC elevation in infection"),
    ],
    "platelets x 1000": [
        ("wbc x 1000",      "inverse", "In DIC: WBC up while platelets are consumed down"),
    ],
    "lymphocytes": [
        ("wbc x 1000",      "same",    "Lymphocytes are a component of WBC; co-directional"),
    ],
    "polys": [
        ("wbc x 1000",      "same",    "Neutrophilia drives WBC elevation in infection"),
    ],
    # ── Other ────────────────────────────────────────────────────────────────
    "glucose": [
        ("potassium",       "inverse", "Insulin drives both glucose and K+ into cells"),
    ],
}

LAB_TARGETS = {
    # ── pH (acid-base hub) ────────────────────────────────────────────────────
    "ph": [
        ("pco2",                 "inverse", "PCO2 up → respiratory acidosis → pH down"),
        ("bicarbonate",          "same",    "Bicarb is primary metabolic buffer for pH"),
        ("base excess",          "same",    "Base excess mirrors metabolic pH status"),
        ("calculated total co2", "same",    "Total CO2 rises with metabolic alkalosis"),
        ("lactate",              "inverse", "Lactic acidosis drives pH down"),
        ("potassium",            "inverse", "Acidosis → K+ shifts out of cells → hyperkalemia"),
        ("phosphate",            "inverse", "Acidosis → phosphate rises; alkalosis → phosphate falls"),
        ("free calcium",         "inverse", "Alkalosis → more Ca2+ bound to albumin → ionized Ca down"),
    ],
    # ── PCO₂ ─────────────────────────────────────────────────────────────────
    "pco2": [
        ("ph",                   "inverse", "pH and PCO2 inversely related (Henderson-Hasselbalch)"),
        ("calculated total co2", "same",    "Both CO2 forms rise together in hypoventilation"),
    ],
    # ── Bicarbonate ──────────────────────────────────────────────────────────
    "bicarbonate": [
        ("ph",                   "same",    "Bicarb rises with alkalosis, falls with acidosis"),
        ("calculated total co2", "same",    "Total CO2 ~ bicarb + dissolved CO2; co-directional"),
        ("base excess",          "same",    "Both reflect metabolic acid-base status"),
        ("sodium",               "same",    "Hyperchloremic acidosis: sodium drives bicarb changes"),
        ("chloride",             "inverse", "Chloride-bicarb reciprocal exchange (saline acidosis)"),
        ("creatinine",           "inverse", "AKI → creatinine up, bicarb down (metabolic acidosis)"),
    ],
    # ── Base Excess ───────────────────────────────────────────────────────────
    "base excess": [
        ("ph",          "same",    "Base excess mirrors metabolic pH status"),
        ("bicarbonate", "same",    "Both reflect metabolic acid-base; co-directional"),
        ("lactate",     "inverse", "Rising lactate consumes buffer, base excess falls"),
    ],
    # ── Calculated Total CO₂ ─────────────────────────────────────────────────
    "calculated total co2": [
        ("bicarbonate", "same",    "Total CO2 ~ bicarb + dissolved CO2; move together"),
        ("pco2",        "same",    "Both CO2 forms rise together in hypoventilation"),
        ("ph",          "same",    "Total CO2 rises with metabolic alkalosis"),
    ],
    # ── Lactate ───────────────────────────────────────────────────────────────
    "lactate": [
        ("ph",               "inverse", "Lactic acidosis drives pH down; high lactate = low pH"),
        ("white blood cells","same",    "Sepsis: both WBC and lactate tend to rise"),
    ],
    # ── PO₂ ──────────────────────────────────────────────────────────────────
    "po2": [
        ("oxygen saturation", "same", "PO2 and O2 sat track together on oxyhemoglobin curve"),
        ("hemoglobin",        "same", "Severe anemia → less O2 carrier → lower PO2"),
    ],
    # ── Oxygen Saturation ────────────────────────────────────────────────────
    "oxygen saturation": [
        ("po2",         "same",    "PO2 and O2 saturation track together (oxyhemoglobin curve)"),
    ],
    # ── Electrolytes ─────────────────────────────────────────────────────────
    "sodium": [
        ("chloride",    "same",    "Primary extracellular cation/anion; move together"),
        ("bicarbonate", "same",    "Hyperchloremic acidosis: sodium and bicarb co-vary"),
    ],
    "chloride": [
        ("sodium",      "same",    "Primary extracellular cation/anion; move together"),
        ("bicarbonate", "inverse", "Chloride-bicarb reciprocal exchange (saline acidosis)"),
    ],
    "potassium": [
        ("ph",          "inverse", "Acidosis → K+ shifts out of cells → hyperkalemia"),
        ("magnesium",   "same",    "Both depleted together (GI loss, diuretics)"),
        ("creatinine",  "same",    "AKI → creatinine up and hyperkalemia together"),
        ("glucose",     "inverse", "Insulin drives K+ into cells; hyperglycemia → K+ shifts out"),
    ],
    "magnesium": [
        ("potassium",   "same",    "Both depleted together (GI loss, diuretics); repleted together"),
    ],
    "calcium, total": [
        ("albumin",     "same",    "Albumin carries ~40% of Ca; low albumin → low total Ca"),
        ("phosphate",   "inverse", "PTH/vitamin D: Ca up → phosphate down (inverse product)"),
        ("free calcium","same",    "Total Ca and ionized Ca generally co-directional"),
    ],
    "free calcium": [
        ("ph",            "inverse", "Alkalosis → more Ca2+ bound to albumin → ionized Ca down"),
        ("calcium, total","same",    "Total Ca and ionized Ca generally co-directional"),
    ],
    "phosphate": [
        ("ph",            "inverse", "Acidosis → phosphate rises; alkalosis → phosphate falls"),
        ("calcium, total","inverse", "PTH/vitamin D: Ca up → phosphate down (inverse product)"),
        ("creatinine",    "same",    "CKD/AKI: creatinine and phosphate both accumulate"),
    ],
    "anion gap": [
        ("sodium",       "inverse", "Hyponatremia can falsely lower anion gap"),
        ("urea nitrogen","same",    "Uremia contributes to high anion gap acidosis"),
        ("albumin",      "inverse", "Hypoalbuminemia lowers anion gap (corrected AG needed)"),
    ],
    # ── Renal ─────────────────────────────────────────────────────────────────
    "creatinine": [
        ("urea nitrogen","same",    "Both rise in AKI / decreased GFR"),
        ("potassium",    "same",    "AKI → creatinine up and hyperkalemia together"),
        ("phosphate",    "same",    "CKD/AKI: creatinine and phosphate both accumulate"),
        ("bicarbonate",  "inverse", "AKI → creatinine up, bicarb down (metabolic acidosis)"),
    ],
    "urea nitrogen": [
        ("creatinine",  "same",    "Both rise in AKI / decreased GFR"),
        ("anion gap",   "same",    "Uremia can contribute to high anion gap acidosis"),
    ],
    # ── Liver / LFTs ─────────────────────────────────────────────────────────
    "albumin": [
        ("calcium, total",      "same",    "Albumin carries ~40% of Ca; low albumin → low total Ca"),
        ("bilirubin, total",    "inverse", "Severe liver disease: albumin down, bilirubin up"),
        ("pt",                  "inverse", "Advanced liver disease: PT up as albumin down"),
    ],
    "bilirubin, total": [
        ("albumin",                    "inverse", "Liver failure: bilirubin up as albumin down"),
        ("alkaline phosphatase",       "same",    "Cholestasis → bilirubin and ALP rise together"),
        ("lactate dehydrogenase ( ld )","same",   "Hemolysis releases LDH and raises indirect bilirubin"),
    ],
    "alanine aminotransferase ( alt )": [
        ("asparate aminotransferase ( ast )", "same", "Both hepatocellular injury markers; rise together"),
        ("alkaline phosphatase",             "same", "In cholestatic disease both rise"),
    ],
    "asparate aminotransferase ( ast )": [
        ("alanine aminotransferase ( alt )", "same", "Both hepatocellular injury markers; rise together"),
        ("lactate dehydrogenase ( ld )",     "same", "Tissue damage (liver, muscle, hemolysis): both rise"),
    ],
    "alkaline phosphatase": [
        ("alanine aminotransferase ( alt )", "same", "In cholestatic disease both rise"),
        ("bilirubin, total",                 "same", "Cholestasis → bilirubin and ALP rise together"),
    ],
    "lactate dehydrogenase ( ld )": [
        ("asparate aminotransferase ( ast )", "same",    "Tissue damage: both rise together"),
        ("hemoglobin",                        "inverse", "Hemolysis: LDH up as hemoglobin down"),
        ("bilirubin, total",                  "same",    "Hemolysis releases LDH and raises indirect bilirubin"),
    ],
    # ── CBC ───────────────────────────────────────────────────────────────────
    "hemoglobin": [
        ("hematocrit",                  "same",    "Hct ≈ 3 × Hgb; inseparable"),
        ("red blood cells",             "same",    "RBC count co-directional with Hgb"),
        ("po2",                         "same",    "Severe anemia → less O2 carrier → lower PO2"),
        ("lactate dehydrogenase ( ld )", "inverse", "Hemolysis: LDH up as hemoglobin down"),
    ],
    "hematocrit": [
        ("hemoglobin", "same",    "Hct ≈ 3 × Hgb; inseparable"),
        ("mchc",       "inverse", "In iron deficiency: hematocrit falls, MCHC may fall"),
    ],
    "red blood cells": [
        ("hemoglobin", "same",    "Hemoglobin and RBC count co-directional"),
    ],
    "mchc": [
        ("hematocrit", "inverse", "In iron deficiency: hematocrit falls, MCHC may fall"),
    ],
    "mcv": [
        ("mch", "same", "Larger cells (MCV up) carry more Hb (MCH up)"),
        ("rdw", "same", "Macrocytic anemias: MCV up with high variation (RDW up)"),
    ],
    "mch": [
        ("mcv", "same", "Larger cells (MCV up) carry more Hb (MCH up)"),
    ],
    "rdw": [
        ("mcv",     "same", "Macrocytic anemias: MCV up with high variation (RDW up)"),
        ("rdw - sd","same", "RDW and RDW-SD are both measures of anisocytosis"),
    ],
    "rdw - sd": [
        ("rdw", "same", "RDW and RDW-SD are both measures of anisocytosis"),
    ],
    "white blood cells": [
        ("temperature", "same", "Infection: WBC and temperature often rise together"),
        ("lactate",     "same", "Sepsis: both WBC and lactate tend to rise"),
        ("lymphocytes", "same", "Lymphocytes are a component of WBC; co-directional in viral illness"),
    ],
    "lymphocytes": [
        ("white blood cells", "same", "Lymphocytes are a component of WBC; co-directional"),
    ],
    # ── Coagulation ───────────────────────────────────────────────────────────
    "pt": [
        ("inr ( pt )", "same",    "INR derived directly from PT; always co-directional"),
        ("ptt",        "same",    "Both prolonged in DIC / severe coagulopathy"),
        ("albumin",    "inverse", "Advanced liver disease: PT up as albumin down"),
    ],
    "inr ( pt )": [
        ("pt",         "same",    "INR is derived directly from PT; always co-directional"),
    ],
    "ptt": [
        ("pt",            "same",    "Both prolonged in DIC / severe coagulopathy"),
        ("platelet count","inverse", "In DIC: PTT up while platelets are consumed down"),
    ],
    "platelet count": [
        ("ptt",        "inverse", "In DIC: PTT up while platelets are consumed down"),
    ],
    # ── Other ─────────────────────────────────────────────────────────────────
    "temperature": [
        ("white blood cells", "same", "Infection: WBC and temperature often rise together"),
    ],
    "glucose": [
        ("potassium", "inverse", "Insulin drives both glucose and K+ into cells"),
    ],
}

# ── load model ────────────────────────────────────────────────────────────────
print(f"[model] loading {args.ckpt} …")
ckpt  = torch.load(args.ckpt, map_location="cpu")
cfg   = ckpt["cfg"]
model = TSClassifierModel(
    num_codes=num_codes,
    token_dim=cfg["token_dim"],
    n_heads=cfg["n_heads"],
    n_layers=cfg["n_layers"],
    n_classes=cfg["n_classes"],
    use_rope=cfg.get("use_rope", True),
).to(DEVICE)
state = ckpt["model"]
if any(k.startswith("_orig_mod.") for k in state):
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
model.load_state_dict(state)
model.eval()
print(f"[model] loaded — {sum(p.numel() for p in model.parameters()):,} params")

# ── load collator & dataset ───────────────────────────────────────────────────
collator = TSCollator(stats_path=STATS_PATH, max_seq_len=0)

print(f"[data] loading {TEST_DATA} …")
test_ds = load_from_disk(TEST_DATA)
print(f"[data] {len(test_ds):,} examples")


# ── inference helpers ─────────────────────────────────────────────────────────
def batch_predict(examples):
    """Run model on a list of example dicts. Returns list of (pred_cls, probs array)."""
    batch = collator(examples)
    batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    with torch.no_grad():
        logits = model(
            code=batch["code"], numeric_value=batch["numeric_value"],
            time_delta_days=batch["time_delta_days"],
            numeric_value_mask=batch["numeric_value_mask"],
            static_mask=batch["static_mask"],
            time_values=batch["time_delta_days"],
            ts_attn_mask=batch["ts_attn_mask"],
            query_idx=batch["query_idx"],
            target_code=batch["target_code"],
        )
    probs_all = F.softmax(logits, dim=-1).cpu().numpy()
    return [(int(pr.argmax()), pr) for pr in probs_all]


def true_class(example_dict):
    batch = collator([example_dict])
    return int(batch["target_class"][0])


# ── find samples ─────────────────────────────────────────────────────────────
def find_samples(target_code_id, required_context_ids, n=5):
    """
    Fast two-pass approach:
      Pass 1 — dataset.filter() with 8 workers: structural match (target_code +
               all context codes present in history).
      Pass 2 — deduplicate by ICU stay (using stay_id/icu_id if present, else
               positional index), return first n.
    No true_class restriction — any severity class qualifies.
    """
    req_set = set(required_context_ids)

    def _structural(ex):
        if int(ex["target_code"]) != target_code_id:
            return False
        qi    = int(ex["query_idx"])
        codes = set(ex["codes"][:qi])
        return req_set.issubset(codes)

    cand_ds = test_ds.filter(_structural, num_proc=8, desc="scan")
    print(f"  [scan] {len(cand_ds)} structural candidates")
    if len(cand_ds) == 0:
        return []

    found    = []
    seen_icu = set()
    for i in range(len(cand_ds)):
        ex     = dict(cand_ds[i])
        icu_id = ex.get("stay_id") or ex.get("icu_id") or i
        if icu_id in seen_icu:
            continue
        seen_icu.add(icu_id)
        found.append(ex)
        if len(found) >= n:
            break

    return found


# ── Lab-to-lab analysis ───────────────────────────────────────────────────────
print("\n" + "="*70)
print("  LAB-TO-LAB PERTURBATION ANALYSIS")
print("="*70)

SCENARIO_MAP = {
    "push_low":  {"same": "low",  "inverse": "high"},
    "push_high": {"same": "high", "inverse": "low"},
}
EXPECTED_CLS = {"push_low": 0, "push_high": 2}

lab_results = {}
all_stats   = {}

_TARGETS = LAB_TARGETS_EICU if args.data == "eicu" else LAB_TARGETS
for target_lab, context_list in _TARGETS.items():
    try:
        target_cid = _id(target_lab)
        ctx_cids   = [(_id(clab), clab, direction, desc)
                      for clab, direction, desc in context_list]
    except KeyError as e:
        print(f"[SKIP] {target_lab}: {e}")
        continue

    required_ids = [cid for cid, *_ in ctx_cids]

    print(f"\n{'='*70}")
    print(f"  TARGET: {target_lab.upper()}")
    print(f"  Context labs: {[c for c,*_ in context_list]}")
    print(f"{'='*70}")

    samples = find_samples(target_cid, required_ids, n=args.n_samples)
    if not samples:
        print(f"  [WARNING] no samples found with all context labs present")
        continue
    print(f"  Found {len(samples)} samples")

    # ── build ctx_info and perturbed example list ─────────────────────────────
    per_sample_ctx = []
    jobs = []  # (s_idx, scenario_name, expected_cls_or_None, example_dict)

    for s_idx, ex in enumerate(samples):
        qi    = int(ex["query_idx"])
        codes = list(ex["codes"][:qi])
        vals  = list(ex["values"][:qi])

        ctx_info = []
        for ctx_cid, ctx_lab, direction, desc in ctx_cids:
            positions = [i for i, c in enumerate(codes) if c == ctx_cid]
            if not positions:
                continue
            orig_z   = float(vals[positions[-1]])
            orig_raw = orig_z * (code_info[ctx_cid].get("std") or 1.0) + \
                       (code_info[ctx_cid].get("mean") or 0.0)
            low_raw, norm_raw, high_raw = _perturb_values(ctx_lab)
            ctx_info.append({
                "cid": ctx_cid, "name": ctx_lab, "direction": direction,
                "desc": desc, "positions": positions,
                "orig_raw": orig_raw,
                "zscores": {
                    "low":    _zscore(low_raw,  ctx_cid),
                    "normal": _zscore(norm_raw, ctx_cid),
                    "high":   _zscore(high_raw, ctx_cid),
                },
                "raw_vals": {"low": low_raw, "normal": norm_raw, "high": high_raw},
            })
        per_sample_ctx.append(ctx_info)

        jobs.append((s_idx, "baseline", None, dict(ex)))

        for scenario_name, level_map in SCENARIO_MAP.items():
            full_vals = list(ex["values"])
            for ci in ctx_info:
                level = level_map[ci["direction"]]
                for pos in ci["positions"]:
                    full_vals[pos] = ci["zscores"][level]
            mod_ex = {k: list(v) if hasattr(v, '__iter__') and not isinstance(v, str) else v
                      for k, v in ex.items()}
            mod_ex["values"] = full_vals
            jobs.append((s_idx, scenario_name, EXPECTED_CLS[scenario_name], mod_ex))

    # ── batched inference ─────────────────────────────────────────────────────
    print(f"  Running {len(jobs)} inference jobs in batches of {BATCH}…")
    all_preds = []
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start:start + BATCH]
        preds = batch_predict([j[3] for j in chunk])
        all_preds.extend(preds)
        print(f"    {min(start + BATCH, len(jobs))}/{len(jobs)} done", flush=True)

    # ── map results back ──────────────────────────────────────────────────────
    results_by = {s_idx: {} for s_idx in range(len(samples))}
    for (s_idx, scenario_name, _, _ex), (pred_cls, probs) in zip(jobs, all_preds):
        results_by[s_idx][scenario_name] = (pred_cls, probs)

    # ── collect and print ─────────────────────────────────────────────────────
    target_rows   = []
    scenario_data = {sc: {"p_corrects": [], "n_correct": 0, "n_total": 0}
                     for sc in SCENARIO_MAP}

    for s_idx, ex in enumerate(samples):
        true_cls = true_class(ex)
        ctx_info = per_sample_ctx[s_idx]
        base_pred, base_probs = results_by[s_idx]["baseline"]

        print(f"\n  Sample {s_idx+1:3d}  true={CLASS_NAMES[true_cls]}  "
              f"baseline={CLASS_NAMES[base_pred]}  "
              f"probs=[{base_probs[0]:.3f},{base_probs[1]:.3f},{base_probs[2]:.3f}]")
        for ci in ctx_info:
            print(f"    {ci['name']:22s} orig={ci['orig_raw']:.2f}  [{ci['direction']}]  {ci['desc']}")

        sample_row = {
            "sample_idx":     s_idx,
            "true_class":     CLASS_NAMES[true_cls],
            "baseline_pred":  CLASS_NAMES[base_pred],
            "baseline_probs": [round(float(x), 4) for x in base_probs],
            "context_labs":   [ci["name"] for ci in ctx_info],
            "scenarios":      [],
        }

        for scenario_name, level_map in SCENARIO_MAP.items():
            pred_cls, probs = results_by[s_idx][scenario_name]
            exp_cls  = EXPECTED_CLS[scenario_name]
            correct  = (pred_cls == exp_cls)
            p_correct = float(probs[exp_cls])

            ctx_display = [
                f"{ci['name'].split()[0]}={ci['raw_vals'][level_map[ci['direction']]]:.1f}"
                f"({level_map[ci['direction']]})"
                for ci in ctx_info
            ]
            marker = "✓" if correct else "✗"
            print(f"    {scenario_name:12s} ({', '.join(ctx_display)})  "
                  f"→ {CLASS_NAMES[pred_cls]:6s}  "
                  f"[{probs[0]:.3f},{probs[1]:.3f},{probs[2]:.3f}]  "
                  f"p(correct)={p_correct:.3f}  {marker}")

            scenario_data[scenario_name]["p_corrects"].append(p_correct)
            scenario_data[scenario_name]["n_correct"] += int(correct)
            scenario_data[scenario_name]["n_total"]   += 1

            sample_row["scenarios"].append({
                "scenario":         scenario_name,
                "context_vals":     {ci["name"]: ci["raw_vals"][level_map[ci["direction"]]]
                                     for ci in ctx_info},
                "predicted_class":  CLASS_NAMES[pred_cls],
                "probs":            [round(float(x), 4) for x in probs],
                "correct_direction": correct,
                "p_correct":        round(p_correct, 4),
            })

        target_rows.append(sample_row)

    # ── per-target statistics ─────────────────────────────────────────────────
    print(f"\n  ── Statistics for {target_lab.upper()} ──")
    target_stats = {}
    for scenario_name, sd in scenario_data.items():
        p_arr   = np.array(sd["p_corrects"])
        n_ok    = sd["n_correct"]
        n_total = sd["n_total"]
        if n_total == 0:
            continue

        acc             = n_ok / n_total
        t_stat, t_pval  = scipy_stats.ttest_1samp(p_arr, 1/3)
        binom_res       = scipy_stats.binomtest(n_ok, n_total, p=1/3, alternative='greater')

        print(f"    {scenario_name}: acc={acc:.1%} ({n_ok}/{n_total})  "
              f"mean_p={p_arr.mean():.3f}±{p_arr.std():.3f}  "
              f"t={t_stat:.2f} p_t={t_pval:.4f}  "
              f"binom_p={binom_res.pvalue:.4f}")

        target_stats[scenario_name] = {
            "accuracy":       round(acc, 4),
            "n_correct":      n_ok,
            "n_total":        n_total,
            "mean_p_correct": round(float(p_arr.mean()), 4),
            "std_p_correct":  round(float(p_arr.std()),  4),
            "t_stat":         round(float(t_stat),       4),
            "t_pval":         round(float(t_pval),       6),
            "binom_pval":     round(float(binom_res.pvalue), 6),
        }

    all_stats[target_lab] = target_stats
    lab_results[target_lab] = {
        "target_lab":   target_lab,
        "context_labs": {c: d for c, direction, d in context_list},
        "samples":      target_rows,
        "statistics":   target_stats,
    }

# ── overall statistical summary ───────────────────────────────────────────────
print("\n\n" + "="*70)
print("  OVERALL STATISTICAL SUMMARY  (chance = 1/3)")
print("="*70)
for target_lab, stats_by_sc in all_stats.items():
    print(f"\n  {target_lab.upper()}")
    for sc, s in stats_by_sc.items():
        sig_t     = " **" if s["t_pval"]    < 0.05 else ""
        sig_binom = " **" if s["binom_pval"] < 0.05 else ""
        print(f"    {sc:12s}: acc={s['accuracy']:.1%} ({s['n_correct']}/{s['n_total']})  "
              f"mean_p={s['mean_p_correct']:.3f}±{s['std_p_correct']:.3f}  "
              f"t_p={s['t_pval']:.4f}{sig_t}  binom_p={s['binom_pval']:.4f}{sig_binom}")

# ── save ─────────────────────────────────────────────────────────────────────
out = {"lab_to_lab": lab_results}
with open(SAVE_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\n\nSaved → {SAVE_JSON}")
