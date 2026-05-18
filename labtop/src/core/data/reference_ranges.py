import re

# Clinical reference ranges for the 40 MIMIC labs, in table order.
# Keys are normalized MIMIC code names (lowercase, prefix-stripped).
# Every entry: {"male": (low, high), "female": (low, high)}.
# Matching: longest-substring search on the normalized code name.
# H, L, I (serum interference indices) have no clinical thresholds → mean±std fallback.
REFERENCE_RANGES = {
    "glucose":                  {"male": (70.0,   125.0), "female": (70.0,   125.0)},  # mg/dL
    "sodium":                   {"male": (135.0,  145.0), "female": (135.0,  145.0)},  # mEq/L
    "potassium":                {"male": (3.5,    5.2),   "female": (3.5,    5.2)},    # mEq/L — also matches "potassium, whole blood"
    "ph":                       {"male": (7.35,   7.45),  "female": (7.35,   7.45)},   # units
    "chloride":                 {"male": (98.0,   106.0), "female": (98.0,   106.0)},  # mEq/L
    "hemoglobin":               {"male": (14.0,   17.5),  "female": (12.3,   15.3)},   # g/dL
    "bicarbonate":              {"male": (22.0,   29.0),  "female": (22.0,   29.0)},   # mEq/L
    "hematocrit":               {"male": (40.7,   50.3),  "female": (36.1,   44.3)},   # %
    "anion gap":                {"male": (6.0,    12.0),  "female": (6.0,    12.0)},   # mEq/L
    "urea nitrogen":            {"male": (8.0,    24.0),  "female": (6.0,    21.0)},   # mg/dL
    "creatinine":               {"male": (0.74,    1.35), "female": (0.59,   1.04)},     # mg/dL
    "magnesium":                {"male": (1.7,    2.2),   "female": (1.7,    2.2)},    # mg/dL
    "phosphate":                {"male": (2.5,    4.5),   "female": (2.5,    4.5)},    # mg/dL
    "calcium, total":           {"male": (8.5,    10.5),  "female": (8.5,    10.5)},   # mg/dL
    "platelet count":           {"male": (150.0,  450.0), "female": (150.0,  450.0)},  # K/uL
    "po2":                      {"male": (75.0,   100.0), "female": (75.0,   100.0)},  # mm Hg
    "base excess":              {"male": (-2.0,   2.0),   "female": (-2.0,   2.0)},    # mEq/L
    "pco2":                     {"male": (35.0,   45.0),  "female": (35.0,   45.0)},   # mm Hg
    "calculated total co2":     {"male": (23.0,   30.0),  "female": (21.0,   30.0)},   # mEq/L
    "white blood cells":        {"male": (5.0,    10.0),  "female": (4.5,    11.0)},   # K/uL
    "red blood cells":          {"male": (4.7,    6.1),   "female": (4.2,    5.4)},    # M/uL
    "mch":                      {"male": (27.0,   33.0),  "female": (27.0,   33.0)},   # pg — "mchc" key (len 4) beats this (len 3) for MCHC codes
    "rdw":                      {"male": (11.8,   14.5),  "female": (12.2,   16.1)},   # %  — "rdw - sd" key (len 8) beats this (len 3) for RDW-SD codes
    "mchc":                     {"male": (32.0,   36.0),  "female": (32.0,   36.0)},   # g/dL
    "mcv":                      {"male": (80.0,   100.0), "female": (80.0,   100.0)},  # fL
    "ptt":                      {"male": (25.0,   35.0),  "female": (25.0,   35.0)},   # sec — len 3 beats "pt" len 2 for PTT codes
    "inr":                      {"male": (0.8,    1.2),   "female": (0.8,    1.2)},    # ratio — matches "inr ( pt )"
    "pt":                       {"male": (11.0,   13.5),  "female": (11.0,   13.5)},   # sec
    "l":                        {"male": (0.0,    50.0),   "female": (0.0,    50.0)},    # U  — serum lipemia index: ENTER VALUES
    "lactate":                  {"male": (0.5,    2.2),   "female": (0.5,    2.2)},    # mmol/L — "lactate dehydrogenase" (len 21) beats this (len 7) for LDH codes
    "h":                        {"male": (0.0,    50.0),   "female": (0.0,    50.0)},    # U  — serum hemolysis index: ENTER VALUES
    "rdw - sd":                 {"male": (39.0,   46.0),  "female": (39.0,   46.0)},   # fL — matches MIMIC "Rdw - Sd" (with spaces)
    "free calcium":             {"male": (2.15,   2.59),  "female": (2.15,   2.51)},   # mmol/L — len 12 beats "calcium, total" len 14? No: "calcium, total" not in "free calcium". ✓
    "i":                        {"male": (0.0,    20.0),   "female": (0.0,   20.0)},    # U  — serum icterus index: ENTER VALUES
    "oxygen saturation":        {"male": (95.0,   100.0), "female": (95.0,   100.0)},  # %
    "potassium, whole blood":   {"male": (3.5,    5.2),   "female": (3.5,    5.2)},    # mEq/L — longer key (len 21) beats "potassium" (len 9) for this code
    "ast":                      {"male": (8.0,   48.0),  "female":  (8.0,   43.0)},   # IU/L — matches "asparate aminotransferase ( ast )" (MIMIC typo)
    "alkaline phosphatase":     {"male": (40.0,   129.0), "female": (35.0,   104.0)},  # IU/L
    "alanine aminotransferase": {"male": (7.0,    55.0),  "female": (7.0,    45.0)},   # IU/L — matches "alanine aminotransferase ( alt )"
    "bilirubin, total":         {"male": (0.1,    1.2),   "female": (0.1,    1.2)},    # mg/dL
    "temperature":              {"male": (36.1,   37.2),  "female": (36.1,   37.2)},   # °C
    "lactate dehydrogenase":    {"male": (135.0,  225.0), "female": (135.0,  214.0)},  # IU/L — matches "lactate dehydrogenase ( ld )"
    "albumin":                  {"male": (3.5,    5.0),   "female": (3.5,    5.0)},    # g/dL
    "lymphocytes":              {"male": (20.0,   40.0),  "female": (20.0,   40.0)},   # %
}


CODE_ID_RANGES = {
    3:   REFERENCE_RANGES["hemoglobin"],
    4:   REFERENCE_RANGES["base excess"],
    5:   REFERENCE_RANGES["calculated total co2"],
    6:   REFERENCE_RANGES["free calcium"],
    7:   REFERENCE_RANGES["glucose"],
    8:   REFERENCE_RANGES["potassium, whole blood"],
    9:   REFERENCE_RANGES["lactate"],
    10:  REFERENCE_RANGES["pco2"],
    11:  REFERENCE_RANGES["ph"],
    12:  REFERENCE_RANGES["po2"],
    26:  REFERENCE_RANGES["mcv"],
    27:  REFERENCE_RANGES["creatinine"],
    28:  REFERENCE_RANGES["chloride"],
    29:  REFERENCE_RANGES["bicarbonate"],
    30:  REFERENCE_RANGES["anion gap"],
    31:  REFERENCE_RANGES["white blood cells"],
    32:  REFERENCE_RANGES["platelet count"],
    33:  REFERENCE_RANGES["rdw"],
    34:  REFERENCE_RANGES["potassium"],
    35:  REFERENCE_RANGES["mchc"],
    36:  REFERENCE_RANGES["mch"],
    37:  REFERENCE_RANGES["hematocrit"],
    39:  REFERENCE_RANGES["red blood cells"],
    40:  REFERENCE_RANGES["sodium"],
    41:  REFERENCE_RANGES["urea nitrogen"],
    42:  REFERENCE_RANGES["ptt"],
    43:  REFERENCE_RANGES["pt"],
    44:  REFERENCE_RANGES["inr"],
    59:  REFERENCE_RANGES["oxygen saturation"],
    74:  REFERENCE_RANGES["calcium, total"],
    75:  REFERENCE_RANGES["magnesium"],
    76:  REFERENCE_RANGES["phosphate"],
    89:  REFERENCE_RANGES["rdw - sd"],
    90:  REFERENCE_RANGES["l"],
    91:  REFERENCE_RANGES["i"],
    92:  REFERENCE_RANGES["lactate dehydrogenase"],
    93:  REFERENCE_RANGES["alanine aminotransferase"],
    94:  REFERENCE_RANGES["albumin"],
    95:  REFERENCE_RANGES["ast"],
    96:  REFERENCE_RANGES["alkaline phosphatase"],
    97:  REFERENCE_RANGES["bilirubin, total"],
    98:  REFERENCE_RANGES["h"],
    106: REFERENCE_RANGES["lymphocytes"],
    174: REFERENCE_RANGES["temperature"],
}


EICU_REFERENCE_RANGES = {
    "bedside glucose":  {"male": (70.0,   125.0), "female": (70.0,   125.0)},  # mg/dL
    "glucose":          {"male": (70.0,   125.0), "female": (70.0,   125.0)},  # mg/dL
    "sodium":           {"male": (135.0,  145.0), "female": (135.0,  145.0)},  # mmol/L
    "potassium":        {"male": (3.5,    5.2),   "female": (3.5,    5.2)},    # mmol/L
    "chloride":         {"male": (98.0,   106.0), "female": (98.0,   106.0)},  # mmol/L
    "creatinine":       {"male": (0.74,   1.35),  "female": (0.59,   1.04)},   # mg/dL
    "bun":              {"male": (8.0,    24.0),  "female": (6.0,    21.0)},   # mg/dL
    "calcium":          {"male": (8.5,    10.5),  "female": (8.5,    10.5)},   # mg/dL
    "bicarbonate":      {"male": (22.0,   29.0),  "female": (22.0,   29.0)},   # mmol/L
    "hco3":             {"male": (22.0,   29.0),  "female": (22.0,   29.0)},   # mmol/L
    "anion gap":        {"male": (6.0,    12.0),  "female": (6.0,    12.0)},   # mEq/L
    "magnesium":        {"male": (1.7,    2.2),   "female": (1.7,    2.2)},    # mg/dL
    "phosphate":        {"male": (2.5,    4.5),   "female": (2.5,    4.5)},    # mg/dL
    "albumin":          {"male": (3.5,    5.0),   "female": (3.5,    5.0)},    # g/dL
    "total protein":    {"male": (6.0,    8.3),   "female": (6.0,    8.3)},    # g/dL
    "hgb":              {"male": (14.0,   17.5),  "female": (12.3,   15.3)},   # g/dL
    "hct":              {"male": (40.7,   50.3),  "female": (36.1,   44.3)},   # %
    "rbc":              {"male": (4.7,    6.1),   "female": (4.2,    5.4)},    # M/mcL
    "mcv":              {"male": (80.0,   100.0), "female": (80.0,   100.0)},  # fL
    "mchc":             {"male": (32.0,   36.0),  "female": (32.0,   36.0)},   # g/dL
    "mch":              {"male": (27.0,   33.0),  "female": (27.0,   33.0)},   # pg
    "rdw":              {"male": (11.8,   14.5),  "female": (12.2,   16.1)},   # %
    "wbc x 1000":       {"male": (5.0,    10.0),  "female": (4.5,    11.0)},   # K/mcL
    "platelets x 1000": {"male": (150.0,  450.0), "female": (150.0,  450.0)},  # K/mcL
    "mpv":              {"male": (7.5,    11.5),  "female": (7.5,    11.5)},   # fL
    "ph":               {"male": (7.35,   7.45),  "female": (7.35,   7.45)},
    "pao2":             {"male": (75.0,   100.0), "female": (75.0,   100.0)},  # mm Hg
    "paco2":            {"male": (35.0,   45.0),  "female": (35.0,   45.0)},   # mm Hg
    "base excess":      {"male": (-2.0,   2.0),   "female": (-2.0,   2.0)},    # mEq/L
    "o2 sat":           {"male": (95.0,   100.0), "female": (95.0,   100.0)},  # %
    "ast":              {"male": (8.0,    48.0),  "female": (8.0,    43.0)},   # U/L
    "alt":              {"male": (7.0,    55.0),  "female": (7.0,    45.0)},   # U/L
    "alkaline phos.":   {"male": (40.0,   129.0), "female": (35.0,   104.0)},  # U/L
    "total bilirubin":  {"male": (0.1,    1.2),   "female": (0.1,    1.2)},    # mg/dL
    "pt - inr":         {"male": (0.8,    1.2),   "female": (0.8,    1.2)},    # ratio
    "lymphocytes":      {"male": (20.0,   40.0),  "female": (20.0,   40.0)},   # %
    "monos":            {"male": (2.0,    8.0),   "female": (2.0,    8.0)},    # %
    "polys":            {"male": (40.0,   70.0),  "female": (40.0,   70.0)},   # %
    "eos":              {"male": (1.0,    4.0),   "female": (1.0,    4.0)},    # %
    "basos":            {"male": (0.0,    1.0),   "female": (0.0,    1.0)},    # %
}


EICU_CODE_ID_RANGES = {
    9:  EICU_REFERENCE_RANGES["bedside glucose"],
    10: EICU_REFERENCE_RANGES["potassium"],
    11: EICU_REFERENCE_RANGES["sodium"],
    12: EICU_REFERENCE_RANGES["glucose"],
    13: EICU_REFERENCE_RANGES["hgb"],
    14: EICU_REFERENCE_RANGES["chloride"],
    15: EICU_REFERENCE_RANGES["creatinine"],
    16: EICU_REFERENCE_RANGES["hct"],
    17: EICU_REFERENCE_RANGES["bun"],
    18: EICU_REFERENCE_RANGES["calcium"],
    19: EICU_REFERENCE_RANGES["bicarbonate"],
    20: EICU_REFERENCE_RANGES["platelets x 1000"],
    21: EICU_REFERENCE_RANGES["wbc x 1000"],
    22: EICU_REFERENCE_RANGES["rbc"],
    23: EICU_REFERENCE_RANGES["mcv"],
    24: EICU_REFERENCE_RANGES["mchc"],
    25: EICU_REFERENCE_RANGES["mch"],
    26: EICU_REFERENCE_RANGES["rdw"],
    27: EICU_REFERENCE_RANGES["anion gap"],
    28: EICU_REFERENCE_RANGES["magnesium"],
    29: EICU_REFERENCE_RANGES["mpv"],
    30: EICU_REFERENCE_RANGES["pao2"],
    31: EICU_REFERENCE_RANGES["paco2"],
    32: EICU_REFERENCE_RANGES["ph"],
    33: EICU_REFERENCE_RANGES["monos"],
    34: EICU_REFERENCE_RANGES["lymphocytes"],
    35: EICU_REFERENCE_RANGES["hco3"],
    36: EICU_REFERENCE_RANGES["phosphate"],
    37: EICU_REFERENCE_RANGES["polys"],
    39: EICU_REFERENCE_RANGES["albumin"],
    40: EICU_REFERENCE_RANGES["base excess"],
    41: EICU_REFERENCE_RANGES["o2 sat"],
    42: EICU_REFERENCE_RANGES["ast"],
    43: EICU_REFERENCE_RANGES["total protein"],
    44: EICU_REFERENCE_RANGES["alt"],
    45: EICU_REFERENCE_RANGES["alkaline phos."],
    46: EICU_REFERENCE_RANGES["total bilirubin"],
    47: EICU_REFERENCE_RANGES["pt - inr"],
    48: EICU_REFERENCE_RANGES["eos"],
    49: EICU_REFERENCE_RANGES["basos"],
}


def lookup_by_id(code_id: int):
    """Return {"male": (low, high), "female": (low, high)} for a code_id, or None."""
    return CODE_ID_RANGES.get(code_id)


def lookup_eicu_by_id(code_id: int):
    """Return {"male": (low, high), "female": (low, high)} for an eICU code_id, or None."""
    return EICU_CODE_ID_RANGES.get(code_id)


def _normalize(name: str) -> str:
    s = re.sub(r"\s+", " ", name.strip().lower())
    for prefix in ("labevents ", "emar ", "inputevents "):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def lookup(code_name: str):
    """Longest-substring lookup in REFERENCE_RANGES (MIMIC)."""
    norm = _normalize(code_name)
    best, best_len = None, 0
    for key, val in REFERENCE_RANGES.items():
        if key in norm and len(key) > best_len:
            best, best_len = val, len(key)
    return best


def lookup_eicu(code_name: str):
    """Exact lookup in EICU_REFERENCE_RANGES."""
    return EICU_REFERENCE_RANGES.get(code_name.lower().strip())
