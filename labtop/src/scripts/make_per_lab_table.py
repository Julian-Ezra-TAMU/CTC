"""Generate per-lab accuracy table (MIMIC vs eICU, 3 seeds each)."""
import json, numpy as np

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
SEEDS = [0, 20, 42]
BASE  = f"{OUTPUT_ROOT}/labtop"

# ── load all seeds ─────────────────────────────────────────────────────────────
def load_seeds(ds):
    return [json.load(open(f"{BASE}/{ds}_clf_metrics_seed{s}.json"))["per_lab"]
            for s in SEEDS]

mimic_seeds = load_seeds("mimic")
eicu_seeds  = load_seeds("eicu")

# ── MIMIC → eICU name mapping ──────────────────────────────────────────────────
NAME_MAP = {          # mimic_name : eicu_name
    "hemoglobin":                          "hgb",
    "hematocrit":                          "hct",
    "red blood cells":                     "rbc",
    "platelet count":                      "platelets xk",
    "white blood cells":                   "wbc xk",
    "calcium, total":                      "calcium",
    "urea nitrogen":                       "bun",
    "pco2":                                "paco2",
    "po2":                                 "pao2",
    "oxygen saturation":                   "o2 sat ( % )",
    "bilirubin, total":                    "total bilirubin",
    "alkaline phosphatase":                "alkaline phos",
    "asparate aminotransferase ( ast )":   "ast ( sgot )",
    "alanine aminotransferase ( alt )":    "alt ( sgpt )",
    "inr ( pt )":                          "pt - inr",
}
# same name in both
SAME = ["albumin", "anion gap", "base excess", "bicarbonate", "chloride",
        "creatinine", "glucose", "magnesium", "mcv", "mchc", "mch", "ph",
        "phosphate", "potassium", "rdw", "sodium", "ptt", "lactate"]
for k in SAME:
    NAME_MAP[k] = k

# ── pretty display names ───────────────────────────────────────────────────────
PRETTY = {
    "hemoglobin":                         "Hemoglobin",
    "hematocrit":                         "Hematocrit",
    "red blood cells":                    "RBC",
    "platelet count":                     "Platelet count",
    "white blood cells":                  "WBC",
    "calcium, total":                     "Calcium",
    "urea nitrogen":                      "Urea nitrogen",
    "pco2":                               "PCO\\textsubscript{2}",
    "po2":                                "PO\\textsubscript{2}",
    "oxygen saturation":                  "O\\textsubscript{2} sat",
    "bilirubin, total":                   "Bilirubin",
    "alkaline phosphatase":               "Alk. phosphatase",
    "asparate aminotransferase ( ast )":  "AST",
    "alanine aminotransferase ( alt )":   "ALT",
    "inr ( pt )":                         "INR(PT)",
    "albumin":                            "Albumin",
    "anion gap":                          "Anion gap",
    "base excess":                        "Base excess",
    "bicarbonate":                        "Bicarbonate",
    "chloride":                           "Chloride",
    "creatinine":                         "Creatinine",
    "glucose":                            "Glucose",
    "magnesium":                          "Magnesium",
    "mcv":                                "MCV",
    "mchc":                               "MCHC",
    "mch":                                "MCH",
    "ph":                                 "pH",
    "phosphate":                          "Phosphate",
    "potassium":                          "Potassium",
    "rdw":                                "RDW",
    "sodium":                             "Sodium",
    "ptt":                                "PTT",
    "lactate":                            "Lactate",
}

# ── ordered by physiological category ─────────────────────────────────────────
ORDERED = [
    # CBC
    "hemoglobin", "hematocrit", "red blood cells", "platelet count",
    "white blood cells", "mcv", "mchc", "mch", "rdw",
    # Blood gas
    "ph", "pco2", "po2", "oxygen saturation", "base excess", "bicarbonate",
    # Electrolytes / metabolic
    "sodium", "potassium", "chloride", "calcium, total", "magnesium",
    "phosphate", "anion gap", "glucose",
    # Renal
    "creatinine", "urea nitrogen",
    # Liver
    "albumin", "bilirubin, total", "alkaline phosphatase",
    "asparate aminotransferase ( ast )", "alanine aminotransferase ( alt )",
    # Coagulation
    "ptt", "inr ( pt )",
    # Other
    "lactate",
]

def stats(seeds, lab):
    vals = [s[lab]["macro_f1"] for s in seeds if lab in s]
    if not vals:
        return None, None
    return np.mean(vals), np.std(vals)

# ── build table ────────────────────────────────────────────────────────────────
rows = []
for mlab in ORDERED:
    elab = NAME_MAP.get(mlab)
    if elab is None:
        continue
    m_mean, m_std = stats(mimic_seeds, mlab)
    e_mean, e_std = stats(eicu_seeds,  elab)
    if m_mean is None or e_mean is None:
        continue
    rows.append((PRETTY.get(mlab, mlab), m_mean, m_std, e_mean, e_std))

# ── print LaTeX ────────────────────────────────────────────────────────────────
print(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Per-lab severity classification macro-F1 across MIMIC-IV and eICU (mean\,$\pm$\,std over 3 seeds).}
\label{tab:per_lab}
\begin{tabular}{lcc}
\toprule
\textbf{Lab} & \textbf{MIMIC-IV} & \textbf{eICU} \\
\midrule""")

prev_group = None
group_breaks = {
    "Hemoglobin": "CBC",
    "pH": "Blood gas",
    "Sodium": "Electrolytes / metabolic",
    "Creatinine": "Renal",
    "Albumin": "Liver",
    "PTT": "Coagulation",
    "Lactate": "Other",
}

for name, mm, ms, em, es in rows:
    if name in group_breaks:
        grp = group_breaks[name]
        print(f"\\multicolumn{{3}}{{l}}{{\\textit{{{grp}}}}} \\\\")
    print(f"\\quad {name} & {mm:.3f}\\,$\\pm$\\,{ms:.3f} & {em:.3f}\\,$\\pm$\\,{es:.3f} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}""")

# ── also print overall ─────────────────────────────────────────────────────────
print("\nOverall:")
for ds, seeds in [("MIMIC", mimic_seeds), ("eICU", eicu_seeds)]:
    f1s = [json.load(open(f"{BASE}/{ds.lower()}_clf_metrics_seed{s}.json"))["overall"]["macro_f1"]
            for s in SEEDS]
    print(f"  {ds}: macro_f1={np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
