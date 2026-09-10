"""Generate per-lab macro-F1 LaTeX table for TSClassifierModel (MIMIC vs eICU, 3 seeds)."""
import json, numpy as np

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
SEEDS = [0, 20, 42]
BASE  = f"{OUTPUT_ROOT}/labtop"

mimic_seeds = [json.load(open(f"{BASE}/ts_per_lab_mimic_s{s}.json"))["mimic"][f"seed{s}"]["per_lab"]
               for s in SEEDS]
eicu_seeds  = [json.load(open(f"{BASE}/ts_per_lab_eicu_s{s}.json"))["eicu"][f"seed{s}"]["per_lab"]
               for s in SEEDS]

NAME_MAP = {  # mimic_name : eicu_name
    "hemoglobin":                         "hgb",
    "hematocrit":                         "hct",
    "red blood cells":                    "rbc",
    "platelet count":                     "platelets x 1000",
    "white blood cells":                  "wbc x 1000",
    "calcium, total":                     "calcium",
    "urea nitrogen":                      "bun",
    "pco2":                               "paco2",
    "po2":                                "pao2",
    "oxygen saturation":                  "o2 sat",
    "bilirubin, total":                   "total bilirubin",
    "alkaline phosphatase":               "alkaline phos.",
    "asparate aminotransferase ( ast )":  "ast",
    "alanine aminotransferase ( alt )":   "alt",
    "inr ( pt )":                         "pt - inr",
    "lymphocytes":                        "lymphocytes",
}
SAME = ["albumin", "anion gap", "base excess", "bicarbonate", "chloride",
        "creatinine", "glucose", "magnesium", "mcv", "mchc", "mch",
        "ph", "phosphate", "potassium", "rdw", "sodium"]
for k in SAME:
    NAME_MAP[k] = k

PRETTY = {
    "hemoglobin":                         "Hemoglobin",
    "hematocrit":                         "Hematocrit",
    "red blood cells":                    "RBC",
    "platelet count":                     "Platelet count",
    "white blood cells":                  "WBC",
    "mcv":                                "MCV",
    "mchc":                               "MCHC",
    "mch":                                "MCH",
    "rdw":                                "RDW",
    "ph":                                 "pH",
    "pco2":                               "PCO\\textsubscript{2}",
    "po2":                                "PO\\textsubscript{2}",
    "oxygen saturation":                  "O\\textsubscript{2} sat",
    "base excess":                        "Base excess",
    "bicarbonate":                        "Bicarbonate",
    "sodium":                             "Sodium",
    "potassium":                          "Potassium",
    "chloride":                           "Chloride",
    "calcium, total":                     "Calcium",
    "magnesium":                          "Magnesium",
    "phosphate":                          "Phosphate",
    "anion gap":                          "Anion gap",
    "glucose":                            "Glucose",
    "creatinine":                         "Creatinine",
    "urea nitrogen":                      "Urea nitrogen",
    "albumin":                            "Albumin",
    "bilirubin, total":                   "Bilirubin",
    "alkaline phosphatase":               "Alk. phosphatase",
    "asparate aminotransferase ( ast )":  "AST",
    "alanine aminotransferase ( alt )":   "ALT",
    "inr ( pt )":                         "INR(PT)",
    "lymphocytes":                        "Lymphocytes",
}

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
    "inr ( pt )",
    # Other
    "lymphocytes",
]

GROUP_BREAKS = {
    "hemoglobin":                        "CBC",
    "ph":                                "Blood gas",
    "sodium":                            "Electrolytes",
    "creatinine":                        "Renal",
    "albumin":                           "Liver",
    "inr ( pt )":                        "Coagulation",
    "lymphocytes":                       "Other",
}

m_prev = json.load(open(f"{BASE}/ts_prevalence_mimic.json"))
e_prev = json.load(open(f"{BASE}/ts_prevalence_eicu.json"))

def stats(seeds, lab):
    vals = [s[lab]["macro_f1"] for s in seeds if lab in s]
    if not vals:
        return None, None
    return np.mean(vals), np.std(vals)

def maj_pct(d):
    """Majority class percentage as a compact inline string."""
    return int(round(max(d['pct_low'], d['pct_normal'], d['pct_high']) * 100))

rows = []
for mlab in ORDERED:
    elab = NAME_MAP.get(mlab)
    if elab is None:
        continue
    m_mean, m_std = stats(mimic_seeds, mlab)
    e_mean, e_std = stats(eicu_seeds,  elab)
    if m_mean is None or e_mean is None:
        continue
    mp = maj_pct(m_prev[mlab]) if mlab in m_prev else None
    ep = maj_pct(e_prev[elab]) if elab in e_prev else None
    rows.append((mlab, PRETTY.get(mlab, mlab), m_mean, m_std, mp, e_mean, e_std, ep))

print(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Per-lab severity classification macro-F1 for the time-series model across MIMIC-IV and eICU (mean\,$\pm$\,std over 3 seeds). Prev.\ column shows majority-class prevalence (\%).}
\label{tab:ts_per_lab}
\begin{tabular}{lcrrcr}
\toprule
& \multicolumn{2}{c}{\textbf{MIMIC-IV}} & & \multicolumn{2}{c}{\textbf{eICU}} \\
\cmidrule(lr){2-3}\cmidrule(lr){5-6}
\textbf{Lab} & \textbf{Macro-F1} & \textbf{Prev.} & & \textbf{Macro-F1} & \textbf{Prev.} \\
\midrule""")

for mlab, name, mm, ms, mp, em, es, ep in rows:
    if mlab in GROUP_BREAKS:
        print(f"\\multicolumn{{6}}{{l}}{{\\textit{{{GROUP_BREAKS[mlab]}}}}} \\\\")
    m_f1   = f"{mm:.3f}\\,$\\pm$\\,{ms:.3f}"
    e_f1   = f"{em:.3f}\\,$\\pm$\\,{es:.3f}"
    m_prev = f"{mp}\\%" if mp is not None else "--"
    e_prev = f"{ep}\\%" if ep is not None else "--"
    print(f"\\quad {name} & {m_f1} & {m_prev} & & {e_f1} & {e_prev} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")  # extra blank line separates from Overall output

print("\nOverall macro-F1:")
for ds, seeds_list, seed_key in [("MIMIC-IV", mimic_seeds, "mimic"), ("eICU", eicu_seeds, "eicu")]:
    f1s = [json.load(open(f"{BASE}/ts_per_lab_{seed_key}_s{s}.json"))[seed_key][f"seed{s}"]["overall_macro_f1"]
           for s in SEEDS]
    print(f"  {ds}: {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
