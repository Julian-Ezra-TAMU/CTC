"""
Generate two LaTeX tables from baseline results:
  Table 1 – Per-lab macro-F1 for Naive / Naive-µ / XGBoost (MIMIC vs eICU).
  Table 2 – Per-lab class prevalence (%low / %normal / %high, MIMIC vs eICU).

Usage:
    python scripts/make_baseline_per_lab_table.py
"""

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import json, numpy as np

SEEDS = [0, 20, 42]
BASE  = f"{OUTPUT_ROOT}/labtop"

# ── load baseline JSONs ────────────────────────────────────────────────────────
def load_baseline(ds):
    out = {}
    for s in SEEDS:
        path = f"{BASE}/baselines_{ds}_s{s}.json"
        try:
            out[s] = json.load(open(path))
        except FileNotFoundError:
            pass
    return out

mimic_bl = load_baseline("mimic")
eicu_bl  = load_baseline("eicu")

m_prev = json.load(open(f"{BASE}/ts_prevalence_mimic.json"))
e_prev = json.load(open(f"{BASE}/ts_prevalence_eicu.json"))

# ── name mappings ──────────────────────────────────────────────────────────────
NAME_MAP = {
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
    "hemoglobin", "hematocrit", "red blood cells", "platelet count",
    "white blood cells", "mcv", "mchc", "mch", "rdw",
    "ph", "pco2", "po2", "oxygen saturation", "base excess", "bicarbonate",
    "sodium", "potassium", "chloride", "calcium, total", "magnesium",
    "phosphate", "anion gap", "glucose",
    "creatinine", "urea nitrogen",
    "albumin", "bilirubin, total", "alkaline phosphatase",
    "asparate aminotransferase ( ast )", "alanine aminotransferase ( alt )",
    "inr ( pt )",
    "lymphocytes",
]

GROUP_BREAKS = {
    "hemoglobin":    "CBC",
    "ph":            "Blood gas",
    "sodium":        "Electrolytes",
    "creatinine":    "Renal",
    "albumin":       "Liver",
    "inr ( pt )":    "Coagulation",
    "lymphocytes":   "Other",
}

MODELS = ["naive", "naive_mu", "xgboost"]
MODEL_LABELS = {"naive": "Naive", "naive_mu": r"Naive-$\mu$", "xgboost": "XGBoost"}

# ── helper: mean ± std across seeds for one lab/model/dataset ─────────────────
def bl_stats(bl_dict, model, lab):
    vals = []
    for s, data in bl_dict.items():
        per = data.get(model, {}).get("per_lab", {})
        if lab in per:
            vals.append(per[lab]["macro_f1"])
    if not vals:
        return None, None
    return np.mean(vals), np.std(vals)

# ── build rows ─────────────────────────────────────────────────────────────────
rows = []
for mlab in ORDERED:
    elab = NAME_MAP.get(mlab)
    if elab is None:
        continue
    entry = {"mlab": mlab, "elab": elab, "pretty": PRETTY.get(mlab, mlab)}
    skip = False
    for model in MODELS:
        mm, ms = bl_stats(mimic_bl, model, mlab)
        em, es = bl_stats(eicu_bl,  model, elab)
        if mm is None or em is None:
            skip = True
            break
        entry[f"m_{model}"] = (mm, ms)
        entry[f"e_{model}"] = (em, es)
    if not skip:
        rows.append(entry)

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 1 — per-lab macro-F1
# ══════════════════════════════════════════════════════════════════════════════
ncols = 1 + len(MODELS) * 2   # lab + (naive, naive_mu, xgboost) × 2 datasets
col_spec = "l" + "cc" * len(MODELS)

mimic_header = r"\multicolumn{3}{c}{\textbf{MIMIC-IV}}"
eicu_header  = r"\multicolumn{3}{c}{\textbf{eICU}}"
sub_header   = " & ".join(MODEL_LABELS[m] for m in MODELS)

print(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Per-lab severity classification macro-F1 for baseline methods across MIMIC-IV and eICU (mean\,$\pm$\,std over 3 seeds).}
\label{tab:baseline_per_lab}""")
print(r"\begin{tabular}{l" + "c" * (len(MODELS) * 2) + "}")
print(r"\toprule")
print(f"& {mimic_header} & {eicu_header} \\\\")
print(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
print(f"\\textbf{{Lab}} & {sub_header} & {sub_header} \\\\")
print(r"\midrule")

for entry in rows:
    mlab = entry["mlab"]
    if mlab in GROUP_BREAKS:
        ncol = 1 + len(MODELS) * 2
        print(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{GROUP_BREAKS[mlab]}}}}} \\\\")
    cells = []
    for model in MODELS:
        mm, ms = entry[f"m_{model}"]
        cells.append(f"{mm:.3f}\\,$\\pm$\\,{ms:.3f}")
    for model in MODELS:
        em, es = entry[f"e_{model}"]
        cells.append(f"{em:.3f}\\,$\\pm$\\,{es:.3f}")
    print(f"\\quad {entry['pretty']} & {' & '.join(cells)} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}""")

# ── overall row ────────────────────────────────────────────────────────────────
print("\nOverall macro-F1:")
for ds, bl_dict in [("MIMIC-IV", mimic_bl), ("eICU", eicu_bl)]:
    for model in MODELS:
        vals = []
        for s, data in bl_dict.items():
            ov = data.get(model, {}).get("overall", {})
            if "macro_f1" in ov:
                vals.append(ov["macro_f1"])
        if vals:
            print(f"  {ds} {MODEL_LABELS[model]}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2 — per-lab class prevalence
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n% ─── TABLE 2: prevalence ──────────────────────────────────────────────")
print(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Per-lab class prevalence (\%low / \%normal / \%high) in the test sets of MIMIC-IV and eICU.}
\label{tab:prevalence}
\begin{tabular}{lcc}
\toprule
\textbf{Lab} & \textbf{MIMIC-IV} & \textbf{eICU} \\
\midrule""")

def fmt_prev(d):
    if d is None:
        return "--"
    lo  = int(round(d["pct_low"]    * 100))
    nor = int(round(d["pct_normal"] * 100))
    hi  = int(round(d["pct_high"]   * 100))
    return f"{lo}\\,/\\,{nor}\\,/\\,{hi}"

for entry in rows:
    mlab = entry["mlab"]
    elab = entry["elab"]
    if mlab in GROUP_BREAKS:
        print(f"\\multicolumn{{3}}{{l}}{{\\textit{{{GROUP_BREAKS[mlab]}}}}} \\\\")
    mp = m_prev.get(mlab)
    ep = e_prev.get(elab)
    print(f"\\quad {entry['pretty']} & {fmt_prev(mp)} & {fmt_prev(ep)} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}""")
