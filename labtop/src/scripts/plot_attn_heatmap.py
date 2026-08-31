"""
Heatmap of first-layer attention weights per target lab (MIMIC only).
Publication-ready version.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

MIMIC_JSON = "/ssd-shared/julian_output/labtop/attn_importance_mimic_s0.json"
OUT_PNG    = "/home/julian_ezra/Labtop_modified/attn_heatmap.png"
OUT_PDF    = "/home/julian_ezra/Labtop_modified/attn_heatmap.pdf"

# ── lab groups with display names ─────────────────────────────────────────────
GROUPS = [
    ("CBC", [
        "red blood cells", "hemoglobin", "hematocrit",
        "mch", "mchc", "mcv", "rdw", "rdw - sd",
        "platelet count", "white blood cells", "lymphocytes",
    ]),
    ("Blood Gas", [
        "ph", "pco2", "po2", "base excess",
        "calculated total co2", "bicarbonate", "oxygen saturation", "lactate",
    ]),
    ("Electrolytes", [
        "sodium", "potassium", "potassium, whole blood", "chloride",
        "calcium, total", "free calcium", "magnesium", "phosphate", "anion gap",
    ]),
    ("Renal", ["creatinine", "urea nitrogen"]),
    ("Liver", [
        "alanine aminotransferase ( alt )", "asparate aminotransferase ( ast )",
        "alkaline phosphatase", "bilirubin, total",
        "lactate dehydrogenase ( ld )", "albumin",
    ]),
    ("Coagulation", ["pt", "inr ( pt )", "ptt"]),
    ("Other", ["glucose", "h", "l", "i", "temperature"]),
]

LABEL_MAP = {
    "red blood cells": "RBC", "hemoglobin": "Hemoglobin", "hematocrit": "Hematocrit",
    "mch": "MCH", "mchc": "MCHC", "mcv": "MCV", "rdw": "RDW", "rdw - sd": "RDW-SD",
    "platelet count": "Platelets", "white blood cells": "WBC", "lymphocytes": "Lymphocytes",
    "ph": "pH", "pco2": "PCO₂", "po2": "PO₂", "base excess": "Base Excess",
    "calculated total co2": "Total CO₂", "bicarbonate": "Bicarbonate",
    "oxygen saturation": "O₂ Sat", "lactate": "Lactate",
    "sodium": "Sodium", "potassium": "Potassium",
    "potassium, whole blood": "Potassium (WB)", "chloride": "Chloride",
    "calcium, total": "Calcium", "free calcium": "Free Calcium",
    "magnesium": "Magnesium", "phosphate": "Phosphate", "anion gap": "Anion Gap",
    "creatinine": "Creatinine", "urea nitrogen": "BUN",
    "alanine aminotransferase ( alt )": "ALT",
    "asparate aminotransferase ( ast )": "AST",
    "alkaline phosphatase": "Alk. Phosphatase", "bilirubin, total": "Bilirubin",
    "lactate dehydrogenase ( ld )": "LDH", "albumin": "Albumin",
    "pt": "PT", "inr ( pt )": "INR(PT)", "ptt": "PTT",
    "glucose": "Glucose", "h": "H", "l": "L", "i": "I", "temperature": "Temperature",
}

COL_MAP = {
    "red blood cells": "RBC", "hemoglobin": "Hemoglobin", "hematocrit": "Hematocrit",
    "mch": "MCH", "mchc": "MCHC", "mcv": "MCV", "rdw": "RDW", "rdw - sd": "RDW-SD",
    "platelet count": "Platelets", "white blood cells": "WBC", "lymphocytes": "Lymphocytes",
    "ph": "pH", "pco2": "PCO₂", "po2": "PO₂", "base excess": "Base Excess",
    "calculated total co2": "Total CO₂", "bicarbonate": "Bicarbonate",
    "oxygen saturation": "O₂ Sat", "lactate": "Lactate",
    "sodium": "Sodium", "potassium": "Potassium",
    "potassium, whole blood": "Potassium (WB)", "chloride": "Chloride",
    "calcium, total": "Calcium", "free calcium": "Free Calcium",
    "magnesium": "Magnesium", "phosphate": "Phosphate", "anion gap": "Anion Gap",
    "creatinine": "Creatinine", "urea nitrogen": "BUN",
    "alanine aminotransferase ( alt )": "ALT",
    "asparate aminotransferase ( ast )": "AST",
    "alkaline phosphatase": "Alk. Phos.", "bilirubin, total": "Bilirubin",
    "lactate dehydrogenase ( ld )": "LDH", "albumin": "Albumin",
    "pt": "PT", "inr ( pt )": "INR(PT)", "ptt": "PTT",
    "glucose": "Glucose",
}

DEMO_PREFIXES = ("AGE", "GENDER", "RACE")
def is_demo(name): return any(name.startswith(p) for p in DEMO_PREFIXES)

# ── load & build matrix ───────────────────────────────────────────────────────
with open(MIMIC_JSON) as f:
    data = json.load(f)

# build ordered rows from groups, only keep labs in data
rows = []
group_boundaries = []  # (start_idx, end_idx, group_name)
for gname, glabs in GROUPS:
    present = [l for l in glabs if l in data]
    if present:
        group_boundaries.append((len(rows), len(rows) + len(present), gname))
        rows.extend(present)

# collect lab columns only (skip demographics)
lab_codes = set()
for lab in rows:
    for e in data[lab]:
        if not is_demo(e["code"]):
            lab_codes.add(e["code"])

# sort columns by total attention weight
col_weights = {c: sum(e["avg_attn"] for lab in rows for e in data[lab] if e["code"] == c)
               for c in lab_codes}
cols = sorted(lab_codes, key=lambda c: -col_weights[c])

# build matrix
col_idx = {c: i for i, c in enumerate(cols)}
mat = np.zeros((len(rows), len(cols)))
for r, lab in enumerate(rows):
    for e in data[lab]:
        if e["code"] in col_idx:
            mat[r, col_idx[e["code"]]] = e["avg_attn"]

# ── plot ──────────────────────────────────────────────────────────────────────
GROUP_COLORS = {
    "CBC": "#4878CF", "Blood Gas": "#6ACC65", "Electrolytes": "#D65F5F",
    "Renal": "#B47CC7", "Liver": "#C4AD66", "Coagulation": "#77BEDB", "Other": "#888888",
}

fig, ax = plt.subplots(figsize=(12, len(rows) * 0.32 + 2.5))

cmap = LinearSegmentedColormap.from_list("attn", ["#f7f7f7", "#d6604d", "#a50026"])
im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, interpolation="nearest")

# group dividers and left annotations
for start, end, gname in group_boundaries:
    if start > 0:
        ax.axhline(start - 0.5, color="#cccccc", linewidth=1.5, linestyle="-")

# light column grid
for x in range(len(cols)):
    ax.axvline(x - 0.5, color="white", linewidth=0.4)

# axis labels
row_labels = [LABEL_MAP.get(r, r.title()) for r in rows]
col_labels = [COL_MAP.get(c, c.title()) for c in cols]

ax.set_yticks(range(len(rows)))
ax.set_yticklabels(row_labels, fontsize=7.5)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7.5)
ax.tick_params(axis="both", length=0)
ax.set_xlim(-0.5, len(cols) - 0.5)

# colorbar
cbar = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
cbar.set_label("Mean attention weight", fontsize=8)
cbar.ax.tick_params(labelsize=7)


plt.subplots_adjust(left=0.18)
plt.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
plt.savefig(OUT_PDF,           bbox_inches="tight")
print(f"Saved → {OUT_PNG}")
print(f"Saved → {OUT_PDF}")
