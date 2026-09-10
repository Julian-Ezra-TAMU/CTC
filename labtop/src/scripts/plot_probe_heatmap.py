"""Generate heatmap figure for probe_interactions results."""
import json
import numpy as np
import matplotlib

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

JSON_PATH = f"{OUTPUT_ROOT}/labtop/probe_interactions_mimic.json"
OUT_PNG = f"{OUTPUT_ROOT}/labtop/probe_heatmap.png"
OUT_PDF = f"{OUTPUT_ROOT}/labtop/probe_heatmap.pdf"

with open(JSON_PATH) as f:
    data = json.load(f)["lab_to_lab"]

# ── pretty labels ─────────────────────────────────────────────────────────────
LABELS = {
    "ph":                                   "pH",
    "pco2":                                 "PCO₂",
    "bicarbonate":                          "Bicarbonate",
    "base excess":                          "Base excess",
    "calculated total co2":                 "Total CO₂",
    "lactate":                              "Lactate",
    "po2":                                  "PO₂",
    "oxygen saturation":                    "O₂ sat",
    "sodium":                               "Sodium",
    "chloride":                             "Chloride",
    "potassium":                            "Potassium",
    "magnesium":                            "Magnesium",
    "calcium, total":                       "Calcium",
    "free calcium":                         "Free calcium",
    "phosphate":                            "Phosphate",
    "anion gap":                            "Anion gap",
    "creatinine":                           "Creatinine",
    "urea nitrogen":                        "Urea nitrogen",
    "albumin":                              "Albumin",
    "bilirubin, total":                     "Bilirubin",
    "alanine aminotransferase ( alt )":     "ALT",
    "asparate aminotransferase ( ast )":    "AST",
    "alkaline phosphatase":                 "Alk. phosphatase",
    "lactate dehydrogenase ( ld )":         "LDH",
    "hemoglobin":                           "Hemoglobin",
    "hematocrit":                           "Hematocrit",
    "red blood cells":                      "RBC",
    "mchc":                                 "MCHC",
    "mcv":                                  "MCV",
    "mch":                                  "MCH",
    "rdw":                                  "RDW",
    "rdw - sd":                             "RDW-SD",
    "white blood cells":                    "WBC",
    "lymphocytes":                          "Lymphocytes",
    "pt":                                   "PT",
    "inr ( pt )":                           "INR(PT)",
    "ptt":                                  "PTT",
    "platelet count":                       "Platelet count",
    "temperature":                          "Temperature",
    "glucose":                              "Glucose",
}

# ── category spans (for background bands) ────────────────────────────────────
CATEGORIES = [
    ("Blood gas /\nAcid-base", 8),
    ("Electrolytes", 8),
    ("Renal", 2),
    ("Liver / LFTs", 6),
    ("CBC", 10),
    ("Coagulation", 4),
    ("Other", 2),
]

labs    = list(data.keys())
n_labs  = len(labs)
acc     = np.zeros((n_labs, 2))
sig     = np.zeros((n_labs, 2), dtype=bool)   # binom p < 0.05

for i, lab in enumerate(labs):
    for j, sc in enumerate(["push_low", "push_high"]):
        st = data[lab]["statistics"].get(sc, {})
        acc[i, j] = st.get("accuracy", 0.0)
        sig[i, j] = st.get("binom_pval", 1.0) < 0.05

# ── figure ────────────────────────────────────────────────────────────────────
fig_h = n_labs * 0.175 + 0.7
fig, ax = plt.subplots(figsize=(3.2, fig_h))

# colour map: grey (0) → teal/blue (1)
cmap = mcolors.LinearSegmentedColormap.from_list(
    "probe", ["#e8e8e8", "#1a7abf"], N=256
)

im = ax.imshow(acc, aspect="auto", cmap=cmap, vmin=0, vmax=1,
               interpolation="nearest")

# ── category background bands ─────────────────────────────────────────────────
band_colors = ["#f7f7f7", "#efefef"]
row = 0
for k, (cat_name, n) in enumerate(CATEGORIES):
    ax.axhspan(row - 0.5, row + n - 0.5,
               color=band_colors[k % 2], alpha=0.35, zorder=0)
    row += n

# ── significance stars ────────────────────────────────────────────────────────
for i in range(n_labs):
    for j in range(2):
        val = acc[i, j]
        txt_col = "white" if val > 0.55 else "#333333"
        star = "★ " if sig[i, j] else ""
        ax.text(j, i, f"{star}{val:.0%}", ha="center", va="center",
                fontsize=4.5, color=txt_col, fontweight="bold" if sig[i, j] else "normal")

# ── axes ──────────────────────────────────────────────────────────────────────
ax.set_xticks([0, 1])
ax.set_xticklabels(["Push low", "Push high"], fontsize=6.5)
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")

ax.set_yticks(range(n_labs))
ax.set_yticklabels([LABELS.get(lab, lab) for lab in labs], fontsize=5.5)
ax.tick_params(axis="y", length=0, pad=2)
ax.tick_params(axis="x", length=0, pad=2)

for spine in ax.spines.values():
    spine.set_visible(False)

# ── colourbar ─────────────────────────────────────────────────────────────────
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.10, aspect=35)
cbar.set_label("Accuracy", fontsize=5.5, labelpad=3)
cbar.ax.tick_params(labelsize=4.5)
cbar.outline.set_visible(False)

# ── legend ────────────────────────────────────────────────────────────────────
legend_elements = [Patch(facecolor="#1a7abf", label="★  p < 0.05 (binomial)")]
ax.legend(handles=legend_elements, loc="lower right",
          bbox_to_anchor=(1.62, 0.08), fontsize=4.8,
          frameon=False)

fig.subplots_adjust(left=0.22, right=0.86, top=0.95, bottom=0.01)
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved → {OUT_PNG}")
print(f"Saved → {OUT_PDF}")
