"""
Heatmap of first-layer attention weights per target lab (MIMIC + eICU).
Rows = target labs, Columns = top attended input codes.
Demographic codes are separated from lab codes with a divider.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import re

MIMIC_JSON = "/ssd-shared/julian_output/labtop/attn_importance_mimic_s0.json"
EICU_JSON  = "/ssd-shared/julian_output/labtop/attn_importance_eicu_s0.json"
OUT_PNG    = "/home/julian_ezra/Labtop_modified/attn_heatmap.png"
OUT_PDF    = "/home/julian_ezra/Labtop_modified/attn_heatmap.pdf"

# ── physiological lab order ───────────────────────────────────────────────────
LAB_ORDER_MIMIC = [
    # CBC
    "red blood cells", "hemoglobin", "hematocrit", "mch", "mchc", "mcv",
    "rdw", "rdw - sd", "platelet count", "white blood cells",
    "lymphocytes",
    # Blood gas
    "ph", "pco2", "po2", "base excess", "calculated total co2",
    "bicarbonate", "oxygen saturation", "lactate",
    # Electrolytes
    "sodium", "potassium", "potassium, whole blood", "chloride",
    "calcium, total", "free calcium", "magnesium", "phosphate",
    "anion gap",
    # Renal
    "creatinine", "urea nitrogen",
    # Liver/enzyme
    "alanine aminotransferase ( alt )", "asparate aminotransferase ( ast )",
    "alkaline phosphatase", "bilirubin, total",
    "lactate dehydrogenase ( ld )", "albumin",
    # Coagulation
    "pt", "inr ( pt )", "ptt",
    # Other
    "glucose", "h", "l", "i", "temperature",
]

LAB_ORDER_EICU = [
    # CBC
    "rbc", "hgb", "hct", "mch", "mchc", "mcv", "rdw", "mpv",
    "platelets x 1000", "wbc x 1000",
    "polys", "lymphocytes", "monos", "eos", "basos",
    # Blood gas
    "ph", "paco2", "pao2", "base excess", "hco3",
    "bicarbonate", "o2 sat",
    # Electrolytes
    "sodium", "potassium", "chloride", "calcium",
    "magnesium", "phosphate", "anion gap",
    # Renal
    "creatinine", "bun",
    # Liver/enzyme
    "alt", "ast", "alkaline phos.", "total bilirubin",
    "albumin", "total protein",
    # Coagulation
    "pt - inr",
    # Other
    "glucose", "bedside glucose",
]

DEMO_PREFIXES = ("AGE", "GENDER", "RACE")

def is_demo(name):
    return any(name.startswith(p) for p in DEMO_PREFIXES)

def short_label(name, maxlen=28):
    return name if len(name) <= maxlen else name[:maxlen-1] + "…"

def build_matrix(data, lab_order):
    """Build heatmap matrix: rows=labs, cols=codes (lab codes | demo codes)."""
    # collect all codes that appear in any top-5
    lab_codes, demo_codes = set(), set()
    for lab, entries in data.items():
        for e in entries:
            (demo_codes if is_demo(e["code"]) else lab_codes).add(e["code"])

    # sort lab codes by total weight descending, demos alphabetically
    all_weights = {c: 0.0 for c in lab_codes | demo_codes}
    for entries in data.values():
        for e in entries:
            all_weights[e["code"]] += e["avg_attn"]

    lab_cols  = sorted(lab_codes,  key=lambda c: -all_weights[c])
    demo_cols = sorted(demo_codes)
    cols = lab_cols + demo_cols

    # restrict rows to labs present in data, keeping physiological order
    rows = [l for l in lab_order if l in data]
    # append any labs in data not in the order list
    extra = [l for l in sorted(data) if l not in rows]
    rows += extra

    # build matrix
    col_idx = {c: i for i, c in enumerate(cols)}
    mat = np.zeros((len(rows), len(cols)))
    for r, lab in enumerate(rows):
        for e in data[lab]:
            c = e["code"]
            if c in col_idx:
                mat[r, col_idx[c]] = e["avg_attn"]

    return mat, rows, cols, len(lab_cols)


def plot_heatmap(ax, mat, row_labels, col_labels, n_lab_cols, title, cmap="YlOrRd"):
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0,
                   interpolation="nearest")

    # divider between lab cols and demo cols
    ax.axvline(n_lab_cols - 0.5, color="white", linewidth=2.5, linestyle="--")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([short_label(c, 22) for c in col_labels],
                       rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([short_label(c, 32) for c in row_labels], fontsize=7)

    # colour x-tick labels: labs in black, demos in steelblue
    for i, tick in enumerate(ax.get_xticklabels()):
        tick.set_color("steelblue" if i >= n_lab_cols else "black")

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(axis="both", length=0)

    # light grid
    for x in range(len(col_labels)):
        ax.axvline(x - 0.5, color="white", linewidth=0.3)
    for y in range(len(row_labels)):
        ax.axhline(y - 0.5, color="white", linewidth=0.3)

    return im


# ── load data ─────────────────────────────────────────────────────────────────
with open(MIMIC_JSON) as f: mimic = json.load(f)
with open(EICU_JSON)  as f: eicu  = json.load(f)

m_mat, m_rows, m_cols, m_nlc = build_matrix(mimic, LAB_ORDER_MIMIC)
e_mat, e_rows, e_cols, e_nlc = build_matrix(eicu,  LAB_ORDER_EICU)

# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, max(len(m_rows), len(e_rows)) * 0.36 + 4))
gs  = gridspec.GridSpec(1, 2, wspace=0.55)

ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

im1 = plot_heatmap(ax1, m_mat, m_rows, m_cols, m_nlc,
                   "MIMIC — First-Layer Attention Weights")
im2 = plot_heatmap(ax2, e_mat, e_rows, e_cols, e_nlc,
                   "eICU — First-Layer Attention Weights")

# shared colorbar
cbar = fig.colorbar(im1, ax=[ax1, ax2], shrink=0.55, pad=0.02,
                    label="Mean attention weight")
cbar.ax.tick_params(labelsize=8)

legend_patches = [
    Patch(facecolor="black",    label="Lab codes"),
    Patch(facecolor="steelblue", label="Demographic codes"),
]
fig.legend(handles=legend_patches, loc="lower center", ncol=2,
           fontsize=9, bbox_to_anchor=(0.5, -0.01))

fig.suptitle("Top-5 Input Codes Attended by Each Target Lab (Layer 1, Seed 0)",
             fontsize=13, fontweight="bold", y=1.01)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
plt.savefig(OUT_PDF,           bbox_inches="tight")
print(f"Saved → {OUT_PNG}")
print(f"Saved → {OUT_PDF}")
