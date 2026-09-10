"""
horizon_matrix.py — build lab x 30-day matrices from horizon_experiment.py output.

Emits, for the days 1..30 sweep (the `original` control row is dropped):
  matrix_pred_class.csv   predicted class name per (lab, day)
  matrix_p_low.csv        mean p(low)    per (lab, day)
  matrix_p_normal.csv     mean p(normal) per (lab, day)
  matrix_p_high.csv       mean p(high)   per (lab, day)
  matrix_heatmap.pdf      heatmaps of the three probability matrices
"""

import os
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import argparse, os
import numpy as np
import pandas as pd

CLASS_NAMES = ["low", "normal", "high"]

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=f"{OUTPUT_ROOT}/labtop/horizon_mimic")
args = ap.parse_args()

df = pd.read_parquet(f"{args.dir}/horizon_predictions.parquet")
sweep = df[df.variant != "original"].copy()
sweep["horizon_days"] = sweep["horizon_days"].astype(int)
n_pat = sweep.groupby("lab_name").icu_id.nunique().max()

# probability matrices (mean over patients; identity when n_patients == 1)
mats = {}
for cls in ["p_low", "p_normal", "p_high"]:
    m = sweep.pivot_table(index="lab_name", columns="horizon_days",
                          values=cls, aggfunc="mean").sort_index()
    mats[cls] = m
    m.round(4).to_csv(f"{args.dir}/matrix_{cls}.csv")

# predicted class = argmax of the mean probabilities
stack = np.stack([mats["p_low"].values, mats["p_normal"].values, mats["p_high"].values], axis=-1)
pred = pd.DataFrame(np.array(CLASS_NAMES)[stack.argmax(-1)],
                    index=mats["p_low"].index, columns=mats["p_low"].columns)
pred.to_csv(f"{args.dir}/matrix_pred_class.csv")

print(f"labs={pred.shape[0]}  days={pred.shape[1]}  patients/lab={n_pat}\n")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 100)
short = pred.copy()
short.index = [i[:30] for i in short.index]
short.columns = [f"d{c}" for c in short.columns]
print("── predicted class, lab x day ──")
print(short.replace({"normal": ".", "low": "L", "high": "H"}).to_string())
print("\n  legend: . = normal, L = low, H = high")

changed = pred.nunique(axis=1)
print(f"\nlabs whose predicted class changes across days 1-30: {(changed > 1).sum()}/{len(pred)}")
for lab in pred.index[changed > 1]:
    row = pred.loc[lab]
    flips = [f"d{d}:{row[d]}" for i, d in enumerate(row.index)
             if i == 0 or row[d] != row[row.index[i-1]]]
    print(f"  {lab}: {' -> '.join(flips)}")

print("\n── p(normal), lab x day (first/last few) ──")
pn = mats["p_normal"]
print(pn[[1, 2, 3, 10, 20, 29, 30]].round(3).to_string())

# heatmaps
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
with PdfPages(f"{args.dir}/matrix_heatmap.pdf") as pdf:
    for cls, cmap in [("p_low", "Blues"), ("p_normal", "Greens"), ("p_high", "Reds")]:
        m = mats[cls]
        fig, ax = plt.subplots(figsize=(11, 0.26 * len(m) + 2.2))
        im = ax.imshow(m.values, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(m.shape[1]), [str(c) for c in m.columns], fontsize=7)
        ax.set_yticks(range(m.shape[0]), [i[:34] for i in m.index], fontsize=7)
        ax.set_xlabel("forecast horizon (days ahead of last observed event)")
        ax.set_title(f"{cls}  —  lab x 30-day horizon  (n={n_pat} patient(s)/lab)")
        fig.colorbar(im, ax=ax, fraction=0.02)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(f"\nWrote matrix_*.csv and matrix_heatmap.pdf → {args.dir}")
