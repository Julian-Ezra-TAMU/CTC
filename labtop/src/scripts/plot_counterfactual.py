"""
plot_counterfactual.py

Readable replacement for attn_counterfactual.png.

The old figure listed all ~30 context events twice, so the two panels were
near-identical walls of text and the reader had to hunt for the two rows that
actually differ.  This version collapses the unchanged context into a muted
summary and gives the whole figure over to what changes: the two perturbed CBC
labs (shown on a shared value scale so the size of the perturbation is visible)
and the prediction flip they cause.

Defaults reproduce the example described in the paper (Sec. Lab-to-Lab
Perturbation Analysis): a 62-year-old male, masked hematocrit query,
Hgb 12.7 -> 26.3 g/dL and RBC 4.3 -> 8.9 M/uL (150% of upper reference bound),
prediction low -> high while ground truth stays low.

Usage:
    python scripts/plot_counterfactual.py
    python scripts/plot_counterfactual.py --spec my_case.json --out fig/cf
"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

W, H, DPI = 1900, 756, 200

INK        = "#1f2933"
MUTED      = "#9aa0a6"
MUTED_FILL = "#f5f6f7"
BLUE_EDGE  = "#3b7dd8"
BLUE_FILL  = "#e5eefb"
RED        = "#d92b2b"
RED_FILL   = "#fdecec"
AMBER      = "#e0a020"
AMBER_FILL = "#fdf3d7"
BAND       = "#cfe8d4"
GREEN      = "#2f9e44"

# ── the case being illustrated ───────────────────────────────────────────────
DEFAULT_SPEC = {
    "demographics": ["Age 62", "Male", "White"],
    "n_hidden": 29,
    "target": "Hematocrit",
    "target_short": "Hct",
    "labs": [
        {"name": "Hgb", "unit": "g/dL",  "orig": 12.7, "cf": 26.3, "ref": [13.15, 16.4]},
        {"name": "RBC", "unit": "M/µL", "orig": 4.3, "cf": 8.9,  "ref": [4.2, 5.8]},
    ],
    "pred_orig": "LOW",
    "pred_cf":   "HIGH",
    "ground_truth": "Low",
    "relation": "Hct  ≈  3 × Hgb",
}


# Full event sequence, transcribed from the original long-form figure
# (attn_counterfactual_old_longform.png).  "cbc" marks the CBC panel labs the
# old figure tinted blue; "chg" carries the perturbed value.
FULL_EVENTS = [
    ("Age  62.0",      None,  "demo",  "Adm."),
    ("Gender_M",       None,  "demo",  ""),
    ("Race_White",     None,  "demo",  ""),
    ("Lr",             None,  "other", "00:00"),
    ("Hydromorphon",   None,  "other", ""),
    ("18G",            None,  "other", "00:03"),
    ("20G",            None,  "other", "00:04"),
    ("18G",            None,  "other", ""),
    ("Mrsa Screen",    None,  "other", "00:06"),
    ("Hydromorphon",   None,  "other", "00:15"),
    ("Ekg",            None,  "other", "00:16"),
    ("Nasal Swab",     None,  "other", ""),
    ("RBC",            4.3,   "cbc",   "00:43"),
    ("WBC",            8.6,   "cbc",   ""),
    ("RDW - SD",       43.8,  "other", ""),
    ("Alanine Amin",   34.0,  "other", ""),
    ("Alkaline Pho",   72.0,  "other", ""),
    ("Anion Gap",      13.0,  "other", ""),
    ("Asparate Ami",   45.0,  "other", ""),
    ("Chloride",       100.0, "other", ""),
    ("Bilirubin, T",   2.4,   "other", ""),
    ("Ca",             8.8,   "other", ""),
    ("RDW",            13.5,  "cbc",   ""),
    ("Creatinine",     0.8,   "other", ""),
    ("Magnesium",      1.6,   "other", ""),
    ("Phosphate",      3.9,   "other", ""),
    ("Sodium",         136.0, "other", ""),
    ("Urea Nitroge",   16.0,  "other", ""),
    ("Bicarbonate",    27.0,  "other", ""),
    ("PLT",            101.0, "cbc",   ""),
    ("Potassium",      4.1,   "other", ""),
    ("MCHC",           33.4,  "cbc",   ""),
    ("MCH",            29.7,  "cbc",   ""),
    ("Hgb",            12.7,  "cbc",   ""),
]
CHANGES = {"RBC": 8.9, "Hgb": 26.3}


def rbox(ax, x, y, w, h, fc, ec, lw=1.4, r=8, ls="solid", z=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def value_track(ax, x, y, w, value, ref, vmax, color, dot_r=7.5, ghost=None):
    """Horizontal scale with the reference band shaded and the value marked.

    Both panels share `vmax`, so the reader can compare dot positions across
    the perturbation directly.
    """
    ax.plot([x, x + w], [y, y], color="#d3d7db", lw=3.0,
            solid_capstyle="round", zorder=2)
    lo = x + (ref[0] / vmax) * w
    hi = x + (ref[1] / vmax) * w
    ax.plot([lo, hi], [y, y], color=BAND, lw=9.0,
            solid_capstyle="butt", zorder=3)
    ax.text(lo, y + 17, "ref", ha="left", va="center", fontsize=6,
            color="#7a8a7d", zorder=4)
    px = x + (min(value, vmax) / vmax) * w
    ax.plot([lo if value > ref[1] else px, px if value > ref[1] else hi],
            [y, y], color=color, lw=2.0, alpha=0.35, zorder=3)
    if ghost is not None:
        gx = x + (min(ghost, vmax) / vmax) * w
        ax.add_patch(Circle((gx, y), dot_r - 1.5, facecolor="white",
                            edgecolor="#9aa0a6", linewidth=1.3, zorder=4))
        ax.annotate("", xy=(px - dot_r - 2, y), xytext=(gx + dot_r, y),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.6",
                                    color=color, lw=1.5, alpha=0.85))
        ax.text(gx, y - 15, "was", ha="center", va="center", fontsize=6.5,
                color="#8b9096")
    ax.add_patch(Circle((px, y), dot_r, facecolor=color, edgecolor="white",
                        linewidth=1.4, zorder=5))


def draw_panel(ax, px, py, pw, ph, spec, cf):
    """One side of the comparison. cf=False -> original, cf=True -> perturbed.

    Returns the y of each row so the caller can draw cross-panel connectors.
    """
    rbox(ax, px, py, pw, ph, "white", "#c9d1d9", lw=1.8, r=12)
    ys = {"demo": [], "labs": []}

    ban_fc, ban_ec, ban_tc = ((RED, RED, "white") if cf
                              else ("#5a6672", "#5a6672", "white"))
    rbox(ax, px + 1, py + 1, pw - 2, 52, ban_fc, ban_ec, lw=1.2, r=11, z=2)
    title = "COUNTERFACTUAL" if cf else "ORIGINAL"
    sub = (f"{len(spec['labs'])} values overwritten" if cf
           else "as recorded for this patient")
    ax.text(px + 24, py + 20, title, ha="left", va="center",
            fontsize=11.5, fontweight="bold", color=ban_tc, zorder=3)
    ax.text(px + 24, py + 39, sub, ha="left", va="center", fontsize=7.5,
            color=ban_tc, alpha=0.9, style="italic", zorder=3)
    ax.text(px + pw - 24, py + 28, "perturbed" if cf else "observed",
            ha="right", va="center", fontsize=9.5, fontweight="bold",
            color=ban_tc, alpha=0.95, zorder=3)

    y = py + 86
    for d in spec["demographics"]:
        rbox(ax, px + 22, y - 13, pw - 44, 27, MUTED_FILL, "#e6e8ea", lw=1.0, r=5)
        ax.text(px + 38, y, d, ha="left", va="center", fontsize=9, color=MUTED)
        ys["demo"].append(y)
        y += 34

    ax.text(px + 38, y + 2, f"⋯  {spec['n_hidden']} more events  ·  unchanged",
            ha="left", va="center", fontsize=8.5, color=MUTED, style="italic")
    ys["demo"].append(y + 2)
    y += 40

    vmax_all = [max(l["cf"], l["ref"][1]) * 1.12 for l in spec["labs"]]
    for lab, vmax in zip(spec["labs"], vmax_all):
        val = lab["cf"] if cf else lab["orig"]
        col = RED if cf else BLUE_EDGE
        fc, ec = (RED_FILL, RED) if cf else (BLUE_FILL, BLUE_EDGE)
        rbox(ax, px + 22, y - 22, pw - 44, 52, fc, ec, lw=1.6, r=7)
        ax.text(px + 34, y, "▸", ha="left", va="center", fontsize=10, color=col)
        ax.text(px + 56, y, lab["name"], ha="left", va="center",
                fontsize=11, fontweight="bold", color=col)
        ys["labs"].append(y)
        ax.text(px + 215, y, f"{val:g}", ha="right", va="center",
                fontsize=12, fontweight="bold", color=col)
        ax.text(px + 224, y + 1, lab["unit"], ha="left", va="center",
                fontsize=7.5, color=col, alpha=0.75)
        value_track(ax, px + 300, y, pw - 340, val, lab["ref"], vmax, col,
                    ghost=lab["orig"] if cf else None)
        if cf:
            ax.text(px + pw + 16, y, "↑", ha="left", va="center",
                    fontsize=17, fontweight="bold", color=RED)
        y += 62

    y += 4
    rbox(ax, px + 22, y - 22, pw - 44, 46, AMBER_FILL, AMBER, lw=1.7, r=7,
         ls=(0, (6, 3)))
    ax.text(px + 40, y, spec["target_short"], ha="left", va="center",
            fontsize=11, fontweight="bold", color="#a06a00")
    ax.text(px + 215, y, "[ ? ]", ha="right", va="center", fontsize=12,
            fontweight="bold", color="#a06a00")
    ax.text(px + 300, y, "masked query", ha="left", va="center", fontsize=8.5,
            color="#a06a00", alpha=0.85)
    return ys


def render_full(spec, out, scale):
    """Every event listed in both columns, with the changed rows called out."""
    PITCH, RH = 33, 27
    TIME_X, CW, GUT = 132, 620, 250
    LX = TIME_X + 18
    RX = LX + CW + GUT
    top = 176
    n = len(FULL_EVENTS)
    cw_px = RX + CW + 130
    ch_px = top + n * PITCH + 150

    fig = plt.figure(figsize=(cw_px / DPI, ch_px / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, cw_px); ax.set_ylim(ch_px, 0); ax.axis("off")

    # column banners — which side is which
    for px, title, sub, fc in (
            (LX, "ORIGINAL", "as recorded for this patient", "#5a6672"),
            (RX, "PERTURBED", f"{len(CHANGES)} values overwritten", RED)):
        rbox(ax, px, 74, CW, 54, fc, fc, lw=1.2, r=10)
        ax.text(px + 20, 93, title, ha="left", va="center", fontsize=12.5,
                fontweight="bold", color="white")
        ax.text(px + 20, 113, sub, ha="left", va="center", fontsize=8,
                color="white", alpha=0.9, style="italic")
        ax.text(px + CW - 20, 101, "observed" if fc != RED else "perturbed",
                ha="right", va="center", fontsize=9.5, fontweight="bold",
                color="white", alpha=0.95)

    ax.text(TIME_X - 6, 101, "time", ha="right", va="center", fontsize=8.5,
            color=MUTED, style="italic")

    STYLE = {"demo":  (MUTED_FILL, "#e4e7ea", MUTED),
             "other": (MUTED_FILL, "#e4e7ea", "#6b7480"),
             "cbc":   ("#eef4fc", "#cfe0f5", "#3f6fa8")}

    for i, (name, val, kind, tstamp) in enumerate(FULL_EVENTS):
        y = top + i * PITCH
        changed = name in CHANGES
        if tstamp:
            ax.text(TIME_X - 6, y, tstamp, ha="right", va="center", fontsize=7.5,
                    color=MUTED, style="italic")

        for px, is_cf in ((LX, False), (RX, True)):
            show = CHANGES[name] if (changed and is_cf) else val
            if changed:
                fc, ec, tc = ((RED_FILL, RED, RED) if is_cf
                              else ("#fff6f6", "#f0a8a8", "#b03030"))
                lw = 1.9 if is_cf else 1.4
            else:
                fc, ec, tc = STYLE[kind]
                lw = 1.0
            rbox(ax, px, y - RH / 2, CW, RH, fc, ec, lw=lw, r=6)
            ax.text(px + 16, y, name, ha="left", va="center",
                    fontsize=9, fontweight="bold" if changed else "normal",
                    color=tc)
            if show is not None:
                ax.text(px + CW - 16, y, f"{show:g}", ha="right", va="center",
                        fontsize=9.5 if changed else 9,
                        fontweight="bold" if changed else "normal", color=tc)
            if changed and is_cf:
                ax.text(px + CW - 78, y, f"was {val:g}  →", ha="right",
                        va="center", fontsize=7.5, color="#9a6a6a")
                ax.text(px + CW + 14, y, "↑", ha="left", va="center",
                        fontsize=14, fontweight="bold", color=RED)

        # the callout across the gutter
        if changed:
            ax.annotate("", xy=(RX - 8, y), xytext=(LX + CW + 8, y),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.75",
                                        color=RED, lw=2.0))
            gm = (LX + CW + RX) / 2
            ax.text(gm, y - 14, f"{val:g}  →  {CHANGES[name]:g}", ha="center",
                    va="center", fontsize=9.5, fontweight="bold", color=RED)
            ax.text(gm, y + 15, f"CHANGED  ×{CHANGES[name] / val:.1f}",
                    ha="center", va="center", fontsize=7.5, color=RED, alpha=0.85)
        elif i % 1 == 0:
            ax.text((LX + CW + RX) / 2, y, "=", ha="center", va="center",
                    fontsize=8.5, color="#d3d8dd")

    # prediction row
    by = top + n * PITCH + 12
    for px, pred, filled in ((LX, spec["pred_orig"], False),
                             (RX, spec["pred_cf"], True)):
        fc, ec, tc = ((AMBER_FILL, AMBER, "#a06a00") if filled
                      else ("#eef1f4", "#c9d1d9", "#54606d"))
        rbox(ax, px, by, CW, 56, fc, ec, lw=2.0 if filled else 1.4, r=8)
        ax.text(px + 20, by + 28, f"Predict → {spec['target']}", ha="left",
                va="center", fontsize=10, color=tc)
        ax.text(px + CW - 20, by + 28, pred, ha="right", va="center",
                fontsize=15, fontweight="bold", color=tc)

    gt = spec["ground_truth"]
    ax.text(LX + CW / 2, by + 78, f"ground truth: {gt}   ✓ correct",
            ha="center", va="center", fontsize=9, color=GREEN)
    ax.text(RX + CW / 2, by + 78, f"ground truth: {gt}   ✗ flipped",
            ha="center", va="center", fontsize=9, color=RED)
    ax.text((LX + CW + RX) / 2, by + 28, "⟹", ha="center", va="center",
            fontsize=20, color=INK)

    # legend
    lg = [("CBC lab", "#eef4fc", "#cfe0f5"), ("other event", MUTED_FILL, "#e4e7ea"),
          ("changed", RED_FILL, RED)]
    lx = LX
    for lab, fc, ec in lg:
        rbox(ax, lx, 26, 26, 17, fc, ec, lw=1.3, r=4)
        ax.text(lx + 34, 35, lab, ha="left", va="center", fontsize=8.5,
                color="#48515b")
        # measured-ish advance: fixed per-char width was too tight for "other event"
        lx += 34 + len(lab) * 7.4 + 46
    ax.text(RX + CW, 35, spec["relation"], ha="right", va="center",
            fontsize=11, fontweight="bold", color="#1d4f91")

    for ext, dpi in (("png", DPI * scale), ("pdf", DPI)):
        path = f"{out}.{ext}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="", help="JSON overriding the case shown")
    ap.add_argument("--layout", choices=["compact", "full"], default="compact",
                    help="compact: context collapsed; full: every event listed")
    ap.add_argument("--out",  default="")
    ap.add_argument("--scale", type=float, default=1.7,
                    help="PNG resolution multiplier (PDF is vector regardless)")
    args = ap.parse_args()

    spec = dict(DEFAULT_SPEC)
    if args.spec:
        with open(args.spec) as f:
            spec.update(json.load(f))
    out = args.out or ("attn_counterfactual_full" if args.layout == "full"
                       else "attn_counterfactual")
    if args.layout == "full":
        render_full(spec, out, args.scale)
        return

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

    PW, PH, PY = 600, 404, 96
    LX, RX = 70, 1160

    rows_l = draw_panel(ax, LX, PY, PW, PH, spec, cf=False)
    draw_panel(ax, RX, PY, PW, PH, spec, cf=True)

    # ── wire the panels together row by row ──────────────────────────────────
    mx0, mx1 = LX + PW + 16, RX - 16
    mid = (mx0 + mx1) / 2

    # unchanged rows get a quiet "=" so "all else fixed" is shown, not just said
    for ry in rows_l["demo"]:
        ax.text(mid, ry, "=", ha="center", va="center", fontsize=11,
                color="#c2c8ce")

    # each perturbed lab gets its own labelled arrow across the gap
    for ry, lab in zip(rows_l["labs"], spec["labs"]):
        ax.annotate("", xy=(mx1, ry), xytext=(mx0, ry),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.8",
                                    color=RED, lw=2.2, shrinkA=0, shrinkB=0))
        ax.text(mid, ry - 15, f"{lab['orig']:g}  →  {lab['cf']:g}",
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=RED)
        ax.text(mid, ry + 17, f"×{lab['cf'] / lab['orig']:.1f}", ha="center",
                va="center", fontsize=8, color=RED, alpha=0.8)

    n_ch = len(spec["labs"])
    ax.text(mid, 46, "perturb", ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=RED)
    ax.text(mid, 70, f"{n_ch} values changed  ·  all else fixed", ha="center",
            va="center", fontsize=8.5, color=MUTED, style="italic")

    # ── prediction bars ──────────────────────────────────────────────────────
    BY, BH = 536, 66
    for px, pred, filled in ((LX, spec["pred_orig"], False),
                             (RX, spec["pred_cf"], True)):
        fc, ec, tc = ((AMBER_FILL, AMBER, "#a06a00") if filled
                      else ("#eef1f4", "#c9d1d9", "#54606d"))
        rbox(ax, px, BY, PW, BH, fc, ec, lw=2.2 if filled else 1.5, r=9)
        ax.text(px + PW / 2 - 44, BY + BH / 2, "Predict:", ha="right",
                va="center", fontsize=11, color=tc)
        ax.text(px + PW / 2 - 30, BY + BH / 2, pred, ha="left", va="center",
                fontsize=17, fontweight="bold", color=tc)

    ax.annotate("", xy=(RX - 30, BY + BH / 2), xytext=(LX + PW + 30, BY + BH / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.9",
                                color=INK, lw=3.0))

    gt = spec["ground_truth"]
    ax.text(LX + PW / 2, BY + BH + 26, f"ground truth: {gt}   ✓ correct",
            ha="center", va="center", fontsize=9.5, color=GREEN)
    ax.text(RX + PW / 2, BY + BH + 26,
            f"ground truth: {gt}   ✗ flipped by the perturbation",
            ha="center", va="center", fontsize=9.5, color=RED)

    # ── the relationship the flip demonstrates ───────────────────────────────
    rbox(ax, W / 2 - 190, 676, 380, 52, "#eef4fb", BLUE_EDGE, lw=1.5, r=10)
    ax.text(W / 2, 702, spec["relation"], ha="center", va="center", fontsize=13,
            fontweight="bold", color="#1d4f91")

    for ext, dpi in (("png", DPI * args.scale), ("pdf", DPI)):
        path = f"{out}.{ext}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
