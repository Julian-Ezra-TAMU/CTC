"""
plot_pipeline_detail.py

Regenerates the main architecture figure (pipeline_detail.png / .pdf): an ICU
event stream tokenised into (code, value, time) triplets, fed through causal
transformer layers, producing a 3-way low/normal/high prediction for a masked
query lab.

The original figure was drawn by hand and its source was lost; this script is a
faithful reconstruction, parameterised so variants can be regenerated.

Usage:
    python scripts/plot_pipeline_detail.py                    # with Time-Aware RoPE
    python scripts/plot_pipeline_detail.py --no-rope          # RoPE panel removed
    python scripts/plot_pipeline_detail.py --out fig/arch     # custom stem
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrow, Circle

# ── palette ──────────────────────────────────────────────────────────────────
BLUE_EDGE   = "#2a55a8"
BLUE_OUTER  = "#eaf1fc"
BLUE_LAYER  = "#c3d6f0"
BLUE_TEXT   = "#2a55a8"
GREY_LINE   = "#8a8a8a"
RED         = "#d10a0a"

TOKEN_STYLE = {
    "demo": ("#eaf6ec", "#4a9a5a"),
    "lab":  ("#ddeaf9", "#3b7dd8"),
    "other":("#ededed", "#9a9a9a"),
    "med":  ("#f5e6f5", "#b06ab0"),
    "query":("#fdf3d7", "#e0a020"),
}

# ── canvas: work directly in the figure's pixel space, y increasing downward ──
W, H, DPI = 2000, 995, 200


def rbox(ax, x, y, w, h, fc, ec, lw=1.6, r=9, ls="solid", z=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        mutation_aspect=1.0))


def draw_attn(ax, x0, y0, w, h, seed):
    """Causal (lower-triangular) attention heatmap, 6x6."""
    rs = np.random.RandomState(seed)
    n = 6
    cw, ch = w / n, h / n
    for i in range(n):          # row = query position
        for j in range(n):      # col = key position
            x, y = x0 + j * cw, y0 + i * ch
            if j > i:           # masked future
                fc = "#f4f4f4"
            elif i == n - 1:    # last row: the query token, warmer tones
                fc = ["#fb8a5f", "#fcb79a", "#fdd2c0", "#fbb59a", "#f98a63", RED][j]
            else:
                fc = matplotlib.colors.to_hex(
                    plt.cm.Reds(0.45 + 0.40 * rs.rand()))
            ax.add_patch(Rectangle((x, y), cw, ch, facecolor=fc,
                                   edgecolor="white", linewidth=0.8, zorder=2))
    ax.text(x0 + w / 2, y0 + h - ch * 0.45, "Attn", ha="center", va="center",
            fontsize=7, color="#444444", zorder=3)


def draw_rope(ax, x, y, w, h):
    """Two phase-shifted sinusoids: the time-aware rotary encoding."""
    t = np.linspace(0, 1, 400)
    pad_x, pad_y = 0.07 * w, 0.30 * h
    cx = x + pad_x + t * (w - 2 * pad_x)
    amp = (h - 2 * pad_y) / 2
    mid = y + h * 0.42
    ax.plot(cx, mid - amp * np.sin(2 * np.pi * 2.6 * t),
            color="#3b7dd8", lw=2.0, zorder=3)
    ax.plot(cx, mid - amp * np.cos(2 * np.pi * 2.6 * t),
            color="#e07b28", lw=2.0, ls=(0, (5, 4)), zorder=3)
    ax.text(x + w / 2, y + h * 0.90, "Time-Aware RoPE", ha="center", va="center",
            fontsize=8, fontweight="bold", color=BLUE_TEXT, zorder=3)


def draw_ffn(ax, x, y, w, h):
    """Fully-connected 3 -> 5 -> 3 sketch."""
    cols = [(x + 0.20 * w, 3, "#2b6cb0"),
            (x + 0.50 * w, 5, "#38a169"),
            (x + 0.80 * w, 3, "#c05621")]
    pts = []
    for cx, n, col in cols:
        top, bot = y + 0.16 * h, y + 0.74 * h
        ys = np.linspace(top, bot, n) if n > 1 else [(top + bot) / 2]
        pts.append([(cx, yy) for yy in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                ax.plot([x1, x2], [y1, y2], color="#b9b3d6", lw=0.5, zorder=2)
    for (cx, n, col), layer in zip(cols, pts):
        for (px, py) in layer:
            ax.add_patch(Circle((px, py), 6.5, facecolor=col,
                                edgecolor="none", zorder=3))
    ax.text(x + w / 2, y + h * 0.90, "FFN", ha="center", va="center",
            fontsize=8, fontweight="bold", color=BLUE_TEXT, zorder=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rope", action="store_true",
                    help="drop the Time-Aware RoPE panel from each layer")
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--compact", action="store_true",
                    help="tighter layout: trims padding and dead space")
    ap.add_argument("--scale", type=float, default=1.7,
                    help="PNG resolution multiplier (PDF is vector regardless)")
    ap.add_argument("--out", default="pipeline_detail",
                    help="output stem (writes .png and .pdf)")
    args = ap.parse_args()

    # ── layout table: (roomy) original proportions vs (compact) trimmed ─────
    if args.compact:
        cw, ch = 1960, 790
        OX, OY, OW = 60, 30, 1585
        PAD_TOP, LH, GAP = 34, 190, 12
        PANEL_X, PANEL_END = 400, 1208        # relative to LX
        LABEL_X, LABEL = 1233, "Transformer Layer {}"
        BAR_X, BAR_W, BAR_H, BAR_GAP = 1670, 150, 58, 6
        TY, TH_, TX0 = 560, 145, 45
        LBL_DY, TIME_DY = 58, 122
        LEG_SLOTS = [70, 400, 640, 900, 1170]
    else:
        cw, ch = W, H
        OX, OY, OW = 90, 42, 1550
        PAD_TOP, LH, GAP = 98, 203, 12
        PANEL_X, PANEL_END = 483, 1121
        LABEL_X, LABEL = 1133, "Transformer Layer {}"
        BAR_X, BAR_W, BAR_H, BAR_GAP = 1683, 155, 62, 6
        TY, TH_, TX0 = 683, 155, 72
        LBL_DY, TIME_DY = 62, 130
        LEG_SLOTS = [100, 430, 670, 930, 1200]

    LX, LW = OX + 47, OW - 94
    OH = PAD_TOP * 2 + args.n_layers * LH + (args.n_layers - 1) * GAP
    TW, TGAP = 160, 18
    AXIS_Y = TY + TH_ + 8
    LEG_Y = AXIS_Y + 25
    MID_Y = OY + OH / 2

    fig = plt.figure(figsize=(cw / DPI, ch / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, cw)
    ax.set_ylim(ch, 0)         # y grows downward, matching layout coords
    ax.axis("off")

    # ── encoder outer shell ──────────────────────────────────────────────────
    rbox(ax, OX, OY, OW, OH, BLUE_OUTER, BLUE_EDGE, lw=2.0, r=14)

    # ── transformer layers (drawn bottom-up: layer 1 lowest) ─────────────────
    layer_tops = [OY + PAD_TOP + i * (LH + GAP) for i in range(args.n_layers)][::-1]

    for idx, ly in enumerate(layer_tops):
        layer_no = idx + 1                      # bottom box is layer 1
        rbox(ax, LX, ly, LW, LH, BLUE_LAYER, BLUE_EDGE, lw=1.4, r=10)

        aw, ah, ay = 140, LH - 28, ly + 15
        draw_attn(ax, LX + 8,   ay, aw, ah, seed=10 * layer_no + 1)
        draw_attn(ax, LX + 248, ay, aw, ah, seed=10 * layer_no + 2)

        # white sub-panels: RoPE (optional) + FFN, filling the panel band
        px, py, ph = LX + PANEL_X, ly + 12, LH - 24
        band = PANEL_END - PANEL_X
        if args.no_rope:
            fw = band * 0.74
            fx = px + (band - fw) / 2
            rbox(ax, fx, py, fw, ph, "white", BLUE_EDGE, lw=1.3, r=8)
            draw_ffn(ax, fx, py, fw, ph)
        else:
            rw = band * 0.55
            rbox(ax, px, py, rw, ph, "white", BLUE_EDGE, lw=1.3, r=8)
            draw_rope(ax, px, py, rw, ph)
            fx, fw = px + rw + 10, band - rw - 10
            rbox(ax, fx, py, fw, ph, "white", BLUE_EDGE, lw=1.3, r=8)
            draw_ffn(ax, fx, py, fw, ph)

        ax.text(LX + LABEL_X, ly + LH / 2, LABEL.format(layer_no),
                ha="left", va="center", fontsize=8, color=BLUE_TEXT)

        # residual stream arrow into the layer above
        if idx < len(layer_tops) - 1:
            rx = LX + (PANEL_X + PANEL_END) / 2
            ax.plot([rx, rx], [ly - GAP, ly], color=BLUE_EDGE, lw=1.4,
                    solid_capstyle="butt", zorder=4)

    # ── output head ──────────────────────────────────────────────────────────
    ax.annotate("", xy=(BAR_X - 1, MID_Y), xytext=(OX + OW, MID_Y),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.2))

    bw, bh = BAR_W, BAR_H
    stack_h = 3 * bh + 2 * BAR_GAP
    b0 = MID_Y - stack_h / 2
    bars = [("88%", "High",   "#fdf3d7", "#e0a020", "#d98800", b0, True),
            ("8%",  "Normal", "#f7f7f7", "#cccccc", "#2a55a8", b0 + bh + BAR_GAP, False),
            ("4%",  "Low",    "#f7f7f7", "#cccccc", "#2f9e44", b0 + 2 * (bh + BAR_GAP), False)]
    for pct, name, fc, ec, tc, by, filled in bars:
        rbox(ax, BAR_X, by, bw, bh, fc, ec, lw=1.2, r=4)
        if not filled:
            rbox(ax, BAR_X + 5, by + 5, 18, bh - 10, fc, tc, lw=1.2, r=2,
                 ls=(0, (3, 2)))
        ax.text(BAR_X + bw - 12, by + bh / 2, pct, ha="right", va="center",
                fontsize=9, fontweight="bold", color=tc)
        ax.text(BAR_X + bw + 18, by + bh / 2, name, ha="left", va="center",
                fontsize=11, fontweight="bold" if filled else "normal", color=tc)

    # ── event tokens ─────────────────────────────────────────────────────────
    tokens = [
        ("Age 62",           "Adm.",  "demo",  False),
        ("Male",             "Adm.",  "demo",  False),
        ("White",            "Adm.",  "demo",  False),
        ("IV Line\n(18G)",   "00:03", "other", False),
        ("Hydro-\nmorphon",  "00:15", "med",   False),
        ("RBC 4.3",          "00:43", "lab",   True),
        ("Creatinine\n0.8",  "01:10", "other", False),
        ("Sodium\n136",      "01:10", "other", False),
        ("Hgb\n[?]",         "02:30", "query", True),
    ]
    for i, (label, time, kind, bold) in enumerate(tokens):
        x = TX0 + i * (TW + TGAP)
        fc, ec = TOKEN_STYLE[kind]
        ls = (0, (6, 3)) if kind == "query" else "solid"
        rbox(ax, x, TY, TW, TH_, fc, ec, lw=1.6, r=9, ls=ls)
        ax.text(x + TW / 2, TY + LBL_DY, label, ha="center", va="center",
                fontsize=10, color=RED if kind == "query" else "#222222",
                fontweight="bold" if bold else "normal", linespacing=1.25)
        ax.text(x + TW / 2, TY + TIME_DY, time, ha="center", va="center",
                fontsize=9, fontweight="bold", color="#222222")
        ax.annotate("", xy=(x + TW / 2, OY + OH + 3), xytext=(x + TW / 2, TY - 4),
                    arrowprops=dict(arrowstyle="-|>", color=GREY_LINE, lw=1.0))

    # ── time axis ────────────────────────────────────────────────────────────
    axis_x1 = TX0 + 9 * (TW + TGAP) + 20
    ax.annotate("", xy=(axis_x1, AXIS_Y), xytext=(TX0 - 32, AXIS_Y),
                arrowprops=dict(arrowstyle="-|>", color=GREY_LINE, lw=1.0))
    ax.text(axis_x1 + 10, AXIS_Y, "time", ha="left", va="center", fontsize=10,
            color="#555555")

    # ── legend ───────────────────────────────────────────────────────────────
    legend = [("Demographics (static)", "demo"), ("CBC Lab", "lab"),
              ("Other Event", "other"), ("Medication", "med"),
              ("Query (masked value)", "query")]
    for lx, (label, kind) in zip(LEG_SLOTS, legend):
        fc, ec = TOKEN_STYLE[kind]
        rbox(ax, lx, LEG_Y, 36, 22, fc, ec, lw=1.4, r=4,
             ls=(0, (5, 3)) if kind == "query" else "solid")
        ax.text(lx + 46, LEG_Y + 11, label, ha="left", va="center", fontsize=8.5,
                color="#333333")

    for ext, dpi in (("png", DPI * args.scale), ("pdf", DPI)):
        path = f"{args.out}.{ext}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
