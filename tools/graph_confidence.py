"""
RadarDet graph confidence

Cell value L (log-odds) vs output confidence p = 1 - 1/(1 + e^L), with the hit, threshold and cap values.

Run it as:
    python3 tools/graph_confidence.py --out output/grid_explainer/4_confidence.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HIT, L_OCC, L_MAX = 0.85, 2.2, 5.0
INK, SUB, BLUE, PINK, GREEN, AMBER = "#1F2937", "#4B5563", "#3B82F6", "#DB2777", "#22C55E", "#F59E0B"


def conf(L):
    return 1 - 1 / (1 + np.exp(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/grid_explainer/4_confidence.png")
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": SUB,
                         "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB})
    fig, ax = plt.subplots(figsize=(8, 4.2))

    L = np.linspace(-5, 6, 500)
    ax.plot(L, conf(L), color="#D1D5DB", lw=2, zorder=1)                 # full sigmoid
    Lu = np.linspace(0, L_MAX, 300)
    ax.plot(Lu, conf(Lu), color=BLUE, lw=2.8, zorder=2, label="range used by the grid (0 ≤ L ≤ L_MAX)")

    # regions
    ax.axvspan(-5, 0, color="#F3F4F6", zorder=0)
    ax.text(-2.5, 0.80, "L < 0: evidence of free space\n(never used: radar gives no free-space info)",
            ha="center", va="top", fontsize=8, color=SUB)
    ax.axvspan(L_OCC, L_MAX, color="#DCFCE7", zorder=0)
    ax.text((L_OCC + L_MAX) / 2, 0.28, "reported as occupied\nconfidence 0.90 – 0.99",
            ha="center", va="center", fontsize=8.5, color="#15803D")

    # threshold and cap
    for x, col, name in ((L_OCC, GREEN, f"L_OCC = {L_OCC}"), (L_MAX, PINK, f"L_MAX = {L_MAX}")):
        ax.axvline(x, color=col, lw=1.2, ls="--", zorder=1)
        ax.text(x + 0.06, 0.04, name, color=col, fontsize=8.5, rotation=90, va="bottom")
    ax.axhline(conf(L_OCC), color=GREEN, lw=0.8, ls=":", zorder=1)

    # points: prior, 1-3 hits, cap
    pts = [(0.0, "start / cleared\nL = 0 → 0.50", (10, -26)),
           (HIT, "1 hit\n0.70", (8, -26)),
           (2 * HIT, "2 hits\n0.85", (8, -26)),
           (3 * HIT, "3 hits (same cycle)\n0.93", (8, -30)),
           (L_MAX, "cap\n0.993", (-30, -30))]
    for x, label, off in pts:
        ax.plot(x, conf(x), "o", color=AMBER if x != L_MAX else PINK, ms=7, mec="white", mew=1.3, zorder=4)
        ax.annotate(label, (x, conf(x)), xytext=off, textcoords="offset points", fontsize=8, color=INK)

    ax.set_xlim(-5, 6)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("cell value L (log-odds)")
    ax.set_ylabel("confidence  p = 1 − 1 / (1 + e^L)")
    ax.set_title(f"Cell value → confidence  (each hit adds HIT = {HIT}; threshold L = {L_OCC} ⇔ p = 0.90)",
                 loc="left", fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.35), fontsize=8, frameon=False)
    ax.grid(color="#F3F4F6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("->", args.out)


if __name__ == "__main__":
    main()
