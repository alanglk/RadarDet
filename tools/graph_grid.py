"""
RadarDet graph grid

Explainer figures for the circular-buffer occupancy grid (Grid in src/pipeline.py): global cells vs
memory slots in 1D and 2D, and how follow() moves the window with the tram.

Run it as:
    python3 tools/graph_grid.py --out output/grid_explainer
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

# pastel palette (fill, stroke)
BLUE = ("#DBEAFE", "#3B82F6")
AMBER = ("#FEF3C7", "#F59E0B")
GREEN = ("#DCFCE7", "#22C55E")
PINK = ("#FCE7F3", "#DB2777")
VIOLET = ("#EDE9FE", "#8B5CF6")
GREY = ("#F3F4F6", "#9CA3AF")
INK, SUB = "#1F2937", "#4B5563"

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": SUB,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB})


def cell(ax, x, y, colors, text="", hatch=None, lw=1.0, fs=8, w=1.0, h=1.0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=colors[0], edgecolor=colors[1], lw=lw, hatch=hatch))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def band(old, new, n):
    """Global indices that leave the window when its origin moves from old to new."""
    if new > old:
        return range(old, min(new, old + n))
    return range(max(new + n, old), old + n)


# ---------------------------------------------------------------- 1. 1D circular buffer
def fig_1d(path):
    N = 8
    evidence = {2: 1.7, 5: 2.6}                  # global cell -> log-odds (e.g. two poles)
    states = [(0, "Window at ox = 0: global cells 0-7"),
              (3, "Tram moves, window at ox = 3: global cells 3-10")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6))
    for ax, (ox, title) in zip(axes, states):
        entering = set(range(8, 11)) if ox == 3 else set()
        # global row (fixed to the ground)
        for g in range(-3, 14):
            inside = ox <= g < ox + N
            col = (AMBER if g in entering else GREEN if ox == 3 else BLUE) if inside else GREY
            cell(ax, g, 2.2, col, str(g), lw=1.6 if inside else 0.8)
            if g in evidence:
                ax.plot(g + 0.5, 3.45, marker="^", color=PINK[1], ms=8)
        ax.add_patch(Rectangle((ox, 2.2), N, 1, fill=False, edgecolor=INK, lw=2.2))
        ax.text(-3.2, 2.7, "global cell  gx", ha="right", va="center", fontsize=9, color=SUB)
        # slot row (memory)
        for s in range(N):
            g = ox + (s - ox) % N                # global cell stored in slot s
            col = AMBER if g in entering else GREEN if ox == 3 else BLUE
            val = evidence.get(g, 0.0) if g not in entering else 0.0
            cell(ax, s + 3, 0, col, f"slot {s}\ngx={g}\nL={val:.1f}", hatch="//" if g in entering else None, fs=7.5)
            arrow = FancyArrowPatch((g + 0.5, 2.2), (s + 3.5, 1.0), arrowstyle="-|>", mutation_scale=9,
                                    color=AMBER[1] if g in entering else SUB, lw=0.9,
                                    connectionstyle="arc3,rad=0.0", alpha=0.9)
            ax.add_patch(arrow)
        ax.text(2.8, 0.5, "array  L[gx % N]", ha="right", va="center", fontsize=9, color=SUB)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlim(-6.5, 19.5)
        ax.set_ylim(-0.3, 3.8)
        ax.set_aspect("equal")
        ax.axis("off")
    axes[1].text(11.4, 0.5, "slots 0-2 held cells 0-2 (left the window):\ncleared, now hold cells 8-10.\n"
                 "Slots 3-7 untouched: the pole at gx=5\nkeeps L=2.6, nothing is copied.",
                 ha="left", va="center", fontsize=8, color=SUB)
    axes[0].text(11.4, 0.5, "slot = gx % N   (N = 8)\nN consecutive cells -> N different slots",
                 ha="left", va="center", fontsize=8, color=SUB)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. 2D window shift
def fig_2d(path):
    N = 8
    A, B = (0, 0), (3, 1)                        # window origins before / after
    objects = {(4, 2): "pole", (6, 5): "box", (1, 6): "pole"}   # global cells with evidence
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})

    # (a) the ground: infinite chessboard, two windows
    ax = axes[0]
    for gx in range(-1, 12):
        for gy in range(-1, 10):
            cell(ax, gx, gy, ("white", "#E5E7EB"), lw=0.5)
    for (gx, gy), name in objects.items():
        cell(ax, gx, gy, PINK, "", lw=1.2)
        ax.text(gx + 0.5, gy + 0.5, name[0].upper(), ha="center", va="center", fontsize=8, color=PINK[1], weight="bold")
    ax.add_patch(Rectangle(A, N, N, fill=False, edgecolor=BLUE[1], lw=2.2, label="window before (ox, oy) = (0, 0)"))
    ax.add_patch(Rectangle(B, N, N, fill=False, edgecolor=VIOLET[1], lw=2.2, ls="--",
                           label="window after (ox, oy) = (3, 1)"))
    ax.set_xlim(-1, 12)
    ax.set_ylim(-1, 10)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-1, 12) + 0.5, [str(i) for i in range(-1, 12)], fontsize=7)
    ax.set_yticks(np.arange(-1, 10) + 0.5, [str(i) for i in range(-1, 10)], fontsize=7)
    ax.set_xlabel("global gx (fixed to the ground)")
    ax.set_ylabel("global gy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5, frameon=False, ncol=2)
    ax.set_title("a) Ground: global cells never move", loc="left", fontsize=10)

    # (b), (c) memory before / after
    for ax, (ox, oy), title in ((axes[1], A, "b) Memory before"), (axes[2], B, "c) Memory after the shift")):
        for i in range(N):
            for j in range(N):
                gx, gy = ox + (i - ox) % N, oy + (j - oy) % N
                entering = (ox, oy) == B and not (A[0] <= gx < A[0] + N and A[1] <= gy < A[1] + N)
                col = PINK if (gx, gy) in objects and not entering else AMBER if entering else \
                    (GREEN if (ox, oy) == B else BLUE)
                cell(ax, i, j, col, f"{gx},{gy}", hatch="//" if entering else None, fs=6.5, lw=0.7)
        ax.set_xlim(0, N)
        ax.set_ylim(0, N)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(N) + 0.5, [str(i) for i in range(N)], fontsize=7)
        ax.set_yticks(np.arange(N) + 0.5, [str(i) for i in range(N)], fontsize=7)
        ax.set_xlabel("slot i = gx % N")
        ax.set_ylabel("slot j = gy % N")
        ax.set_title(title, loc="left", fontsize=10)
    axes[2].text(N / 2, -1.5, "hatched: rows/columns cleared (cells that entered)\n"
                 "pink: objects keep the SAME slot after the shift\nthe pole at (1,6) left the window: its slot was cleared",
                 ha="center", va="top", fontsize=7.5, color=SUB)
    axes[1].text(N / 2, -1.5, "each cell shows the global gx,gy stored there",
                 ha="center", va="top", fontsize=7.5, color=SUB)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.2, wspace=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. follow() on a real track
def track(s, straight=150.0, R=250.0):
    """Pose (x, y, psi) at arc length s: straight along x, then a left curve of radius R."""
    s = np.asarray(s, float)
    c = np.clip(s - straight, 0, None)
    psi = c / R
    x = np.where(s <= straight, s, straight + R * np.sin(psi))
    y = np.where(s <= straight, 0.0, R * (1 - np.cos(psi)))
    return x, y, psi


def fig_follow(path):
    RES, N, AHEAD, RECENTER = 0.25, 1000, 110.0, 20
    s_all = np.arange(0, 451, 1.0)
    x, y, psi = track(s_all)
    ox = oy = None
    hist = []
    for xi, yi, pi in zip(x, y, psi):
        nx = int(np.floor((xi + AHEAD * np.cos(pi)) / RES)) - N // 2
        ny = int(np.floor((yi + AHEAD * np.sin(pi)) / RES)) - N // 2
        moved = False
        if ox is None or abs(nx - ox) >= RECENTER or abs(ny - oy) >= RECENTER:
            ox, oy, moved = nx, ny, ox is not None
        hist.append((nx, ny, ox, oy, moved))
    hist = np.array(hist)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    s_track = np.arange(0, 700, 1.0)
    tx, ty, _ = track(s_track)
    ax.plot(tx, ty, color="#D1D5DB", lw=6, solid_capstyle="round", zorder=0)
    ax.plot(tx, ty, color=SUB, lw=0.8, ls=(0, (6, 4)), zorder=1)
    snaps = [(0, BLUE), (180, GREEN), (400, VIOLET)]
    for s, col in snaps:
        k = int(s)
        _, _, oxk, oyk, _ = hist[k]
        ax.add_patch(Rectangle((oxk * RES, oyk * RES), N * RES, N * RES, facecolor=col[0], alpha=0.35,
                               edgecolor=col[1], lw=2))
        cx, cy = x[k] + AHEAD * np.cos(psi[k]), y[k] + AHEAD * np.sin(psi[k])
        ax.plot([x[k], cx], [y[k], cy], color=col[1], lw=1.2, ls="--")
        ax.plot(cx, cy, marker="+", color=col[1], ms=10, mew=2)
        la = np.arange(s, s + 221, 1.0)          # the 220 m ahead along the track
        lx, ly, _ = track(la)
        ax.plot(lx, ly, color=col[1], lw=2.5)
        ax.plot(x[k], y[k], marker="o", color=col[1], ms=8, mec="white", mew=1.5, zorder=5)
        ax.text(x[k] + 8, y[k] - 24, f"s = {s} m", color=col[1], fontsize=8.5, weight="bold")
    ax.set_aspect("equal")
    ax.set_xlabel("odometry X (m)")
    ax.set_ylabel("odometry Y (m)")
    ax.set_title("Window (250 m) follows the point 110 m ahead (+); always axis-aligned",
                 loc="left", fontsize=10)
    ax.text(0.01, 0.99, "solid colour line = next 220 m of track\n(inside its window; tight on this R = 250 m curve)",
            transform=ax.transAxes, va="top", fontsize=8, color=SUB)
    ax.grid(color="#F3F4F6", lw=0.6)

    ax2.plot(s_all, hist[:, 0] * RES, color=BLUE[1], lw=1, ls="--", label="desired origin X (nx·RES)")
    ax2.step(s_all, hist[:, 2] * RES, where="post", color=BLUE[1], lw=2, label="window origin X (ox·RES)")
    ax2.plot(s_all, hist[:, 1] * RES, color=PINK[1], lw=1, ls="--", label="desired origin Y (ny·RES)")
    ax2.step(s_all, hist[:, 3] * RES, where="post", color=PINK[1], lw=2, label="window origin Y (oy·RES)")
    mv = hist[:, 4].astype(bool)
    ax2.plot(s_all[mv], hist[mv, 2] * RES, "|", color=INK, ms=7, label=f"recentre ({mv.sum()} times)")
    ax2.set_xlabel("distance driven s (m)")
    ax2.set_ylabel("window origin (m)")
    ax2.set_title(f"Hysteresis: moves only after {RECENTER} cells ({RECENTER * RES:.0f} m) of drift",
                  loc="left", fontsize=10)
    ax2.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax2.grid(color="#F3F4F6", lw=0.6)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/grid_explainer")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_1d(os.path.join(args.out, "1_circular_buffer_1d.png"))
    fig_2d(os.path.join(args.out, "2_window_shift_2d.png"))
    fig_follow(os.path.join(args.out, "3_follow.png"))
    print("->", args.out)


if __name__ == "__main__":
    main()
