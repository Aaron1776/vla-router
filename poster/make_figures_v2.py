"""Focal figure for poster v2 (simplified).

Numbers from README.md section 5 (branch review-nov29):
  X-VLA alone 408 (5.2); pi0.5 alone within the limit 451 (5.2);
  random calls within the limit: 0.05 -> 424 (X1), 0.125 -> 424/442 (R2), 0.298 -> 416 (R4) (5.3, 5.4);
  round 1 learned deciders (share, success): router 0.312/378, router_hist 0.291/392,
  cascader_nospread 0.198/398, cascader_hist 0.300/379 (5.2).
Run:  python3 poster/make_figures_v2.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_figures import GOLD, INK, MUTED, GRID, XVLA, PI05, CASC_H, RANDOM, OUT

BASE = 30
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": BASE,
    "axes.labelsize": BASE + 2,
    "xtick.labelsize": BASE,
    "ytick.labelsize": BASE,
    "axes.edgecolor": INK,
    "axes.linewidth": 2,
    "xtick.major.width": 2,
    "ytick.major.width": 2,
    "xtick.major.size": 9,
    "ytick.major.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


def fig_focal(w=15.1, h=13.6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.yaxis.grid(True, color=GRID, linewidth=1.4)
    ax.set_axisbelow(True)

    # pi0.5 alone as a reference line
    ax.axhline(451, color=PI05, linestyle="--", linewidth=3)
    ax.text(0.345, 452.5, "π0.5 alone, every step: 451", ha="right", va="bottom",
            fontsize=BASE, color=PI05, fontweight="bold")

    # random calls
    rx = [0, 0.05, 0.125, 0.298]
    ry = [408, 424, 442, 416]
    ax.plot(rx, ry, color=RANDOM, linewidth=6, zorder=2)
    ax.scatter(rx[1:], ry[1:], s=520, color=RANDOM, zorder=3)
    ax.text(0.05, 427, "424", ha="center", va="bottom", fontsize=BASE, color=RANDOM)
    ax.text(0.125, 445, "442", ha="center", va="bottom", fontsize=BASE + 6, color=RANDOM,
            fontweight="bold")
    ax.text(0.298, 419, "416", ha="center", va="bottom", fontsize=BASE, color=RANDOM)
    ax.text(0.20, 436.5, "random calls", ha="center", va="bottom", fontsize=BASE + 4,
            color=RANDOM, fontweight="bold", rotation=-14)

    # X-VLA alone
    ax.scatter([0], [408], s=620, color=XVLA, zorder=4)
    ax.text(0.008, 404, "X-VLA alone\n408", ha="left", va="top", fontsize=BASE, color=INK)

    # learned deciders, round 1
    lx = [0.312, 0.291, 0.198, 0.300]
    ly = [378, 392, 398, 379]
    ax.scatter(lx, ly, s=520, color=CASC_H, zorder=4)
    ax.text(0.255, 372.5, "learned deciders (378-398)", ha="center", va="top",
            fontsize=BASE + 2, color=CASC_H, fontweight="bold")

    ax.set_xlim(-0.012, 0.35)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_xticklabels(["0", "5", "10", "15", "20", "25", "30", "35"])
    ax.set_xlabel("π0.5 share of steps (%)")
    ax.set_ylim(362, 462)
    ax.set_yticks([370, 390, 410, 430, 450])
    ax.set_ylabel("successful episodes of 500")
    fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.12)
    fig.savefig(OUT / "v2_focal.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "v2_focal.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "v2_focal.png")


if __name__ == "__main__":
    fig_focal()
