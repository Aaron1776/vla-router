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


def fig_focal(w=15.1, h=9.2):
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
    ax.text(0.284, 385.5, "learned deciders (378-398)", ha="right", va="center",
            fontsize=BASE + 2, color=CASC_H, fontweight="bold")

    ax.set_xlim(-0.012, 0.35)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_xticklabels(["0", "5", "10", "15", "20", "25", "30", "35"])
    ax.set_xlabel("π0.5 share of steps (%)")
    ax.set_ylim(370, 458)
    ax.set_yticks([370, 390, 410, 430, 450])
    ax.set_ylabel("successful episodes of 500")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.16)
    fig.savefig(OUT / "v2_focal.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "v2_focal.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "v2_focal.png")


def fig_timing(w=15.1, h=5.0):
    """Simplified 'same calls, different timing' (README 5.3: R1, R2, R4)."""
    from make_figures import R1C
    fig, ax = plt.subplots(figsize=(w, h))
    labels = ["bunched early calls\n12.5% of steps", "same calls, spread\nat random (12.5%)",
              "more random calls\n30% of steps"]
    nolim = [456, 446, 449]
    within = [420, 442, 416]
    cols = [R1C, RANDOM, RANDOM]
    base = 380
    bw = 0.36
    for i in range(3):
        ax.bar(i - bw / 2, nolim[i] - base, bottom=base, width=bw, color="white",
               edgecolor=cols[i], linewidth=3, hatch="//")
        ax.bar(i + bw / 2, within[i] - base, bottom=base, width=bw, color=cols[i])
        ax.text(i - bw / 2, nolim[i] + 1.5, str(nolim[i]), ha="center", va="bottom",
                fontsize=BASE - 2, color=INK)
        ax.text(i + bw / 2, within[i] + 1.5, str(within[i]), ha="center", va="bottom",
                fontsize=BASE - 2, color=INK, fontweight="bold")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(base, 468)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="white", edgecolor=INK, hatch="//", linewidth=2.5,
                     label="no time limit"),
               Patch(facecolor="#555555", edgecolor="#555555", label="with time limit")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, fontsize=BASE - 2, handlelength=2.2, handleheight=1.2,
              columnspacing=2.5)
    ax.set_yticks([380, 420, 460])
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=BASE - 6)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.25)
    fig.savefig(OUT / "v2_timing.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "v2_timing.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "v2_timing.png")


def fig_dagger(w=10.1, h=5.9):
    """DAgger, README 5.5: round 1 379; full round 428 (seeds 0 and 1 both 428);
    X2 random at seed 0's per-task rates 419; X-VLA alone 408.
    Paired difference, seed-0 decider minus X2: +0.018 [-0.012, +0.048] (live-x2.txt),
    shown in percentage points of 500 episodes: +1.8 [-1.2, +4.8]."""
    fig, (ax, ai) = plt.subplots(2, 1, figsize=(w, h),
                                 gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.95})
    labels = ["before", "after DAgger", "random calls,\nsame rate"]
    vals = [379, 428, 419]
    cols = [CASC_H, CASC_H, RANDOM]
    base = 350
    for i, (v, c) in enumerate(zip(vals, cols)):
        if i == 2:
            ax.bar(i, v - base, bottom=base, width=0.58, color="white", edgecolor=c,
                   linewidth=3, hatch="//")
        else:
            ax.bar(i, v - base, bottom=base, width=0.58, color=c, alpha=0.55 if i == 0 else 1)
        ax.text(i, v + 2, str(v), ha="center", va="bottom", fontsize=BASE + 4,
                fontweight="bold", color=c)
    ax.text(1, 352, "2 training\nseeds,\nboth 428", ha="center", va="bottom",
            fontsize=BASE - 12, color="white")
    ax.axhline(408, color=XVLA, linestyle="--", linewidth=2.5)
    ax.text(-0.42, 410, "X-VLA alone 408", ha="left", va="bottom", fontsize=BASE - 10,
            color=INK)
    ax.set_ylim(base, 450)
    ax.set_yticks([350, 400])
    ax.tick_params(axis="y", labelsize=BASE - 10)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=BASE - 9)
    ax.tick_params(axis="x", length=0)
    ax.text(-0.45, 449, "axis starts at 350", ha="left", va="top", fontsize=BASE - 12,
            color=MUTED, style="italic")

    # paired interval strip
    ai.axvline(0, color=INK, linewidth=2)
    ai.errorbar([1.8], [-0.45], xerr=[[1.8 - -1.2], [4.8 - 1.8]], fmt="o", color=CASC_H,
                markersize=14, capsize=9, elinewidth=4, capthick=3)
    ai.set_xlim(-3, 6)
    ai.set_xticks([-2, 0, 2, 4])
    ai.set_xticklabels(["\u22122", "0", "+2", "+4"], fontsize=BASE - 10)
    ai.set_yticks([])
    ai.set_ylim(-1, 1.2)
    ai.spines["left"].set_visible(False)
    ai.set_xlabel("percentage points (of 500 episodes)", fontsize=BASE - 11, labelpad=2)
    ai.set_title("after DAgger (seed 0) minus random, same scenes: +1.8 [\u22121.2, +4.8]",
                 fontsize=BASE - 10, loc="left", x=-0.06, pad=8, fontweight="bold")
    ai.text(5.95, 0.75, "interval includes 0: no detectable difference", ha="right",
            va="center", fontsize=BASE - 11, color=MUTED, style="italic")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.13)
    fig.savefig(OUT / "v2_dagger.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "v2_dagger.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "v2_dagger.png")


if __name__ == "__main__":
    fig_focal()
    fig_timing()
    fig_dagger()
