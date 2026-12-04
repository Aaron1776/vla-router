"""Figures for the CSCI 5942 poster (36 x 24 in).

Every number below is copied from README.md section 5 or docs/results-2026-11-29.md
(branch review-nov29). Each block cites its source. No number is computed except
the differences written on figure D (no-limit minus within-limit), which the
README also lists ("Lost to the limit").

Run:  python3 poster/make_figures.py
Writes PNG (300 dpi) and SVG to poster/figures/.
Figure sizes are the size each figure is placed at on the poster, so font sizes
here are the printed sizes.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# ---- style -----------------------------------------------------------------
GOLD = "#CFB87C"
BLACK = "#000000"
INK = "#1A1A1A"
MUTED = "#5A5A5A"
GRID = "#D9D9D9"
# One colour per method, the same in every figure (poster outline palette).
XVLA = "#7F7F7F"      # X-VLA alone, grey
PI05 = "#000000"      # pi0.5 alone, black
ROUTER = "#0072B2"    # routers, blue
ROUTER_H = "#004B75"  # router with memory, darker blue
CASC = "#E69F00"      # cascader, orange
CASC_H = "#B35900"    # cascader with memory, darker orange
RANDOM = "#009E73"    # random escalation, green
R1C = "#6A3D9A"       # privileged control R1, purple
R3C = "#56B4E9"       # early-first R3, sky blue

BASE = 24  # pt, tick and annotation size at print size
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": BASE,
    "axes.labelsize": BASE + 2,
    "axes.titlesize": BASE + 4,
    "xtick.labelsize": BASE,
    "ytick.labelsize": BASE,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.6,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, transparent=False, facecolor="white")
    fig.savefig(OUT / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)


# ---- Figure A: registered offline answer -----------------------------------
# Benefit AUROC: README 5.1 ("0.497, 0.498, 0.483 and 0.502 in the same order")
# Seed sets of the primary: README 5.1 (ten values, registered one first).
# Registered primary and interval: README 5.1 quote.
def fig_offline(w=10.2, h=3.6):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(w, h),
                                 gridspec_kw={"width_ratios": [1.1, 1], "wspace": 1.0})
    # Registered excess over random escalation at 10%, README 5.1 second table.
    names = ["router", "router_hist", "cascader_nospread", "cascader_hist"]
    exc = [-0.0060, +0.0016, +0.0015, -0.0052]
    lo = [-0.0161, -0.0018, -0.0037, -0.0124]
    hi = [+0.0034, +0.0055, +0.0073, +0.0014]
    cols = [ROUTER, ROUTER_H, CASC, CASC_H]
    y = [3, 2, 1, 0]
    a1.axvline(0, color=INK, linewidth=2)
    for yi, v, l, h, c in zip(y, exc, lo, hi, cols):
        a1.errorbar([v], [yi], xerr=[[v - l], [h - v]], fmt="o", color=c, markersize=15,
                    capsize=8, elinewidth=3.5, capthick=3)
    a1.set_xlim(-0.019, 0.011)
    a1.set_xticks([-0.01, 0, 0.01])
    a1.set_xticklabels(["-0.01", "0", "+0.01"])
    a1.set_ylim(-0.9, 3.5)
    a1.set_yticks(y)
    a1.set_yticklabels(names, fontsize=BASE - 4)
    a1.text(-0.0185, -0.75, "every interval includes zero", ha="left", va="bottom",
            fontsize=BASE - 9, color=MUTED, style="italic")
    a1.set_title("Gain over random calls\nat 10% (registered)", loc="left", fontsize=BASE - 3,
                 fontweight="bold", x=-0.95)
    a1.xaxis.grid(True, color=GRID, linewidth=1.2)
    a1.set_axisbelow(True)

    seeds = [-0.0069, +0.0035, +0.0047, +0.0041, +0.0040,
             -0.0006, -0.0003, +0.0006, +0.0004, -0.0006]
    others = seeds[1:]
    jitter = [-0.18, 0.12, -0.10, 0.20, -0.22, 0.05, 0.22, -0.04, 0.14]
    a2.scatter([j for j in jitter], others, s=170, facecolors="white",
               edgecolors=CASC_H, linewidths=2.5, zorder=3, label="other seed sets")
    a2.errorbar([0], [-0.0069], yerr=[[-0.0069 - -0.0159], [-0.0003 - -0.0069]],
                fmt="o", color=BLACK, markersize=15, capsize=10, elinewidth=3,
                capthick=3, zorder=4)
    a2.axhline(0, color=INK, linewidth=1.6)
    a2.text(0.25, -0.0069, "registered\n-0.0069", ha="left", va="center",
            fontsize=BASE - 4, color=BLACK, fontweight="bold")
    a2.set_xlim(-0.5, 1.9)
    a2.set_xticks([])
    a2.spines["bottom"].set_visible(False)
    a2.set_ylim(-0.0175, 0.0075)
    a2.set_yticks([-0.015, -0.01, -0.005, 0, 0.005])
    a2.set_yticklabels(["-0.015", "-0.010", "-0.005", "0", "+0.005"])
    a2.set_ylabel("gain at 10%")
    a2.set_title("Primary, 10 seed sets\n(exploratory)", loc="left", fontsize=BASE - 3, fontweight="bold", x=-0.6)
    ygrid(a2)
    fig.subplots_adjust(left=0.33, right=0.97, top=0.78, bottom=0.14)
    save(fig, "fig_a_offline")


# ---- Figure C: success against pi0.5 usage (main figure) ------------------
# Within-limit and no-limit successes and shares: README 5.2, 5.3, 5.4, 5.5;
# poster outline F6. Band 436-451: README 5.6 ("within 3 points of pi0.5 alone").
def fig_usage(w=13.4, h=7.6):
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(w, h), sharey=True,
                                  gridspec_kw={"width_ratios": [7.2, 1], "wspace": 0.06})
    ylo, yhi = 370, 486
    for a in (ax, axp):
        a.axhspan(436, 451, color=GOLD, alpha=0.35, zorder=0, linewidth=0)
        ygrid(a)


    # Random escalation line through 0, 5, 12.5, 30 % (README 5.4)
    rx = [0, 0.05, 0.125, 0.2015, 0.298]
    ry = [408, 424, 442, 419, 416]
    ax.plot(rx, ry, color=RANDOM, linewidth=4, zorder=2)

    def pt(x, y, c, solid, m="o", s=330, z=4):
        ax.scatter([x], [y], s=s, marker=m, zorder=z,
                   facecolors=c if solid else "white", edgecolors=c, linewidths=3.2)

    def nolimit_off(x, xt, y_lim, y_nl, c, label=None, lx=0.0, ha="center"):
        """No-limit tick drawn at xt instead of x (disclosed in the figure note)."""
        ax.plot([x, xt], [y_lim, y_lim], color=c, linewidth=1.5, alpha=0.6, zorder=1,
                linestyle=":")
        ax.plot([xt, xt], [y_lim, y_nl], color=c, linewidth=1.5, alpha=0.6, zorder=1)
        ax.plot([xt - 0.005, xt + 0.005], [y_nl, y_nl], color=c, linewidth=3,
                alpha=0.85, zorder=1)
        if label:
            below = lx == "below"
            ax.text(xt if below else xt + lx, y_lim - 1.5 if below else y_nl + 0.8, label,
                    ha="center" if below else ha, va="top" if below else "bottom",
                    fontsize=BASE - 7, color=c)

    def nolimit(x, y_lim, y_nl, c):
        ax.plot([x, x], [y_lim, y_nl], color=c, linewidth=1.5, alpha=0.5, zorder=1)
        ax.plot([x - 0.006, x + 0.006], [y_nl, y_nl], color=c, linewidth=3,
                alpha=0.75, zorder=1)

    # no-limit ticks (README 5.3, 5.4)
    nolimit(0.05, 424, 425, RANDOM)
    nolimit_off(0.125, 0.125, 442, 446, RANDOM, "446", lx=0.006, ha="left")  # R2
    nolimit(0.298, 416, 449, RANDOM)
    nolimit(0.2015, 419, 437, RANDOM)
    nolimit_off(0.125, 0.104, 420, 456, R1C, "456")   # R1 tick shifted left
    nolimit_off(0.130, 0.1155, 432, 434, R3C, "434", lx="below")   # R3 tick shifted left

    pt(0, 408, XVLA, True)                       # X-VLA alone (registered round 1)
    pt(0.05, 424, RANDOM, False)                 # X1 exploratory
    pt(0.125, 442, RANDOM, True)                 # R2 registered
    pt(0.298, 416, RANDOM, True)                 # R4 registered
    pt(0.2015, 419, RANDOM, False)               # X2 exploratory
    pt(0.125, 420, R1C, True, m="s")             # R1
    pt(0.130, 432, R3C, True, m="^", s=380)      # R3
    # learned deciders, round 1 (registered)
    pt(0.312, 378, ROUTER, True)
    pt(0.291, 392, ROUTER_H, True)
    pt(0.198, 398, CASC, True)
    pt(0.300, 379, CASC_H, True)
    # post-DAgger (exploratory)
    pt(0.202, 428, CASC_H, False, m="P", s=420)
    pt(0.270, 428, CASC_H, False, m="P", s=420)
    pt(0.219, 404, ROUTER_H, False, m="P", s=420)

    fs = BASE - 4
    ax.text(0.004, 401, "X-VLA alone 408", ha="left", va="top", fontsize=fs, color=INK)
    ax.text(0.047, 428, "random 5%\n424", ha="right", va="bottom", fontsize=fs, color=RANDOM)
    ax.text(0.098, 446, "random 12.5%  442", ha="right", va="bottom", fontsize=fs,
            color=RANDOM, fontweight="bold")
    ax.text(0.304, 411, "random\n29.8%  416", ha="left", va="top", fontsize=fs, color=RANDOM)
    ax.text(0.207, 412, "random 20%  419", ha="left", va="center",
            fontsize=fs, color=RANDOM)
    ax.text(0.125, 416, "R1 privileged\n420", ha="center", va="top", fontsize=fs,
            color=R1C, fontweight="bold")
    ax.annotate("", (0.133, 434), (0.165, 452),
                arrowprops=dict(arrowstyle="-", color="#1F6F9F", lw=1.6))
    ax.text(0.157, 452.5, "R3 early-first 432", ha="left", va="bottom", fontsize=fs,
            color="#1F6F9F")
    # learned deciders, round 1: direct labels
    ax.text(0.190, 398, "cascader_nospread 398", ha="right", va="center", fontsize=fs - 2, color=CASC)
    ax.text(0.284, 392, "router_hist 392", ha="right", va="center", fontsize=fs - 2, color=ROUTER_H)
    ax.text(0.293, 376, "cascader_hist 379", ha="right", va="center", fontsize=fs - 2, color=CASC_H)
    ax.text(0.318, 381, "router\n378", ha="left", va="center", fontsize=fs - 2, color=ROUTER)
    ax.text(0.17, 384, "round 1 learned deciders\n(registered)", ha="center", va="center",
            fontsize=fs - 2, color=INK, style="italic")
    for xp in (0.202, 0.270):
        ax.annotate("", (xp, 431), (0.285, 453),
                    arrowprops=dict(arrowstyle="-", color=CASC_H, lw=1.6))
    ax.text(0.285, 453, "cascader_hist after\nDAgger, 2 seeds", ha="center", va="bottom",
            fontsize=fs - 2, color=CASC_H)
    ax.text(0.226, 402.5, "router_hist\nafter DAgger", ha="left", va="center",
            fontsize=fs - 2, color=ROUTER_H)
    ax.text(0.344, 484, "gold band: within 3 points of π0.5 alone\nticks: same run without the limit\n(R1 and R3 ticks shifted sideways to separate them)",
            ha="right", va="top", fontsize=fs - 2, color=MUTED, linespacing=1.4)

    ax.set_xlim(-0.012, 0.35)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_xticklabels(["0", "5", "10", "15", "20", "25", "30", "35"])
    ax.set_xlabel("π0.5 share of executed steps (%)")
    ax.set_ylabel("successes of 500, within the limit")
    ax.set_ylim(ylo, yhi)

    # pi0.5 alone, broken axis at 100 %
    axp.scatter([1.0], [451], s=330, color=PI05, zorder=4)
    axp.plot([1.0, 1.0], [451, 479], color=PI05, linewidth=1.5, alpha=0.5)
    axp.plot([0.985, 1.015], [479, 479], color=PI05, linewidth=3, alpha=0.75)
    axp.text(1.0, 433, "π0.5\nalone\n451", ha="center", va="top", fontsize=fs, color=INK)
    axp.set_xlim(0.97, 1.03)
    axp.set_xticks([1.0])
    axp.set_xticklabels(["100"])
    axp.spines["left"].set_visible(False)
    axp.tick_params(axis="y", left=False)
    # break marks
    d = 0.012
    kw = dict(color=INK, clip_on=False, linewidth=1.6)
    ax.plot((1 - d * 0.3, 1 + d * 0.3), (-d, d), transform=ax.transAxes, **kw)
    axp.plot((-d * 2.2, d * 2.2), (-d, d), transform=axp.transAxes, **kw)

    handles = [
        Line2D([], [], marker="o", color="w", markerfacecolor=INK, markeredgecolor=INK,
               markersize=15, label="registered run"),
        Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK,
               markeredgewidth=2.5, markersize=15, label="exploratory run"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=fs, handletextpad=0.3,
              bbox_to_anchor=(0.0, 0.0))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.98, bottom=0.15)
    save(fig, "fig_c_usage")


# ---- Figure D: same calls, different timing --------------------------------
# README 5.3 table (R1-R4) and 5.2 (pi0.5 alone 451 / 479).
def fig_limit(w=13.4, h=4.3):
    fig, ax = plt.subplots(figsize=(w, h))
    labels = ["R1\nprivileged", "R2\nrandom", "R3\nearly-first", "R4\nrandom", "π0.5\nalone"]
    share = ["0.125", "0.125", "0.130", "0.298", "1"]
    nolim = [456, 446, 434, 449, 479]
    within = [420, 442, 432, 416, 451]
    cols = [R1C, RANDOM, R3C, RANDOM, PI05]
    x = list(range(5))
    bw = 0.36
    base = 380
    ax.bar([i - bw / 2 for i in x], [v - base for v in nolim], bottom=base, width=bw,
           color="white", edgecolor=cols, linewidth=2.6, hatch="//")
    ax.bar([i + bw / 2 for i in x], [v - base for v in within], bottom=base, width=bw,
           color=cols)
    for i in x:
        ax.text(i - bw / 2, nolim[i] + 1.5, str(nolim[i]), ha="center", va="bottom",
                fontsize=BASE - 5, color=INK)
        ax.text(i + bw / 2, within[i] + 1.5, str(within[i]), ha="center", va="bottom",
                fontsize=BASE - 5, color=INK, fontweight="bold")
        loss = nolim[i] - within[i]
        ax.text(i, 391, f"-{loss}", ha="center", va="center", fontsize=BASE + 2,
                fontweight="bold", color="white" if False else INK,
                bbox=dict(boxstyle="round,pad=0.2", fc=GOLD, ec="none"))
    ax.set_ylim(base, 492)
    ax.text(0.005, 0.99, "axis starts at 380", transform=ax.transAxes, ha="left", va="top",
            fontsize=BASE - 7, color=MUTED, style="italic")
    ax.set_yticks([380, 400, 420, 440, 460, 480])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n{s}" for l, s in zip(labels, share)], fontsize=BASE - 5)
    ax.set_ylabel("successes of 500")
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//", lw=2, label="no limit"),
        plt.Rectangle((0, 0), 1, 1, fc=INK, label="within the limit"),
        plt.Rectangle((0, 0), 1, 1, fc=GOLD, label="lost to the limit"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=3, fontsize=BASE - 5,
              bbox_to_anchor=(0.5, 1.12), handlelength=1.4, columnspacing=1.4)
    ygrid(ax)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.87, bottom=0.3)
    save(fig, "fig_d_limit")


# ---- Figure E: DAgger ------------------------------------------------------
# README 5.5 table: successes, pi0.5 share, time-limit endings; X2 419 at 0.2015.
def fig_dagger(w=10.2, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h))
    labels = ["round 1", "small", "full, s0", "full, s1", "random"]
    vals = [379, 404, 428, 428, 419]
    share = ["0.300", "0.278", "0.202", "0.270", "0.2015"]
    ends = ["110", "86", "57", "59", "n/a"]
    x = list(range(5))
    base = 340
    ax.bar(x[:4], [v - base for v in vals[:4]], bottom=base, color=CASC_H, width=0.66)
    ax.bar([4], [vals[4] - base], bottom=base, color="white", edgecolor=RANDOM,
           linewidth=3, width=0.66, hatch="//")
    ax.axhline(408, color=XVLA, linestyle="--", linewidth=2.2)
    ax.text(-0.42, 406.5, "X-VLA 408", ha="left", va="top",
            fontsize=BASE - 5, color=MUTED)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, str(v), ha="center", va="bottom", fontsize=BASE,
                fontweight="bold", color=INK)
    ax.set_ylim(base, 445)
    ax.text(0.005, 0.99, "axis starts at 340", transform=ax.transAxes, ha="left", va="top",
            fontsize=BASE - 7, color=MUTED, style="italic")
    ax.set_yticks([340, 360, 380, 400, 420, 440])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=BASE - 5)
    ax.set_ylabel("successes")
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for i in x:
        ax.text(i, -0.22, share[i], ha="center", va="top", fontsize=BASE - 6, color=INK,
                transform=tr)
        ax.text(i, -0.36, ends[i], ha="center", va="top", fontsize=BASE - 6, color=INK,
                transform=tr)
    ax.text(-0.5, -0.22, "share", ha="right", va="top", fontsize=BASE - 6, color=MUTED,
            transform=tr)
    ax.text(-0.5, -0.36, "cut", ha="right", va="top", fontsize=BASE - 6, color=MUTED,
            transform=tr)
    ygrid(ax)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.95, bottom=0.36)
    save(fig, "fig_e_dagger")


if __name__ == "__main__":
    fig_offline()
    fig_usage()
    fig_limit()
    fig_dagger()
