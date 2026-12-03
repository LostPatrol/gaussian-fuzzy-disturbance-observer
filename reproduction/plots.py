"""Draw the three vector figures from the saved experiment records."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geometry import ADDED, FOUR, SPACINGS


BLUE = "#185671"  # Structural information or calibrated estimate.
ORANGE = "#a94b20"  # Paired models, added information, or translated fit.
GREEN = "#466c49"  # Smoothness-only estimate.
META = {"Creator": "Gaussian disturbance recovery studies", "CreationDate": None, "ModDate": None}


def save(fig, filename):
    """Save a deterministic, embedded-font PDF at its intended column width."""
    fig.savefig(filename, metadata=META)
    plt.close(fig)


def draw(out, figures):
    """Read record-level results and redraw all panels without refitting."""
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8, "legend.fontsize": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dddddd",
                         "grid.linewidth": .45, "lines.linewidth": 1.45})
    p = pd.read_csv(out/"count_profiles.csv")
    fig, axes = plt.subplots(2, 1, figsize=(3.49, 2.95), sharex=True, layout="constrained")
    ax, bx = axes
    ax.plot(p.t, p.state_gap*1e5, color=BLUE)
    ax.scatter(FOUR, np.zeros(4), s=23, facecolors="white", edgecolors=BLUE, zorder=3,
               label="Four shared samples", clip_on=False)
    added = p.loc[np.isclose(p.t, ADDED), "state_gap"].iloc[0]*1e5
    ax.plot(ADDED, added, "D", ms=4, color=ORANGE, label="Fifth sample")
    ax.legend(frameon=False, loc="best", handlelength=1.1)
    ax.set_ylabel(r"State gap ($10^{-5}$)")
    bx.plot(p.t, p.slope_gap*1e3, color=BLUE)
    bx.plot(1., p.slope_gap.iloc[-1]*1e3, "D", ms=4, color=ORANGE, clip_on=False)
    bx.axhline(0., color="0.5", lw=.6)
    bx.set(xlabel="Time", ylabel=r"Derivative gap ($10^{-3}$)", xlim=(-.02, 1.02))
    save(fig, figures/"threshold.pdf")

    c = pd.read_csv(out/"collisions.csv")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.49, 3.13), sharex=True, layout="constrained")
    fixed = c[c.space == "fixed"]
    pair = c[c.space == "pair"]
    paired = pd.read_csv(out/"collision_pairs.csv").groupby("spacing").gain.agg(["min", "max"])
    ranges = paired.loc[list(SPACINGS)]
    ix = np.arange(len(fixed))
    ax.semilogy(ix[:-1], fixed.column_condition.iloc[:-1], "o-", ms=4, color=BLUE)
    ax.text(ix[-1]-.07, 3e5, "rank 1", ha="center", fontsize=7)
    ax.set_ylabel("Column condition")
    bx.fill_between(ix, ranges["min"], ranges["max"], color=ORANGE, alpha=.18)
    bx.plot(ix, fixed.gain, "o-", ms=4, color=BLUE, label="Fixed bank")
    bx.plot(ix, pair.gain, "s--", ms=4, color=ORANGE, label="Reference pair")
    bx.set_yscale("symlog", linthresh=50)
    bx.set_yticks([0, 50, 200, 1000], ["0", "50", "200", "1000"])
    bx.set(ylim=(-5, ranges["max"].max()*1.30), ylabel="Raw task gain", xlabel="Center spacing")
    bx.set_xticks(ix, [f"{d:g}" for d in SPACINGS], rotation=30, ha="right")
    bx.legend(frameon=False, loc="best", ncol=2, handlelength=1.5)
    save(fig, figures/"collisions.pdf")

    n = pd.read_csv(out/"noise_records.csv")
    m = pd.read_csv(out/"mismatch_records.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.53), layout="constrained")
    ax = axes[0]
    for name, label, color, symbol in (("calibrated", "Calibrated", BLUE, "o-"),
                                        ("translation", "Unknown shift", ORANGE, "s--"),
                                        ("local", "Local difference", GREEN, "^:")):
        data = n[n.method == name].groupby("N").terminal_error.max()
        ax.loglog(data.index, data, symbol, color=color, ms=3.5, label=label)
    ax.set(xlabel="Raw noise bound $N$", ylabel="Terminal absolute error", title="(a) Exact family")
    ax.legend(frameon=False, loc="best", handlelength=1.6, borderpad=.15)
    for ax, scan, field, xlabel, title in (
        (axes[1], "amplitude", "rho", r"Mismatch bound $\rho$", "(b) Fixed curvature"),
        (axes[2], "curvature", "curvature", r"Residual curvature $M_R$", "(c) Fixed amplitude")):
        data = m[m.scan == scan].groupby(field)[["terminal_error", "upper", "signed_upper"]].max()
        ax.loglog(data.index, data.upper, "--", color=ORANGE, label="Residual norm bound")
        ax.loglog(data.index, data.signed_upper, "-.", color=GREEN, label="Signed-weight bound")
        ax.loglog(data.index, data.terminal_error, "o-", color=BLUE, ms=3.5, label="Observed error")
        ax.set(xlabel=xlabel, title=title)
        if scan == "amplitude":
            ax.legend(frameon=False, loc="best", handlelength=1.6, borderpad=.15)
    save(fig, figures/"recovery.pdf")
