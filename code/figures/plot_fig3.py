"""Figure 3: male − female wage gaps of applied, viewed and intention-linked job sets, with 95% CI error bars.

Reads results/study1/fig3_wage_gap_source_data.csv (written by code/study1_recruiter.py); writes results/figures/fig3.*.
Same layout as the manuscript figure (wage_gap_bar_v5). Plotting only; no estimation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "study1" / "fig3_wage_gap_source_data.csv"
OUT = ROOT / "results" / "figures"
CONTRASTS = ["MB-FB", "MH-FH", "MT-FT"]
XLABELS = ["Baseline\n(MB–FB)", "Hard-working\n(MH–FH)", "Talented\n(MT–FT)"]
OUTCOMES = ["applied", "viewed", "intention"]
LABELS = {"applied": "Applied jobs", "viewed": "Viewed jobs", "intention": "Intention-linked jobs"}
COLORS = {"applied": "#5B7891", "viewed": "#B87A56", "intention": "#6E9B8F"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(SRC)
    assert len(d) == 9 and not d[["outcome", "contrast"]].duplicated().any()
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9, "axes.labelsize": 10,
                         "axes.titlesize": 12, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="white")
    x = np.arange(len(CONTRASTS)); width = 0.24
    for outcome, off in zip(OUTCOMES, [-width, 0.0, width]):
        q = d[d.outcome == outcome].set_index("contrast").loc[CONTRASTS]
        v, lo, hi = (q[c].to_numpy(float) for c in ["estimate", "ci_low", "ci_high"])
        ax.bar(x + off, v, width=width * 0.92, color=COLORS[outcome], alpha=0.92, label=LABELS[outcome], zorder=2)
        ax.errorbar(x + off, v, yerr=np.vstack([v - lo, hi - v]), fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
    ax.axhline(0, color="#222222", linewidth=0.8, zorder=1)
    ax.set_xticks(x, XLABELS)
    ax.set_ylabel("Male − female mean annual advertised wage (RMB/year)")
    ax.set_title("Wage gaps by applied, viewed and intention-linked job sets", loc="left", fontweight="bold", pad=10)
    ax.set_yticks([-5000, 0, 5000, 10000, 15000])
    ax.set_ylim(min(-9000, d.ci_low.min() - 1000), max(18000, d.ci_high.max() + 1000))
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.87, bottom=0.24)
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", {"dpi": 300})]:
        fig.savefig(OUT / f"fig3.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
