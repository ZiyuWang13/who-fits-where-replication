"""Figure 2 (a: occupational alignment shares; b: expected destination-category pay by profile and stage;
c: destination-category fixed-effect accounting). Plotting only; no estimation.

Reads results/study1/fig2a_alignment_shares.csv, table5_expected_pay_by_stage.csv and destination_fe_accounting.csv
(written by code/study1_sdr_alignment_keywords.py and code/study1_wage_and_accounting.py). The plotting block is copied
from the frozen Figure 2 build script; only the data loading (which in the original re-derived the inputs from restricted
files) is replaced by reading the verified public results. Writes results/figures/fig2.pdf and fig2.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "study1"
OUT = ROOT / "results" / "figures"
M = "−"
STAGES = ["0.Setup", "1.Submit", "1.1 After Submit", "2.Submit", "2.1 After Submit"]
STAGE_LAB = ["0.Setup", "1.Submit", "1.1.After Submit", "2.Submit", "2.1.After Submit"]
GROUP_ORDER = ["Hard-working Male", "Talented Male", "Baseline Male", "Hard-working Female", "Talented Female", "Baseline Female"]
ROWS = [("Male effect | Baseline", "MB-FB"), ("Male effect | Hard-working", "MH-FH"), ("Male effect | Talented", "MT-FT"),
        ("Hard-working vs Baseline | Female", "FH-FB"), ("Talented vs Baseline | Female", "FT-FB"),
        ("Hard-working vs Baseline | Male", "MH-MB"), ("Talented vs Baseline | Male", "MT-MB")]
DERIVED = {"MH-FH", "MT-FT"}
NAVY, SKY, TEAL, RED, SALMON, GREY = "#3C5488", "#4DBBD5", "#00A087", "#E64B35", "#F39B7F", "#8491B4"
ABILITY_COL = {"Baseline": NAVY, "Hard-working": RED, "Talented": TEAL}


def rmb(x, d=0):
    return f"{x:,.{d}f}".replace("-", M)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pa = pd.read_csv(RES / "fig2a_alignment_shares.csv").set_index("category")
    a = pd.Series({"on_target_share": pa.loc["on target", "share"], "same_root_other_category_share": pa.loc["same root, other category", "share"], "other_root_share": pa.loc["other root", "share"]})
    n_cells = int(pa.n_cells.iloc[0])
    T5 = pd.read_csv(RES / "table5_expected_pay_by_stage.csv").set_index("profile")[STAGES]
    g = pd.read_csv(RES / "destination_fe_accounting.csv").set_index("contrast")
    T6 = pd.DataFrame([{"effect": lab, "contrast": c, "derived": c in DERIVED, "beta_base": g.loc[c, "beta_base"], "beta_fe": g.loc[c, "beta_full"],
                        "change": g.loc[c, "signed_change_base_minus_full"], "change_ci_low": g.loc[c, "signed_change_ci_low"], "change_ci_high": g.loc[c, "signed_change_ci_high"],
                        "base_ci_excludes_zero": bool(g.loc[c, "base_ci_low"] > 0 or g.loc[c, "base_ci_high"] < 0), "reduction_pct": g.loc[c, "point_signed_share_pct"]} for lab, c in ROWS])

    # ---- figure (plotting code as in the frozen build script) ----
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(183 / 25.4, 200 / 25.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.32, 1.25, 1.55], hspace=.5, left=.25, right=.74, top=.955, bottom=.07)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    left = 0
    for val, colr, name, tc in [(a.on_target_share, NAVY, "On target", "white"), (a.same_root_other_category_share, SKY, "Same root,\nother category", "black"), (a.other_root_share, SALMON, "Other root", "black")]:
        ax_a.barh(0, val, left=left, color=colr, height=.7, edgecolor="white", lw=.6)
        ax_a.text(left + val / 2, 0, f"{name}\n{val*100:.1f}%", ha="center", va="center", color=tc, fontsize=6.8); left += val
    ax_a.set_xlim(0, 1); ax_a.set_ylim(-.5, .5); ax_a.set_yticks([0], ["All valid\nrecommendations"]); ax_a.set_xticks([])
    for s in ["top", "right", "bottom"]:
        ax_a.spines[s].set_visible(False)
    ax_a.text(.5, -.18, f"Equal-cell means over {n_cells:,} valid profile-stage cells; all six profiles in each origin block specified the same target occupation.", transform=ax_a.transAxes, ha="center", va="top", fontsize=6.2, style="italic", color="#333333")
    x = np.arange(5)
    ax_b.axvspan(1.5, 4.5, color="#F0F0F0", zorder=0); ax_b.text(3, .97, "after applications", transform=ax_b.get_xaxis_transform(), ha="center", va="top", fontsize=6.2, color="#666666")
    for prof_name in GROUP_ORDER:
        ability, gender = prof_name.split(" ")
        male = gender == "Male"; c_ = ABILITY_COL[ability]
        ax_b.plot(x, T5.loc[prof_name].values, ls="-" if male else "--", color=c_, lw=1.1, marker="o", ms=3.6, mfc=c_ if male else "white", mec=c_, mew=.9, label=prof_name)
    ax_b.set_xticks(x, STAGE_LAB); ax_b.set_xlim(-.3, 4.3); ax_b.set_ylabel("Expected destination-category pay\n(RMB per year)")
    ax_b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax_b.grid(axis="y", color="#E5E5E5", lw=.5); ax_b.set_axisbelow(True)
    ax_b.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), columnspacing=2.5, handlelength=2.6)
    yy = np.arange(len(T6))
    ax_c.axvline(0, color="#999999", lw=.6, ls=":")
    for i, r in T6.iterrows():
        ax_c.plot([r.beta_base, r.beta_fe], [i, i], color="#B0B0B0", lw=1.2, zorder=1)
        ax_c.scatter(r.beta_base, i, s=22, color=NAVY, zorder=3); ax_c.scatter(r.beta_fe, i, s=22, color=SKY, zorder=3)
        hi_, lo_ = (r.beta_base, r.beta_fe) if r.beta_base >= r.beta_fe else (r.beta_fe, r.beta_base)
        ax_c.text(hi_ + 90, i - .3, rmb(hi_), fontsize=6.1, ha="left", va="bottom"); ax_c.text(lo_ - 90, i - .3, rmb(lo_), fontsize=6.1, ha="right", va="bottom")
        ax_c.text(1.04, i, f"{rmb(r.change)} [{rmb(r.change_ci_low)}, {rmb(r.change_ci_high)}]", transform=ax_c.get_yaxis_transform(), fontsize=6.3, va="center", ha="left")
        ax_c.text(1.34, i, f"{r.reduction_pct:.1f}%" if r.base_ci_excludes_zero else "n.r.", transform=ax_c.get_yaxis_transform(), fontsize=6.3, va="center", ha="center")
    ax_c.text(1.04, -1.1, "Change [95% CI]", transform=ax_c.get_yaxis_transform(), fontsize=6.5, fontweight="bold", va="center", ha="left")
    ax_c.text(1.34, -1.1, "Reduction", transform=ax_c.get_yaxis_transform(), fontsize=6.5, fontweight="bold", va="center", ha="center")
    ax_c.set_yticks(yy, [r.effect + ("†" if r.derived else "") for r in T6.itertuples()]); ax_c.set_ylim(len(T6) - .4, -1.6)
    lo_all, hi_all = min(T6.beta_base.min(), T6.beta_fe.min()), max(T6.beta_base.max(), T6.beta_fe.max())
    ax_c.set_xlim(lo_all - 1100, hi_all + 1100); ax_c.set_xlabel("Coefficient (RMB per year)")
    ax_c.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", M)))
    ax_c.scatter([], [], s=22, color=NAVY, label="Base coefficient"); ax_c.scatter([], [], s=22, color=SKY, label="With destination-category fixed effects")
    ax_c.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.135))
    heads = {ax_a: ("a", "Recommended jobs extend beyond the stated target occupation"), ax_b: ("b", "Expected destination-category pay by profile and stage"), ax_c: ("c", "Destination-category fixed-effect accounting of wage coefficients")}
    for ax in (ax_b, ax_c):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for ax, (letter, head) in heads.items():
        ax.text(-.33, 1.0 if ax is not ax_a else 1.35, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
        ax.text(-.29, 1.0 if ax is not ax_a else 1.35, head, transform=ax.transAxes, fontsize=7, fontweight="bold", va="bottom")
    fig.savefig(OUT / "fig2.pdf"); fig.savefig(OUT / "fig2.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
