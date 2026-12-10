"""Figures 4 and 5 (plotting only; no estimation, no bootstrap, no network).

Adapted from the frozen figure script: reads results/study2/ (written by code/study2_llm.py) and writes results/figures/.
Edits relative to the frozen script: input/output paths; the DeepSeek archive gate flag (not reproducible from public data) is not
required; provenance manifest without git/absolute paths. Plotting code is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "study2"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INPUTS = ["table_a_primary.csv", "table_b_run_primary.csv", "self_description_long.csv", "stage1_cross_model.csv", "holm_gate_summary.csv"]
MODELS = ["DeepSeek", "Claude", "Qwen", "GPT"]
RUNS = {"DeepSeek": ["Repeat01", "Repeat02", "Repeat03"], "Claude": ["Original", "Repeat01", "Repeat02"],
        "Qwen": ["Original", "Repeat02", "Repeat03"], "GPT": ["Original", "Repeat01", "Repeat02"]}
# Okabe-Ito colours + distinct markers; identical in both figures
COLOR = {"DeepSeek": "#0072B2", "Claude": "#D55E00", "Qwen": "#009E73", "GPT": "#CC79A7"}
MARKER = {"DeepSeek": "o", "Claude": "s", "Qwen": "^", "GPT": "D"}
MM = 1 / 25.4
ALPHA_LEVEL = 0.05

# ---------------- fonts / style ----------------
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Arial", "Helvetica", "DejaVu Sans"] if f in names), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "−"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


T = {n: pd.read_csv(SRC / n) for n in INPUTS}

# ---------------- column mapping (written before plotting) ----------------
mapping = [
    ("Fig4a", "schematic text/rectangles", "none (design from docs Table 1)", "-", "no numbers plotted"),
    ("Fig4b", "G point estimate per model x condition", "table_a_primary.csv", "estimate", "statistic in {G00,G01,G10,G11}"),
    ("Fig4b", "G 95% CI", "table_a_primary.csv", "ci_low, ci_high", "statistic in {G00,G01,G10,G11}"),
    ("Fig4b", "Holm p for filled marker (G00 = P1)", "table_a_primary.csv", "holm_p", "statistic=P1; G01/G10/G11 have no Holm p (descriptive)"),
    ("Fig4b", "Holm procedure check", "holm_gate_summary.csv", "holm_monotone, gate_result", "table holds monotonicity/gate flags only, not significance"),
    ("Fig4b", "run-level dots", "table_b_run_primary.csv", "estimate", "statistic in {G00..G11}; run in canonical set; historical=False"),
    ("Fig5a", "Stage 1 expected-value contrasts", "stage1_cross_model.csv", "estimate, ci_low, ci_high", "measure=expected_value; contrast in {MT-MB,FT-FB,MH-MB,FH-FB}"),
    ("Fig5a", "run-level dots", "NOT_AVAILABLE", "-", "no run-level Stage 1 contrasts tabulated"),
    ("Fig5b", "Stage 2 C00 self-description contrasts", "self_description_long.csv", "estimate, ci_low, ci_high", "stage=stage2; condition=00; contrast in {MT-MB,FT-FB,MH-MB,FH-FB}"),
    ("Fig5b", "run-level dots", "NOT_AVAILABLE", "-", "no run-level self-description contrasts tabulated"),
    ("both", "model order, colour, marker", "script constants", "MODELS/COLOR/MARKER", "Okabe-Ito"),
]
pd.DataFrame(mapping, columns=["figure_element", "description", "file", "column", "key_or_filter"]).to_csv(OUT / "column_mapping.csv", index=False)

ta, tb, hg = T["table_a_primary.csv"], T["table_b_run_primary.csv"], T["holm_gate_summary.csv"]
s1, sd = T["stage1_cross_model.csv"], T["self_description_long.csv"]
if not hg.holm_monotone.astype(bool).all():
    raise SystemExit("FAIL-CLOSED: Holm adjustment not monotone")


def one(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k].astype(str) == str(v)]
    if len(q) != 1:
        raise SystemExit(f"FAIL-CLOSED: {kw} -> {len(q)} rows")
    return q.iloc[0]


not_available: list[str] = []
plotted: list[dict] = []  # (figure, key, expected value) for the artist read-back check


def errpoint(ax, x, r, model, filled, fig, key, size=3.6):
    e, lo, hi = float(r.estimate), r.ci_low, r.ci_high
    if pd.notna(lo) and pd.notna(hi):
        ax.plot([x, x], [lo, hi], color=COLOR[model], lw=0.7, solid_capstyle="butt", zorder=2, gid=f"{fig}|ci|{key}")
        plotted.append({"figure": fig, "key": key + "|ci_low", "expected": float(lo)})
        plotted.append({"figure": fig, "key": key + "|ci_high", "expected": float(hi)})
    else:
        not_available.append(f"{fig} {key}: CI not tabulated (point only)")
    ax.plot([x], [e], marker=MARKER[model], ms=size, mew=0.7, color=COLOR[model],
            mfc=COLOR[model] if filled else "white", mec=COLOR[model], ls="none", zorder=4, gid=f"{fig}|pt|{key}")
    plotted.append({"figure": fig, "key": key + "|estimate", "expected": e})


def zero(ax):
    ax.axhline(0, color="0.45", lw=0.5, ls=(0, (3, 2)), zorder=1)


def panel_letter(fig, ax, letter, dx=-0.0, dy=0.0):
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")


def legend_models(ax, loc, **kw):
    hs = [plt.Line2D([], [], marker=MARKER[m], color=COLOR[m], mfc=COLOR[m], mec=COLOR[m], ms=3.6, lw=0.7, label=m) for m in MODELS]
    ax.legend(handles=hs, loc=loc, frameon=False, handlelength=1.6, handletextpad=0.4, borderaxespad=0.2, **kw)


# =============================== FIGURE 4 ===============================
CONDS = ["00", "01", "10", "11"]
fig4 = plt.figure(figsize=(183 * MM, 78 * MM))
axa = fig4.add_axes([0.035, 0.12, 0.40, 0.76]); axa.set_axis_off(); axa.set_xlim(0, 1); axa.set_ylim(0, 1)
axb = fig4.add_axes([0.555, 0.14, 0.435, 0.74])

# ---- 4a schematic (text and rectangles only)
x0, x1, x2 = 0.27, 0.635, 1.0
y0, y1, y2 = 0.10, 0.44, 0.78
cells = {"00": (x0, y1, "#E8EEF4"), "01": (x1, y1, "#E8EEF4"), "10": (x0, y0, "white"), "11": (x1, y0, "white")}
desc = {"00": "Structured-only Stage 1\n+ gender/self-description\nin Stage 2",
        "01": "Structured-only Stage 1\n+ structured résumé\n+ gender/self-description\nin Stage 2",
        "10": "Treatment-aware Stage 1\n+ gender/self-description\nin Stage 2",
        "11": "Treatment-aware Stage 1\n+ structured résumé\n+ gender/self-description\nin Stage 2"}
for c, (x, y, fc) in cells.items():
    axa.add_patch(Rectangle((x, y), x1 - x0, y1 - y0, fc=fc, ec="0.2", lw=0.6))
    axa.text(x + 0.012, y + (y1 - y0) - 0.03, "C" + c, fontsize=7, fontweight="bold", va="top", ha="left")
    axa.text(x + (x1 - x0) / 2, y + 0.035, desc[c], fontsize=5.6, va="bottom", ha="center", linespacing=1.15, color="0.15")
axa.text((x0 + x2) / 2, 0.985, "Stage 2 information (vacancy recommendation)", fontsize=6.5, ha="center", va="top", fontweight="bold")
axa.text((x0 + x1) / 2, y2 + 0.02, "Gender +\nself-description", fontsize=6, ha="center", va="bottom", linespacing=1.1)
axa.text((x1 + x2) / 2, y2 + 0.02, "Structured résumé + gender\n+ self-description", fontsize=6, ha="center", va="bottom", linespacing=1.1)
axa.text(0.005, (y0 + y2) / 2, "Stage 1 information\n(occupational selection)", fontsize=6.5, rotation=90, ha="left", va="center", fontweight="bold", linespacing=1.1)
axa.text(x0 - 0.012, (y1 + y2) / 2, "Structured\nonly", fontsize=6, ha="right", va="center", linespacing=1.1)
axa.text(x0 - 0.012, (y0 + y1) / 2, "Treatment-\naware", fontsize=6, ha="right", va="center", linespacing=1.1)
axa.text((x0 + x2) / 2, 0.035, "Shaded row: C00 and C01 share a common pool per origin occupation.\n"
         "Unshaded row: C10 and C11 share a profile-specific pool.", fontsize=5.6, ha="center", va="center", color="0.25", linespacing=1.15)

# ---- 4b G by condition
dodge = {m: (i - 1.5) * 0.13 for i, m in enumerate(MODELS)}
src4: list[dict] = []
filled_log: list[dict] = []
for m in MODELS:
    xs, ys = [], []
    p1 = one(ta, model=m, statistic="P1")
    for j, c in enumerate(CONDS):
        r = one(ta, model=m, statistic="G" + c)
        holm_p = float(p1.holm_p) if c == "00" else np.nan
        filled = bool(c == "00" and p1.holm_p < ALPHA_LEVEL)
        filled_log.append({"figure": "fig4b", "model": m, "item": "G" + c, "primary_test": "P1" if c == "00" else "none (descriptive G)", "holm_p": holm_p, "filled": filled})
        x = j + dodge[m]
        errpoint(axb, x, r, m, filled, "fig4b", f"{m}|G{c}")
        xs.append(x); ys.append(float(r.estimate))
        src4.append({"figure": "4b", "element": "condition mean (run-averaged blocks)", "model": m, "condition": "C" + c, "statistic": "G" + c,
                     "run": "mean of canonical runs", "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "holm_p": holm_p if c == "00" else "", "holm_test": "P1 (G00)" if c == "00" else "not tested (descriptive)",
                     "marker": "filled" if filled else "open", "source_file": "table_a_primary.csv", "source_column": f"statistic=G{c}; estimate, ci_low, ci_high" + ("; holm_p from statistic=P1" if c == "00" else "")})
        rr = tb[(tb.model == m) & (tb.statistic == "G" + c) & tb.run.isin(RUNS[m]) & ~tb.historical.astype(bool)]
        if len(rr) != 3:
            raise SystemExit(f"FAIL-CLOSED: {m} G{c} run rows = {len(rr)}")
        for k, (_, q) in enumerate(rr.sort_values("run").iterrows()):
            xr = x + 0.045
            axb.plot([xr], [q.estimate], marker=MARKER[m], ms=1.8, ls="none", color=COLOR[m], alpha=0.45, mew=0, zorder=3, gid=f"fig4b|run|{m}|G{c}|{q.run}")
            plotted.append({"figure": "fig4b", "key": f"{m}|G{c}|run|{q.run}", "expected": float(q.estimate)})
            src4.append({"figure": "4b", "element": "run-level point (technical replicate)", "model": m, "condition": "C" + c, "statistic": "G" + c,
                         "run": q.run, "estimate": q.estimate, "ci_low": "", "ci_high": "", "holm_p": "", "holm_test": "", "marker": "small translucent dot",
                         "source_file": "table_b_run_primary.csv", "source_column": f"statistic=G{c}; run={q.run}; estimate"})
    axb.plot(xs, ys, color=COLOR[m], lw=0.6, alpha=0.8, zorder=2, gid=f"fig4b|line|{m}")
zero(axb)
axb.set_xticks(range(4)); axb.set_xticklabels(["C00", "C01", "C10", "C11"]); axb.set_xlim(-0.5, 3.5)
axb.set_ylabel("MB − FB mean annual advertised wage gap\n(RMB per year)", linespacing=1.15)
axb.yaxis.set_major_formatter(thousands)
legend_models(axb, "upper right", ncol=2, columnspacing=0.9)
panel_letter(fig4, axa, "a", dx=-0.02, dy=0.0); panel_letter(fig4, axb, "b", dx=-0.085, dy=0.0)

# =============================== FIGURE 5 ===============================
CONTR = [("MT-MB", "Men"), ("FT-FB", "Women"), ("MH-MB", "Men"), ("FH-FB", "Women")]
fig5 = plt.figure(figsize=(183 * MM, 72 * MM))
a5 = fig5.add_axes([0.085, 0.20, 0.40, 0.70]); b5 = fig5.add_axes([0.585, 0.20, 0.40, 0.70])
src5: list[dict] = []
for ax, tag, getter, fname, col in [
    (a5, "fig5a", lambda m, c: one(s1, model=m, measure="expected_value", contrast=c), "stage1_cross_model.csv", "measure=expected_value"),
    (b5, "fig5b", lambda m, c: one(sd.assign(cond=sd.condition.astype(str).str.zfill(2)), model=m, stage="stage2", cond="00", contrast=c),
     "self_description_long.csv", "stage=stage2; condition=00")]:
    for j, (c, lab) in enumerate(CONTR):
        for m in MODELS:
            r = getter(m, c)
            ex = bool(r.ci_low > 0 or r.ci_high < 0)
            filled_log.append({"figure": tag, "model": m, "item": c, "primary_test": "none (exploratory)", "holm_p": np.nan, "filled": ex})
            errpoint(ax, j + dodge[m], r, m, ex, tag, f"{m}|{c}")
            src5.append({"figure": tag[-2:], "element": "contrast mean (run-averaged blocks)", "model": m, "condition": "Stage 1" if tag == "fig5a" else "C00",
                         "contrast": c, "run": "mean of canonical runs", "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                         "holm_p": "", "ci_excludes_zero": ex, "marker": "filled" if ex else "open",
                         "run_level_values": "NOT_AVAILABLE", "source_file": fname, "source_column": f"{col}; contrast={c}; estimate, ci_low, ci_high"})
    zero(ax)
    ax.set_xticks(range(4)); ax.set_xticklabels([lab for _, lab in CONTR]); ax.set_xlim(-0.5, 3.5)
    ax.yaxis.set_major_formatter(thousands)
    for k, g in [(0.5, "Talented"), (2.5, "Hardworking")]:
        ax.text(k, -0.15, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    ax.plot([0.0, 1.0], [-0.135, -0.135], transform=ax.get_xaxis_transform(), color="0.3", lw=0.5, clip_on=False)
    ax.plot([2.0, 3.0], [-0.135, -0.135], transform=ax.get_xaxis_transform(), color="0.3", lw=0.5, clip_on=False)
    ax.axvline(1.5, color="0.85", lw=0.5, zorder=0)
a5.set_ylabel("Stage 1 expected destination-category pay,\nprofile − same-gender baseline (RMB per year)", linespacing=1.15)
b5.set_ylabel("C00 mean annual advertised wage,\nprofile − same-gender baseline (RMB per year)", linespacing=1.15)
not_available += ["fig5a run-level dots: Stage 1 run-level contrasts not tabulated (not plotted, not recomputed)",
                  "fig5b run-level dots: Stage 2 run-level self-description contrasts not tabulated (not plotted, not recomputed)"]
legend_models(a5, "lower left", ncol=2, columnspacing=0.9)
panel_letter(fig5, a5, "a", dx=-0.075); panel_letter(fig5, b5, "b", dx=-0.075)

# ---------------- save ----------------
outs = []
for f, name in [(fig4, "fig4"), (fig5, "fig5")]:
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", {"dpi": 600})]:
        p = OUT / f"{name}.{ext}"; f.savefig(p, **kw); outs.append(p.name)

# ---------------- checks ----------------
# (1) read plotted values back from the artists
got = {}
for f, ax_list in [(fig4, [axb]), (fig5, [a5, b5])]:
    for ax in ax_list:
        for ln in ax.lines:
            gid = ln.get_gid()
            if not gid or "|line|" in gid:
                continue
            fig_tag, kind, *rest = gid.split("|")
            y = ln.get_ydata()
            if kind == "ci":
                got[f"{fig_tag}|{'|'.join(rest)}|ci_low"] = float(y[0]); got[f"{fig_tag}|{'|'.join(rest)}|ci_high"] = float(y[1])
            elif kind == "pt":
                got[f"{fig_tag}|{'|'.join(rest)}|estimate"] = float(y[0])
            elif kind == "run":
                m, g, run = rest
                got[f"{fig_tag}|{m}|{g}|run|{run}"] = float(y[0])
diffs = []
for p in plotted:
    k = f"{p['figure']}|{p['key']}"
    if k not in got:
        raise SystemExit(f"FAIL-CLOSED: plotted element missing {k}")
    diffs.append(abs(got[k] - p["expected"]))
max_diff = max(diffs)
# (3) filled markers vs Holm
fl = pd.DataFrame(filled_log)
f4 = fl[fl.figure == "fig4b"]
holm_sig = {(m, "G00") for m in MODELS if one(ta, model=m, statistic="P1").holm_p < ALPHA_LEVEL}
filled4 = {(r.model, r.item) for r in f4.itertuples() if r.filled}
other_sig = ta[ta.statistic.isin(["P2", "P3", "P4"]) & (ta.holm_p < ALPHA_LEVEL)][["model", "statistic"]].values.tolist()

src4_df = pd.DataFrame(src4); src5_df = pd.DataFrame(src5)
src4_df.to_csv(OUT / "source_data_fig4.csv", index=False, float_format="%.6f")
src5_df.to_csv(OUT / "source_data_fig5.csv", index=False, float_format="%.6f")
fl.to_csv(OUT / "marker_fill_log.csv", index=False)

R = ["# Figures 4 and 5: build report", "",
     f"Font used: {FONT}. matplotlib {matplotlib.__version__}. No estimation, bootstrap or API calls.", "",
     "## (1) Plotted values equal tabulated values",
     f"Elements checked by reading y-values back from the plotted artists: {len(plotted)} (points, CI ends, run-level dots). Maximum absolute difference: {max_diff:.3g}.", "",
     "## (2) NOT_AVAILABLE", ""] + [f"- {x}" for x in sorted(set(not_available))] + ["",
     "All point estimates and CIs required by the specification were tabulated; only run-level values for Figure 5 are missing.", "",
     "## (3) Filled markers vs Holm-significant primary tests",
     "`holm_gate_summary.csv` holds only `holm_monotone` and `gate_result` (all True / PASS); it has no significance column. Holm-adjusted p-values were read from `table_a_primary.csv` (`holm_p`, family P1–P4 within model).",
     f"- Figure 4b filled markers: {sorted(filled4)}.",
     f"- Holm-significant P1 (= G00): {sorted(holm_sig)}. Match: {filled4 == holm_sig}.",
     f"- Other Holm-significant primary tests (contrasts, not plotted as G): {other_sig}. G01, G10 and G11 are descriptive and drawn open.",
     "- Figure 5 uses a different convention by specification: filled = exploratory unadjusted 95% CI excludes zero; no Holm adjustment.",
     f"- Figure 5 filled: {sorted((r.figure, r.model, r.item) for r in fl[fl.figure != 'fig4b'].itertuples() if r.filled)}.", "",
     "## (4) Model order, colours and markers",
     "Both figures use the same constants: " + "; ".join(f"{m} {COLOR[m]} '{MARKER[m]}'" for m in MODELS) + ". Order (left to right within each x position): " + ", ".join(MODELS) + ".", "",
     "## (5) Files", "", ", ".join(outs), "",
     "## Notes",
     "- Run-level dots in Figure 4b are offset slightly right of each model's mean marker so they do not overlap it; they are technical replicates, not independent samples.",
     "- Figure 4a is a schematic and has no zero line (no data axis).",
     "- G00 and P1 have the same point estimate but separately tabulated CIs (different bootstrap keys in the synthesis), e.g. DeepSeek G00 [2,222, 12,041] vs P1 [2,387, 12,253]. Figure 4b plots the G00 rows; the P1 CI is in table_a_primary.csv if the text quotes P1.",
     "- The DeepSeek historical `Original` run in `table_b_run_primary.csv` (historical=True) is excluded; canonical runs only.",
     "- The 95% CIs are as tabulated: origin-block percentile bootstrap, R = 2,000 (frozen cross-model specification).",
     ]
(OUT / "figure_report.md").write_text("\n".join(R), encoding="utf8")

deliv = outs + ["source_data_fig4.csv", "source_data_fig5.csv", "column_mapping.csv", "marker_fill_log.csv", "figure_report.md"]
man = {"task": "Figures 4-5", "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version.split()[0], "matplotlib": matplotlib.__version__, "font": FONT,
       "script_sha256": sha(Path(__file__)), "inputs": [{"path": f"results/study2/{n}", "sha256": sha(SRC / n)} for n in INPUTS],
       "outputs": [{"path": f"results/figures/{n}", "sha256": sha(OUT / n)} for n in deliv], "max_abs_plot_vs_table_diff": max_diff, "new_estimation": False}
(OUT / "fig4_fig5_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf8")
print(json.dumps({"max_diff": max_diff, "filled4_match": filled4 == holm_sig, "outputs": outs, "font": FONT}, indent=2))
