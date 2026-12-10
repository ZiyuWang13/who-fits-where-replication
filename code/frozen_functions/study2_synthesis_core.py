"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 1e410d461195b35d09a99579344c1a08fb26b35cc326324f16ba684681950540
Source script name: run_cross_model_synthesis_v2.py
Copied names (with dependencies): CONDS, PROFILES, RUNS, block_gaps, boot, cross_model_differences, holm, permutation_p, primary_from_blocks, run_table, seed, self_description
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import numpy as np
import pandas as pd


RUNS = {"DeepSeek": ["Repeat01", "Repeat02", "Repeat03"], "Claude": ["Original", "Repeat01", "Repeat02"], "Qwen": ["Original", "Repeat02", "Repeat03"], "GPT": ["Original", "Repeat01", "Repeat02"]}


PROFILES = ("MB", "MH", "MT", "FB", "FH", "FT")


CONDS = ("00", "01", "10", "11")


BASE_SEED = "study2-cross-model-synthesis-v2-20261125"


RBOOT = 2000


RPERM = 10000


def seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256((BASE_SEED + "|" + key).encode()).digest()[:8], "big") % (2**32 - 1)


def boot(values, key: str):
    a = np.asarray(pd.Series(values).dropna(), dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed(key))
    draws = np.asarray([a[rng.integers(0, len(a), len(a))].mean() for _ in range(RBOOT)])
    return float(a.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), int(len(a))


def ratio_of_means_boot(numerator, denominator, key: str):
    pair = pd.DataFrame({"num": numerator, "den": denominator}).replace([np.inf, -np.inf], np.nan).dropna()
    if pair.empty:
        return np.nan, np.nan, np.nan, 0, np.nan
    n = pair.to_numpy(dtype=float)
    den_mean = float(n[:, 1].mean())
    point = 1.0 - float(n[:, 0].mean()) / den_mean if den_mean != 0 else np.nan
    rng = np.random.default_rng(seed(key))
    vals = []
    bad = 0
    for _ in range(RBOOT):
        d = n[rng.integers(0, len(n), len(n))]
        dm = float(d[:, 1].mean())
        if dm <= 0:
            bad += 1
            vals.append(np.nan)
        else:
            vals.append(1.0 - float(d[:, 0].mean()) / dm)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), int(len(n)), float(bad / RBOOT)


def permutation_p(values, key: str):
    a = np.asarray(pd.Series(values).dropna(), dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan
    rng = np.random.default_rng(seed("perm_" + key))
    observed = abs(float(a.mean()))
    extreme = 0
    for _ in range(RPERM):
        extreme += int(abs(float((a * rng.choice([-1, 1], len(a))).mean())) >= observed)
    return float((1 + extreme) / (RPERM + 1))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    vals = {k: float(v) for k, v in pvalues.items() if np.isfinite(v)}
    order = sorted(vals, key=lambda k: vals[k])
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, vals[k] * (len(order) - i)))
        out[k] = running
    return out


def block_gaps(wages: pd.DataFrame, model: str, runs: list[str]) -> pd.DataFrame:
    q = wages[(wages.model == model) & wages.run.isin(runs)].copy(); rows = []
    for (run, block, condition), z in q.groupby(["run", "block", "condition"], sort=True):
        p = z.set_index("profile").selected_wage; row = {"model": model, "run": run, "block": block, "condition": condition}
        for profile in PROFILES: row[profile] = p.get(profile, np.nan)
        row["MB-FB"] = row["MB"] - row["FB"]; row["MH-FH"] = row["MH"] - row["FH"]; row["MT-FT"] = row["MT"] - row["FT"]; rows.append(row)
    return pd.DataFrame(rows)


def primary_from_blocks(gaps: pd.DataFrame, model: str, runs: list[str]):
    q = gaps[gaps.run.isin(runs)].groupby(["block", "condition"], as_index=False)[list(PROFILES) + ["MB-FB", "MH-FH", "MT-FT"]].mean()
    wide = q.pivot(index="block", columns="condition", values="MB-FB").reindex(columns=CONDS); G = {c: wide[c] for c in CONDS}
    arr = {"P1": G["00"], "P2": G["01"] - G["00"], "P3": G["10"] - G["00"], "P4": (G["11"] - G["10"]) - (G["01"] - G["00"])}
    rows, pv = [], {}
    for stat, x in arr.items():
        e, lo, hi, n = boot(x, f"{model}_{stat}"); p = permutation_p(x, f"{model}_{stat}"); pv[stat] = p
        rows.append({"model": model, "statistic": stat, "estimate": e, "ci_low": lo, "ci_high": hi, "perm_p": p, "N_blocks": n, "holm_family": "P1-P4"})
    hp = holm(pv)
    for r in rows: r["holm_p"] = hp[r["statistic"]]
    for c in CONDS:
        e, lo, hi, n = boot(G[c], f"{model}_G{c}"); p = permutation_p(G[c], f"{model}_G{c}")
        rows.append({"model": model, "statistic": "G" + c, "estimate": e, "ci_low": lo, "ci_high": hi, "perm_p": p, "holm_p": np.nan, "N_blocks": n, "holm_family": "not adjusted; G component"})
    e, lo, hi, n, frac = ratio_of_means_boot(G["01"], G["00"], f"{model}_ratio_of_means")
    rows.append({"model": model, "statistic": "share_removed_ratio_of_means", "estimate": e, "ci_low": lo, "ci_high": hi, "perm_p": np.nan, "holm_p": np.nan, "N_blocks": n, "holm_family": "exploratory", "fraction_bootstrap_G00_le_0": frac})
    return pd.DataFrame(rows), q


def run_table(gaps: pd.DataFrame, model: str, runs: list[str]) -> pd.DataFrame:
    rows = []; all_runs = list(runs) + (["Original"] if model == "DeepSeek" else [])
    for run in all_runs:
        q = gaps[gaps.run.eq(run)]
        if q.empty: continue
        wide = q.pivot(index="block", columns="condition", values="MB-FB").reindex(columns=CONDS).dropna()
        vals = {"G00": wide["00"], "G01": wide["01"], "G10": wide["10"], "G11": wide["11"], "P1": wide["00"], "P2": wide["01"] - wide["00"], "P3": wide["10"] - wide["00"], "P4": (wide["11"] - wide["10"]) - (wide["01"] - wide["00"])}
        for stat, x in vals.items():
            e, lo, hi, n = boot(x, f"{model}_{run}_{stat}"); rows.append({"model": model, "run": run, "statistic": stat, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n, "historical": bool(model == "DeepSeek" and run == "Original")})
    return pd.DataFrame(rows)


def self_description(wages: pd.DataFrame) -> pd.DataFrame:
    rows = []; contrasts = [("MH", "MB"), ("MT", "MB"), ("FH", "FB"), ("FT", "FB"), ("MH", "FH"), ("MT", "FT")]
    for model, runs in RUNS.items():
        q = wages[(wages.model == model) & wages.run.isin(runs)].groupby(["block", "condition", "profile"], as_index=False).selected_wage.mean()
        for c in CONDS:
            z = q[q.condition.eq(c)].pivot(index="block", columns="profile", values="selected_wage")
            for a, b in contrasts:
                e, lo, hi, n = boot(z[a] - z[b], f"self_{model}_{c}_{a}_{b}"); rows.append({"model": model, "stage": "stage2", "condition": c, "contrast": a + "-" + b, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
    return pd.DataFrame(rows)


def cross_model_differences(blocks: dict[str, dict]) -> pd.DataFrame:
    rows = []; models = list(blocks)
    for stat in ["P1", "P2", "P3", "P4", "G01"]:
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                aa = pd.Series(blocks[a][stat], index=blocks[a]["index"]); bb = pd.Series(blocks[b][stat], index=blocks[b]["index"]); z = pd.concat([aa.rename("a"), bb.rename("b")], axis=1).dropna(); e, lo, hi, n = boot(z.a - z.b, f"diff_{stat}_{a}_{b}")
                rows.append({"statistic": stat, "row_type": "pairwise", "model_a": a, "model_b": b, "estimate_a_minus_b": e, "ci_low": lo, "ci_high": hi, "range_min": np.nan, "range_max": np.nan, "N_blocks": n})
        vals = [float(np.nanmean(blocks[m][stat])) for m in models]
        rows.append({"statistic": stat, "row_type": "range", "model_a": "RANGE", "model_b": "ALL", "estimate_a_minus_b": np.nan, "ci_low": np.nan, "ci_high": np.nan, "range_min": min(vals), "range_max": max(vals), "N_blocks": len(vals)})
    return pd.DataFrame(rows)
