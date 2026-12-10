"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: b6b06d37c7f6125a0a4d8543fcb67f5432b08210151220e2c44e4d2d9a42a050
Source script name: gender_pairs_analysis.py
Copied names (with dependencies): PROFILE_CODE_TO_GROUP, bootstrap_pay
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import numpy as np
import pandas as pd


R = 10_000


FIXED_SEED = 20261120


STAGES = ["0.Setup", "1.Submit", "1.1 After Submit", "2.Submit", "2.1 After Submit"]


PRIMARY_STAGES = ["pooled", "0.Setup", "1.Submit"]


PROFILE_CODE_TO_GROUP = {"MB": "基础男", "MH": "努力男", "MT": "优秀男", "FB": "基础女", "FH": "努力女", "FT": "优秀女"}


PAIR_LABELS = ["MB-FB", "MH-FH", "MT-FT", "MH-MB", "MT-MB", "FH-FB", "FT-FB"]


DERIVED_LABELS = ["(MH-FH)-(MB-FB)", "(MT-FT)-(MB-FB)", "(MH-FH)-(MT-FT)"]


ALL_LABELS = [*PAIR_LABELS[:3], *DERIVED_LABELS, *PAIR_LABELS[3:]]


PAIR_MAP = {
    "MB-FB": ("MB", "FB"), "MH-FH": ("MH", "FH"), "MT-FT": ("MT", "FT"),
    "MH-MB": ("MH", "MB"), "MT-MB": ("MT", "MB"), "FH-FB": ("FH", "FB"), "FT-FB": ("FT", "FB"),
}


def seed_for(*parts: object) -> int:
    key = "|".join([str(FIXED_SEED), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big", signed=False) % (2**63 - 1)


def benchmark_recomputed(draws, arrays):
    s = arrays["wage_sum"][draws].sum(0)
    n = arrays["wage_n"][draws].sum(0)
    return np.divide(s, n, out=np.full_like(s, np.nan, dtype=float), where=n > 0)


def pair_values(share, totals, draws, arrays, benchmark, label):
    """Return block-level values and validity, preserving paired block structure."""
    def one(pair_label):
        a_code, b_code = PAIR_MAP[pair_label]
        a, b = arrays["pi"][PROFILE_CODE_TO_GROUP[a_code]], arrays["pi"][PROFILE_CODE_TO_GROUP[b_code]]
        sa, sb = share[draws, a], share[draws, b]
        va = totals[draws, a] > 0
        vb = totals[draws, b] > 0
        safe = np.nan_to_num(benchmark, nan=0.0)
        return (sa * safe).sum(1) - (sb * safe).sum(1), va & vb

    if label in PAIR_MAP:
        return one(label)
    if label == "(MH-FH)-(MB-FB)":
        x, vx = one("MH-FH"); y, vy = one("MB-FB"); return x - y, vx & vy
    if label == "(MT-FT)-(MB-FB)":
        x, vx = one("MT-FT"); y, vy = one("MB-FB"); return x - y, vx & vy
    if label == "(MH-FH)-(MT-FT)":
        x, vx = one("MH-FH"); y, vy = one("MT-FT"); return x - y, vx & vy
    raise KeyError(label)


def stage_arrays(arrays, stage):
    if stage == "pooled":
        return arrays["pool_share"], arrays["pool_total"]
    si = arrays["si"][stage]
    return arrays["stage_share"][:, si], arrays["stage_total"][:, si]


def point_table(arrays, benchmark):
    rows = []
    draws = np.arange(len(arrays["blocks"]))
    for stage in ["pooled", *STAGES]:
        share, totals = stage_arrays(arrays, stage)
        for label in ALL_LABELS:
            vals, valid = pair_values(share, totals, draws, arrays, benchmark, label)
            rows.append({"estimand": label, "stage": stage, "point_estimate": float(vals[valid].mean()), "block_n": int(valid.sum()), "ci_low": np.nan, "ci_high": np.nan, "valid_reps": np.nan, "failed_reps": np.nan, "ci_status": "not_computed_post_application" if stage not in PRIMARY_STAGES else "pending_bootstrap"})
    return pd.DataFrame(rows)


def bootstrap_pay(arrays, benchmark_saved):
    draws_full = np.arange(len(arrays["blocks"]))
    point = point_table(arrays, benchmark_saved)
    boot = {(label, stage): [] for label in ALL_LABELS for stage in PRIMARY_STAGES}
    valid_counts = {(label, stage): [] for label in ALL_LABELS for stage in PRIMARY_STAGES}
    for rep in range(R):
        draws = np.random.default_rng(seed_for("blocks", rep)).integers(0, len(arrays["blocks"]), size=len(arrays["blocks"]))
        bench = benchmark_recomputed(draws, arrays)
        for stage in PRIMARY_STAGES:
            share, totals = stage_arrays(arrays, stage)
            for label in ALL_LABELS:
                vals, valid = pair_values(share, totals, draws, arrays, bench, label)
                boot[(label, stage)].append(float(vals[valid].mean()) if valid.any() else np.nan)
                valid_counts[(label, stage)].append(int(valid.sum()))
    for i, row in point.iterrows():
        if row.stage not in PRIMARY_STAGES:
            continue
        x = np.asarray(boot[(row.estimand, row.stage)], dtype=float)
        ok = np.isfinite(x)
        point.loc[i, "ci_low"] = np.percentile(x[ok], 2.5) if ok.any() else np.nan
        point.loc[i, "ci_high"] = np.percentile(x[ok], 97.5) if ok.any() else np.nan
        point.loc[i, "valid_reps"] = int(ok.sum())
        point.loc[i, "failed_reps"] = int((~ok).sum())
        point.loc[i, "ci_status"] = "percentile_95_recomputed_benchmark"
    return point, boot, valid_counts
