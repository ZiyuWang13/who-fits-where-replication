"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 81432c94c5c2dc6feff27169279439c13649929ae41a31852a1bcc131a7c2977
Source script name: study1_v22_sdr_build_and_analyze.py
Copied names (with dependencies): analyze, wide_table
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import itertools
import warnings
import numpy as np
import pandas as pd


GROUPS = ["MB", "MH", "MT", "FB", "FH", "FT"]


WAVES = ["0.Setup", "1.Submit", "1.1 After Submit", "2.Submit", "2.1 After Submit"]


OUT_WAVES = ["0.Setup", "1.Submit", "1.1.After Submit", "2.Submit", "2.1.After Submit"]


LABEL = dict(zip(WAVES, OUT_WAVES))


R_BOOT = 10_000


SEEDS = {"F2_base": 20261109, "pooled_omnibus": 20261109, "stage_sdr": 20261110, "all_15_pairs": 20261110,
         "sdr_transition": 20261111, "stage_omnibus": 20261114}


F2 = ["H×Gender", "T×Gender", "HvsT"]


GENDER_PAIRS = {"MB-FB": "FB|MB", "MH-FH": "FH|MH", "MT-FT": "FT|MT"}


PAIRS = sorted("|".join(sorted(x)) for x in itertools.combinations(GROUPS, 2))


def child_seed(seed: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "big") % (2**63 - 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p, kind="stable"); out = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); out[i] = running
    return out


def boot(vals, seed):
    a = np.asarray(vals, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return (np.nan,) * 7
    rng = np.random.default_rng(seed); z = np.empty(R_BOOT)
    for i in range(R_BOOT):
        z[i] = a[rng.integers(0, len(a), len(a))].mean()
    lo, hi = np.quantile(z, [.025, .975]); le = (1 + np.sum(z <= 0)) / (R_BOOT + 1); ge = (1 + np.sum(z >= 0)) / (R_BOOT + 1)
    return float(a.mean()), float(lo), float(hi), float(min(1.0, 2 * min(le, ge))), int(len(a)), float(z.mean()), float(z.std(ddof=1))


def wide_table(series: pd.Series) -> pd.DataFrame:
    w = series.unstack("pair").reindex(columns=PAIRS).sort_index()
    for name, pair in GENDER_PAIRS.items():
        w[name] = w[pair]
    w["H×Gender"] = w["MH-FH"] - w["MB-FB"]; w["T×Gender"] = w["MT-FT"] - w["MB-FB"]; w["HvsT"] = w["MH-FH"] - w["MT-FT"]
    return w


def permutation_draws(seed, n_blocks):
    rng = np.random.default_rng(seed); index = {g: i for i, g in enumerate(GROUPS)}
    perms = np.empty((R_BOOT, n_blocks, 6), dtype=np.int8)
    for z in range(R_BOOT):
        for b in range(n_blocks):
            perms[z, b] = [index[x] for x in rng.permutation(GROUPS)]
    return perms


PAIR_POS = {k: i for i, k in enumerate(PAIRS)}


PAIR_A = np.array([GROUPS.index(k.split("|")[0]) for k in PAIRS])


PAIR_B = np.array([GROUPS.index(k.split("|")[1]) for k in PAIRS])


LOOKUP = np.full((6, 6), -1, dtype=np.int8)


for i_, a_ in enumerate(GROUPS):
    for j_, b_ in enumerate(GROUPS):
        if i_ != j_:
            LOOKUP[i_, j_] = PAIR_POS["|".join(sorted((a_, b_)))]


def omnibus_pooled(w):
    blocks = sorted(w.index.get_level_values("sample_id").unique())
    mat = w[PAIRS].groupby("sample_id").mean().reindex(blocks).to_numpy(float)
    T = float(np.nanvar(np.nanmean(mat, axis=0), ddof=1))
    perms = permutation_draws(SEEDS["pooled_omnibus"], len(blocks))
    valid = np.isfinite(mat); filled = np.where(valid, mat, 0.0); null = np.empty(R_BOOT)
    for z in range(R_BOOT):
        target = LOOKUP[perms[z][:, PAIR_A], perms[z][:, PAIR_B]]
        acc = np.bincount(target.ravel(), weights=filled.ravel(), minlength=15); cnt = np.bincount(target.ravel(), weights=valid.ravel().astype(float), minlength=15)
        null[z] = np.nanvar(acc / np.where(cnt > 0, cnt, np.nan), ddof=1)
    return {"statistic": "variance across 15 pair means", "N_blocks": len(blocks), "observed_T": T, "null_mean": float(null.mean()), "p_plus1": float((1 + np.sum(null >= T)) / (R_BOOT + 1)), "R": R_BOOT, "seed": SEEDS["pooled_omnibus"], "non_invariant": bool(np.ptp(null) > 0)}


def omnibus_stage(w):
    blocks = sorted(w.index.get_level_values("sample_id").unique())
    perms = permutation_draws(SEEDS["stage_omnibus"], len(blocks)); out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for st in WAVES:
            mat = w.xs(st, level="wave")[PAIRS].reindex(blocks).to_numpy(float)
            T = float(np.nanvar(np.nanmean(mat, axis=0), ddof=1)); null = np.empty(R_BOOT); rows = np.arange(len(blocks))[:, None]
            for z in range(R_BOOT):
                target = LOOKUP[perms[z][:, PAIR_A], perms[z][:, PAIR_B]]
                null[z] = np.nanvar(np.nanmean(mat[rows, target], axis=0), ddof=1)
            out.append({"stage": LABEL[st], "statistic": "variance across 15 pair means", "observed_T": T, "null_mean": float(null.mean()), "p_plus1": float((1 + np.sum(null >= T)) / (R_BOOT + 1)), "R": R_BOOT, "seed": SEEDS["stage_omnibus"], "N_blocks": len(blocks),
                        "N_blocks_with_all_15_pairs": int(np.isfinite(mat).all(axis=1).sum())})
    return pd.DataFrame(out)


def analyze(w: pd.DataFrame, complete_blocks) -> dict:
    res = {}
    rows, rows_stages = [], []
    for c in F2:
        s = w[c].groupby("sample_id")
        block_mean = s.mean().dropna(); seed = child_seed(SEEDS["F2_base"], f"F2|{c}")
        est, lo, hi, p, n, bm, bsd = boot(block_mean.to_numpy(float), seed)
        rows.append({"analysis": "F2 pooled across observed stages", "contrast": c, "N_blocks": n, "estimate": est, "sd": float(block_mean.std(ddof=1)), "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "bootstrap_mean": bm, "bootstrap_sd": bsd, "bootstrap_reps": R_BOOT, "seed": seed})
        used = s.count()
        rows_stages.append({"contrast": c, **{f"blocks_with_{k}_stages": int((used == k).sum()) for k in range(6)}, "blocks_with_fewer_than_5": ";".join(sorted(used[used < 5].index))})
    f2 = pd.DataFrame(rows); f2["p_holm"] = holm(f2.bootstrap_p); res["f2"] = f2; res["stages_used"] = pd.DataFrame(rows_stages)
    st_rows = []
    for st in WAVES:
        x = w.xs(st, level="wave")
        for name in GENDER_PAIRS:
            seed = child_seed(SEEDS["stage_sdr"], f"pair|{st}|{name}"); est, lo, hi, p, n, *_ = boot(x[name].dropna().to_numpy(float), seed)
            st_rows.append({"kind": "pair measure", "stage": LABEL[st], "contrast": name, "estimate": est, "ci_low": lo, "ci_high": hi, "bootstrap_p": np.nan, "N_blocks": n, "seed": seed})
        for name in F2:
            seed = child_seed(SEEDS["stage_sdr"], f"contrast|{st}|{name}"); est, lo, hi, p, n, *_ = boot(x[name].dropna().to_numpy(float), seed)
            st_rows.append({"kind": "tested SDR contrast", "stage": LABEL[st], "contrast": name, "estimate": est, "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "N_blocks": n, "seed": seed})
    res["stage"] = pd.DataFrame(st_rows)
    tr = [(WAVES[0], WAVES[1]), (WAVES[1], WAVES[2]), (WAVES[2], WAVES[3]), (WAVES[3], WAVES[4]), (WAVES[0], WAVES[4])]; ch = []
    complete_blocks = set(complete_blocks)
    for a, b in tr:
        l = w.xs(a, level="wave"); r_ = w.xs(b, level="wave"); ix = l.index.intersection(r_.index)
        for name in GENDER_PAIRS:
            d = (r_.loc[ix, name] - l.loc[ix, name]).dropna(); seed = child_seed(SEEDS["sdr_transition"], f"primary|{a}|{b}|{name}"); est, lo, hi, p, n, *_ = boot(d.to_numpy(float), seed)
            ch.append({"set": "primary endpoint-matched", "from_stage": LABEL[a], "to_stage": LABEL[b], "contrast": name, "estimate": est, "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "N_blocks": n, "seed": seed})
            ix2 = [i for i in ix if i in complete_blocks]; d2 = (r_.loc[ix2, name] - l.loc[ix2, name]).dropna(); seed = child_seed(SEEDS["sdr_transition"], f"complete|{a}|{b}|{name}"); est, lo, hi, p, n, *_ = boot(d2.to_numpy(float), seed)
            ch.append({"set": "five-stage-complete sensitivity", "from_stage": LABEL[a], "to_stage": LABEL[b], "contrast": name, "estimate": est, "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "N_blocks": n, "seed": seed})
    res["transitions"] = pd.DataFrame(ch)
    grp = {}
    SIGNAL = {"MB": "B", "MH": "H", "MT": "T", "FB": "B", "FH": "H", "FT": "T"}
    for p in PAIRS:
        a, b = p.split("|")
        grp[p] = "same signal / different gender" if SIGNAL[a] == SIGNAL[b] and a[0] != b[0] else ("same gender / different signal" if SIGNAL[a] != SIGNAL[b] and a[0] == b[0] else "different gender and signal")
    all15 = []
    for st in WAVES:
        x = w.xs(st, level="wave")
        for p in PAIRS:
            seed = child_seed(SEEDS["all_15_pairs"], f"allpair|{st}|{p}"); est, lo, hi, _, n, *_ = boot(x[p].dropna().to_numpy(float), seed)
            all15.append({"stage": LABEL[st], "pair": p.replace("|", "-"), "pair_group": grp[p], "estimate": est, "ci_low": lo, "ci_high": hi, "N_blocks": n, "seed": seed})
    res["all15"] = pd.DataFrame(all15)
    res["omnibus_pooled"] = pd.DataFrame([omnibus_pooled(w)]); res["omnibus_stage"] = omnibus_stage(w)
    return res
