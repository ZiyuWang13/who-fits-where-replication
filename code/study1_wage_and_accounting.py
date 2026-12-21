"""Study 1: advertised-wage contrasts (F1), destination-category accounting, expected destination pay,
job characteristics. Inputs: data/study1/s1_wage_cells.csv, s1_blocks.csv, s1_wage_cells_by_destination.csv,
s1_job_characteristic_cells.csv. Outputs: results/study1/*.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import F1_VECTORS, INV_PROFILE, cell_design, cell_ols, contrasts, data, frozen, holm, out


def f1():
    wc = data("study1/s1_wage_cells.csv")
    rows = []
    for spec, fe in [("primary", "block_id"), ("occupation-label sensitivity", "occupation_code")]:
        b, V, G, N, r2 = cell_ols(wc, [fe, "stage"], fe)
        r = pd.DataFrame(contrasts(b, V, G, N, F1_VECTORS, specification=spec, r_squared=r2))
        r["p_holm_f1"] = holm(r.p)                       # Holm within the seven F1 contrasts
        rows.append(r)
        if spec == "primary":
            # Table 2, last two rows: male-female gaps within hardworking and talented profiles from the same model
            # (exploratory); Holm within these two contrasts only, so the F1 family of seven is unchanged
            g = pd.DataFrame(contrasts(b, V, G, N, {"MH-FH": {1: 1, 4: 1}, "MT-FT": {1: 1, 5: 1}}, specification=spec, r_squared=r2))
            g["p_holm_exploratory"] = holm(g.p)
            out(g, "study1", "f1_direct_gender_gaps")
    out(pd.concat(rows, ignore_index=True), "study1", "f1_wage_contrasts")
    wb = wc.merge(data("study1/s1_blocks.csv")[["block_id", "batch"]], on="block_id")
    rows = []
    for batch, part in wb.groupby("batch"):            # exploratory batch split
        b, V, G, N, _ = cell_ols(part, ["block_id", "stage"], "block_id")
        rows += contrasts(b, V, G, N, F1_VECTORS, batch=batch)
    out(pd.DataFrame(rows), "study1", "f1_two_batch_exploratory")


def destination_accounting():
    """Base vs destination-category FE models on the 61,777-row branch; CR1 base CI; 2,000-draw origin-block bootstrap
    of the signed change, replaying the frozen draw order (seed 20261110; blocks in order of first appearance)."""
    cc = data("study1/s1_wage_cells_by_destination.csv")
    b0, V0, G, N, _ = cell_ols(cc, ["block_id", "stage"], "block_id")
    b1, V1, _, _, _ = cell_ols(cc, ["block_id", "stage", "destination_code"], "block_id")
    X0, X1 = cell_design(cc, ["block_id", "stage"]), cell_design(cc, ["block_id", "stage", "destination_code"])
    n = cc.n.to_numpy(float); S = cc.wage_sum.to_numpy(float); bid = cc.block_id.to_numpy()
    order = cc.drop_duplicates("block_id").sort_values("block_order").block_id.tolist()
    suff = {k: {g: (X[bid == g].T @ (X[bid == g] * n[bid == g][:, None]), X[bid == g].T @ S[bid == g]) for g in order} for k, X in [(0, X0), (1, X1)]}
    rng = np.random.default_rng(20261110); B0, B1 = [], []
    for _ in range(2000):
        draw = rng.choice(order, size=len(order), replace=True)
        B0.append((np.linalg.pinv(sum(suff[0][g][0] for g in draw)) @ sum(suff[0][g][1] for g in draw))[:6])
        B1.append((np.linalg.pinv(sum(suff[1][g][0] for g in draw)) @ sum(suff[1][g][1] for g in draw))[:6])
    B0, B1 = np.array(B0), np.array(B1); tcrit = stats.t.ppf(.975, G - 1)
    vec = {**F1_VECTORS, "MH-FH": {1: 1, 4: 1}, "MT-FT": {1: 1, 5: 1}, "(MH-FH)-(MB-FB)": {4: 1}, "(MT-FT)-(MB-FB)": {5: 1}, "(MH-FH)-(MT-FT)": {4: 1, 5: -1}}
    rows = []
    for name, v in vec.items():
        w = np.zeros(6)
        for i, c in v.items(): w[i] = c
        a0 = np.r_[w, np.zeros(len(b0) - 6)]; a1 = np.r_[w, np.zeros(len(b1) - 6)]
        base, full = float(a0 @ b0), float(a1 @ b1); se0, se1 = float(np.sqrt(a0 @ V0 @ a0)), float(np.sqrt(a1 @ V1 @ a1))
        sg = B0 @ w - B1 @ w; lo, hi = base - tcrit * se0, base + tcrit * se0; elig = lo > 0 or hi < 0
        rows.append({"contrast": name, "N_rows": N, "beta_base": base, "beta_full": full, "signed_change_base_minus_full": base - full,
                     "base_se_CR1": se0, "base_ci_low": lo, "base_ci_high": hi, "signed_change_ci_low": float(np.quantile(sg, .025)),
                     "signed_change_ci_high": float(np.quantile(sg, .975)), "p_base": float(2 * stats.t.sf(abs(base / se0), G - 1)),
                     "p_fe": float(2 * stats.t.sf(abs(full / se1), G - 1)), "point_signed_share_pct": (base - full) / base * 100 if elig else np.nan})
    out(pd.DataFrame(rows), "study1", "destination_fe_accounting")   # Results 2.2, SI Table 2D2, Fig. 2c / Table 6


def expected_pay():
    """Expected destination-category pay: frozen bootstrap (10,000 replicates, in-sample benchmark recomputed in each)."""
    ep = frozen("expected_pay_core")
    cc = data("study1/s1_wage_cells_by_destination.csv")
    blocks = sorted(cc.block_id.unique()); cats = sorted(cc.destination_code.unique())
    groups = ["基础男", "努力男", "优秀男", "基础女", "努力女", "优秀女"]       # frozen profile order (MB, MH, MT, FB, FH, FT)
    stg = ["0.Setup", "1.Submit", "1.1 After Submit", "2.Submit", "2.1 After Submit"]
    bi = {x: i for i, x in enumerate(blocks)}; ci = {x: i for i, x in enumerate(cats)}; pi = {x: i for i, x in enumerate(groups)}; si = {x: i for i, x in enumerate(stg)}
    pool = np.zeros((len(blocks), 6, len(cats))); stc = np.zeros((len(blocks), 5, 6, len(cats))); ws = np.zeros((len(blocks), len(cats))); wn = np.zeros_like(ws)
    for r in cc.itertuples(index=False):
        b, s, p, k = bi[r.block_id], si[r.stage], pi[INV_PROFILE[r.profile]], ci[r.destination_code]
        pool[b, p, k] += r.n; stc[b, s, p, k] += r.n; ws[b, k] += r.wage_sum; wn[b, k] += r.n
    pt, st = pool.sum(2), stc.sum(3)
    arrays = {"blocks": blocks, "cats": cats, "groups": groups, "stages": stg,
              "pool_share": np.divide(pool, pt[:, :, None], out=np.zeros_like(pool), where=pt[:, :, None] > 0),
              "stage_share": np.divide(stc, st[:, :, :, None], out=np.zeros_like(stc), where=st[:, :, :, None] > 0),
              "pool_total": pt, "stage_total": st, "wage_sum": ws, "wage_n": wn, "pi": pi, "si": si}
    bench = ws.sum(0) / wn.sum(0); arrays["bench_fixed"] = bench
    out(ep.bootstrap_pay(arrays, bench)[0], "study1", "expected_destination_pay")       # Results 2.2, SI Table 2D1
    cellpay = (arrays["stage_share"] * bench[None, None, None, :]).sum(3); valid = st > 0
    names = {"MH": "Hard-working Male", "MT": "Talented Male", "MB": "Baseline Male", "FH": "Hard-working Female", "FT": "Talented Female", "FB": "Baseline Female"}
    code = {v: k for k, v in INV_PROFILE.items()}
    t5 = [{"profile": names[code[g]], **{s: float(cellpay[:, si[s], pi[g]][valid[:, si[s], pi[g]]].mean()) for s in stg}} for g in groups]
    out(pd.DataFrame(t5), "study1", "table5_expected_pay_by_stage")                     # Fig. 2b / Table 5


def job_characteristics():
    jc = data("study1/s1_job_characteristic_cells.csv")
    rows = []
    for ch in ["company_size", "experience", "job_education"]:
        c = jc[jc.characteristic == ch]
        b, V, G, N, _ = cell_ols(c, ["occupation_code", "stage"], "block_id", extra="level")
        se = float(np.sqrt(V[6, 6]))
        rows.append({"characteristic": ch, "coefficient_per_level": float(b[6]), "se": se, "p": float(2 * stats.t.sf(abs(b[6] / se), G - 1)), "n_rows": N, "clusters": G})
    out(pd.DataFrame(rows), "study1", "job_characteristic_coefficients")                # SI Table 2D
    x = jc.assign(large_company=np.where(jc.characteristic.eq("company_size"), (jc.level >= 6).astype(float), np.nan),
                  senior_requirement=np.where(jc.characteristic.eq("experience"), (jc.level >= 3).astype(float), np.nan))
    rows = []
    for meas, ch, col in [("company_size_level", "company_size", "level"), ("large_company", "company_size", "large_company"), ("experience_level", "experience", "level"),
                          ("senior_requirement", "experience", "senior_requirement"), ("job_education_level", "job_education", "level")]:
        z = x[x.characteristic == ch].assign(v=lambda d, col=col: d[col] * d.n)
        cm = z.groupby(["block_id", "stage", "profile"]).agg(v=("v", "sum"), n=("n", "sum")).reset_index(); cm["m"] = cm.v / cm.n
        for (s, p), q in cm.groupby(["stage", "profile"]):
            rows.append({"measure": meas, "stage": s, "profile": p, "estimate": q.m.mean(), "n_blocks": len(q)})   # equal block weights
    out(pd.DataFrame(rows), "study1", "job_characteristics_profile_stage")              # SI Tables C1.1–C3.1, C1.2, C2.2
    lv = jc.groupby(["characteristic", "level"]).agg(wage_sum=("wage_sum", "sum"), n=("n", "sum")).reset_index()
    lv["mean_wage"] = lv.wage_sum / lv.n
    out(lv[["characteristic", "level", "mean_wage", "n"]], "study1", "job_characteristics_level_wage")


def main():
    f1(); destination_accounting(); expected_pay(); job_characteristics()


if __name__ == "__main__":
    main()
