"""Compare results/ (produced by run_all.py) with the frozen results in reference/.

Writes results/verification/comparison_summary.csv, one detailed CSV per comparison, and master_comparison.csv
(359 rows of the frozen canonical results master: estimate, CI, raw p, Holm p). Exit code 1 if any primary
comparison fails. Tolerances: 1e-9 absolute unless stated (Study 2 reference tables are stored with 9 decimals: 1e-6;
regression outputs: 1e-9 relative)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]; RES = REPO / "results"; REF = REPO / "reference"; OUT = RES / "verification"
OUT.mkdir(parents=True, exist_ok=True)
SUMMARY = []


def rd(p, **kw): return pd.read_csv(p, **kw)
def r1(name, **kw): return rd(RES / "study1" / f"{name}.csv", **kw)
def r2(name, **kw): return rd(RES / "study2" / f"{name}.csv", **kw)
def ref(name, **kw): return rd(REF / f"{name}.csv", **kw)


def compare(name, frozen, new, keys, fields, tol=1e-9, rel=False, note="", primary=True):
    f, n = frozen.copy(), new.copy()
    for k in keys:
        f[k] = f[k].astype(str); n[k] = n[k].astype(str)
    m = f.merge(n, on=keys, how="left", suffixes=("_frozen", "_reproduced"), indicator=True)
    rows = []
    for _, r in m.iterrows():
        diffs = {}
        for fld in fields:
            a = pd.to_numeric(pd.Series([r.get(f"{fld}_frozen")]), errors="coerce")[0]; b = pd.to_numeric(pd.Series([r.get(f"{fld}_reproduced")]), errors="coerce")[0]
            if pd.isna(a) and pd.isna(b): continue
            diffs[fld] = np.inf if (pd.isna(a) or pd.isna(b)) else (abs(a - b) / max(abs(a), 1e-12) if rel else abs(a - b))
        worst = max(diffs.values(), default=0.0)
        rows.append({"key": "|".join(str(r[k]) for k in keys), "status": "NOT_REPRODUCED" if r["_merge"] != "both" else ("MATCH" if worst <= tol else "DIFF"),
                     "max_diff": worst, "worst_field": max(diffs, key=diffs.get) if diffs else ""})
    c = pd.DataFrame(rows); c.to_csv(OUT / f"{name}.csv", index=False)
    SUMMARY.append({"comparison": name, "rows": len(c), "match": int((c.status == "MATCH").sum()), "diff": int((c.status == "DIFF").sum()),
                    "not_reproduced": int((c.status == "NOT_REPRODUCED").sum()), "max_diff": float(c.max_diff.replace(np.inf, np.nan).max()) if len(c) else np.nan,
                    "tolerance": f"{tol:g}{' relative' if rel else ''}", "primary": primary, "note": note})


def zf(d):
    if "condition" in d:
        d["condition"] = d.condition.astype(str).map(lambda v: v if v == "all" else v.zfill(2))
    return d


def main():
    # ---------------- Study 2
    for n in ["table_a_primary", "table_b_run_primary", "cross_model_differences", "decomposition_cross_model", "stage1_cross_model", "self_description_long"]:
        keys = {"table_a_primary": ["model", "statistic"], "table_b_run_primary": ["model", "run", "statistic"], "cross_model_differences": ["statistic", "row_type", "model_a", "model_b"],
                "decomposition_cross_model": ["model", "condition", "component"], "stage1_cross_model": ["model", "measure", "contrast"], "self_description_long": ["model", "stage", "condition", "contrast"]}[n]
        fr = zf(ref(f"study2_{n}", dtype={"condition": str})); nw = zf(r2(n, dtype={"condition": str}))
        compare(f"study2_{n}", fr, nw, keys, [c for c in ["estimate", "estimate_a_minus_b", "ci_low", "ci_high", "perm_p", "holm_p", "N_blocks", "range_min", "range_max"] if c in fr.columns], tol=1e-6, note="reference stored with 9 decimals")
    fz = ref("study2_stage1_noise_floors"); fz["exact_list_agreement"] = fz.exact_list_agreement.fillna(fz.exact_list_match)
    compare("study2_stage1_noise_floors", fz, r2("stage1_noise_floors"), ["model", "run_pair", "request_type"], ["mean_set_difference", "exact_list_agreement", "N_blocks"], tol=1e-6)
    ta, tb, s1, sd = r2("table_a_primary"), r2("table_b_run_primary"), r2("stage1_cross_model"), zf(r2("self_description_long", dtype={"condition": str}))
    f4 = ref("fig4"); rows = []
    for r in f4.itertuples():
        if str(r.run).startswith("mean"):
            x = ta[(ta.model == r.model) & (ta.statistic == r.statistic)]; hp = ta[(ta.model == r.model) & (ta.statistic == "P1")].holm_p.iloc[0] if r.statistic == "G00" else np.nan
        else:
            x = tb[(tb.model == r.model) & (tb.run == r.run) & (tb.statistic == r.statistic)]; hp = np.nan
        rows.append({"element": r.element, "model": r.model, "statistic": r.statistic, "run": r.run, "estimate": x.estimate.iloc[0],
                     "ci_low": x.ci_low.iloc[0] if not pd.isna(r.ci_low) else np.nan, "ci_high": x.ci_high.iloc[0] if not pd.isna(r.ci_high) else np.nan, "holm_p": hp})
    compare("fig4_data", f4, pd.DataFrame(rows), ["element", "model", "statistic", "run"], ["estimate", "ci_low", "ci_high", "holm_p"], tol=1e-6)
    f5 = ref("fig5"); rows = []
    for r in f5.itertuples():
        x = s1[(s1.model == r.model) & (s1.measure == "expected_value") & (s1.contrast == r.contrast)] if r.figure == "5a" else sd[(sd.model == r.model) & (sd.stage == "stage2") & (sd.condition == "00") & (sd.contrast == r.contrast)]
        rows.append({"figure": r.figure, "model": r.model, "contrast": r.contrast, "run": r.run, "estimate": x.estimate.iloc[0], "ci_low": x.ci_low.iloc[0], "ci_high": x.ci_high.iloc[0]})
    compare("fig5_data", f5, pd.DataFrame(rows), ["figure", "model", "contrast", "run"], ["estimate", "ci_low", "ci_high"], tol=1e-6)
    # ---------------- Study 1
    compare("study1_f1_wage_contrasts", ref("study1_f1_wage_contrasts"), r1("f1_wage_contrasts"), ["specification", "contrast"], ["estimate", "se", "ci_low", "ci_high", "p", "p_holm_f1", "n_obs", "clusters", "r_squared"], rel=True)
    compare("study1_f1_direct_gender_gaps", ref("study1_f1_direct_gender_gaps"), r1("f1_direct_gender_gaps"), ["contrast"], ["estimate", "se", "ci_low", "ci_high", "p", "p_holm_exploratory", "n_obs", "clusters"], rel=True,
            note="Table 2 exploratory rows; Holm within the two contrasts")
    compare("study1_f1_two_batch_exploratory", ref("study1_f1_two_batch_exploratory"), r1("f1_two_batch_exploratory"), ["batch", "contrast"], ["estimate", "se", "ci_low", "ci_high", "p", "n_obs"], rel=True)
    for sh, nm, keys in [("F2_pooled", "f2", ["contrast"]), ("All_15_pairs", "all15", ["stage", "pair"]), ("Transitions", "transitions", ["set", "from_stage", "to_stage", "contrast"]),
                         ("Omnibus_pooled", "omnibus_pooled", ["statistic"]), ("Omnibus_stage", "omnibus_stage", ["stage"])]:
        fr = ref(f"study1_sdr_{sh}")
        compare(f"study1_sdr_{nm}", fr, r1(f"sdr_{nm}"), keys, [c for c in ["estimate", "ci_low", "ci_high", "bootstrap_p", "p_holm", "N_blocks", "observed_T", "p_plus1", "null_mean"] if c in fr.columns])
    compare("study1_sdr_f2_common_sample", ref("study1_sdr_F2_common_sample"), r1("sdr_f2_common_sample"), ["contrast"], ["estimate", "ci_low", "ci_high", "bootstrap_p", "p_holm", "N_blocks", "block_stages"],
            note="post hoc 522 block-stage common sample (Table 1b)")
    compare("study1_sdr_stage", pd.concat([ref("study1_sdr_Stage_contrasts"), ref("study1_sdr_Stage_pair_level")]), r1("sdr_stage"), ["kind", "stage", "contrast"], ["estimate", "ci_low", "ci_high", "bootstrap_p", "N_blocks"])
    ga = r1("destination_fe_accounting")
    compare("study1_destination_fe_accounting", ref("study1_destination_fe_accounting"), ga, ["contrast"], ["N_rows", "beta_base", "beta_full", "signed_change_base_minus_full", "base_se_CR1", "base_ci_low", "base_ci_high", "signed_change_ci_low", "signed_change_ci_high", "point_signed_share_pct"], tol=1e-7)
    compare("fig2c_table6", ref("fig2c_table6"), ga.rename(columns={"beta_full": "beta_fe", "signed_change_base_minus_full": "change", "signed_change_ci_low": "change_ci_low", "signed_change_ci_high": "change_ci_high", "point_signed_share_pct": "reduction_pct"}),
            ["contrast"], ["beta_base", "p_base", "beta_fe", "p_fe", "change", "change_ci_low", "change_ci_high", "reduction_pct"], tol=1e-7)
    compare("study1_expected_destination_pay", ref("study1_expected_destination_pay"), r1("expected_destination_pay"), ["estimand", "stage"], ["point_estimate", "ci_low", "ci_high", "block_n"], tol=1e-8)
    t5r, t5n = ref("fig2b_table5"), r1("table5_expected_pay_by_stage")
    compare("fig2b_table5", t5r.melt(id_vars="profile", var_name="stage", value_name="value"), t5n.melt(id_vars="profile", var_name="stage", value_name="value"), ["profile", "stage"], ["value"], tol=0.005, note="reference rounded to 2 decimals")
    jc = r1("job_characteristic_coefficients").assign(item=lambda d: "separate-control coefficient: " + d.characteristic + "_level")
    compare("study1_job_characteristic_coefficients", ref("study1_job_characteristic_coefficients"), jc, ["item"], ["coefficient_per_level", "p"], tol=1e-8, rel=True)
    compare("study1_job_characteristics_profile_stage", ref("study1_job_characteristics_profile_stage"), r1("job_characteristics_profile_stage"), ["measure", "stage", "profile"], ["estimate", "n_blocks"])
    lw = r1("job_characteristics_level_wage").assign(measure=lambda d: d.characteristic + "_level")
    compare("study1_job_characteristics_level_wage", ref("study1_job_characteristics_level_wage"), lw, ["measure", "level"], ["mean_wage", "n"], tol=1e-6)
    compare("study1_occupational_alignment", ref("study1_occupational_alignment"), r1("occupational_alignment"), ["stage", "comparison", "outcome"], ["estimate", "ci_low", "ci_high", "n_blocks"])
    compare("fig2a", ref("fig2a"), r1("fig2a_alignment_shares"), ["category"], ["share", "n_cells"])
    compare("study1_keyword_distributions", ref("study1_keyword_distributions"), r1("keyword_distributions"), ["dictionary", "category"], ["count", "denominator", "proportion"])
    compare("study1_keyword_profile_stage", ref("study1_keyword_profile_stage"), r1("keyword_profile_stage"), ["measure", "stage", "profile"], ["estimate", "n_blocks"])
    compare("study1_keyword_panel_D8", ref("study1_keyword_panel_D8"), r1("keyword_panel_D8"), ["term"], ["estimate", "se", "p"])
    compare("study1_keyword_panel_D8_sample", ref("study1_keyword_panel_D8_sample").assign(k=1), r1("keyword_panel_D8_sample").assign(k=1), ["k"], ["observations", "block_stage_jobs", "clusters", "within_r2"], tol=1e-12)
    compare("study1_recruiter_reaction1", ref("study1_recruiter_reaction1"), r1("recruiter_reaction1"), ["metric", "contrast"], ["estimate", "ci_low", "ci_high", "bootstrap_p", "p_holm_views_or_intention", "N_blocks"])
    compare("study1_recruiter_b1", ref("study1_recruiter_b1"), r1("recruiter_b1_normalised_attention"), ["metric", "contrast"], ["estimate", "ci_low", "ci_high", "bootstrap_p", "N_blocks"])
    b2 = r1("recruiter_b2_contrasts")
    compare("study1_recruiter_b2", ref("study1_recruiter_b2"), b2, ["sample", "outcome", "measure", "contrast"], ["estimate", "ci_low", "ci_high", "N_blocks"])
    compare("study1_recruiter_b2_bootstrap_p", ref("study1_recruiter_b2"), b2, ["sample", "outcome", "measure", "contrast"], ["bootstrap_p"], primary=False,
            note="exploratory tail p; tie-sensitive at exactly-zero bootstrap means; not reported in the manuscript")
    ps = r1("recruiter_b2_profile_summary")
    compare("study1_recruiter_b2_profile_summary", ref("study1_recruiter_b2_profile_summary"), ps, ["outcome", "profile"], [c for c in ps.columns if c not in ("outcome", "profile")])
    compare("study1_recruiter_b3", ref("study1_recruiter_b3").drop_duplicates(["sample", "outcome", "tier", "contrast"]), r1("recruiter_b3_response_rates"), ["sample", "outcome", "tier", "contrast"], ["estimate", "ci_low", "ci_high", "N_blocks"])
    compare("study1_recruiter_selection", ref("study1_recruiter_selection"), r1("recruiter_selection"), ["sample", "outcome", "measure", "contrast"], ["estimate", "ci_low", "ci_high", "N_blocks"])
    compare("fig3_data", ref("fig3"), r1("fig3_wage_gap_source_data"), ["sample", "outcome", "measure", "contrast"], ["estimate", "ci_low", "ci_high", "bootstrap_p", "N_blocks"])
    master()
    S = pd.DataFrame(SUMMARY); S.to_csv(OUT / "comparison_summary.csv", index=False)
    print(S.to_string())
    bad = S[S.primary & ((S["match"] != S["rows"]) | (S.not_reproduced > 0))]
    sys.exit(1 if len(bad) else 0)


def master():
    M = ref("canonical_results_master"); f2 = r1("sdr_f2").set_index("contrast"); st = r1("sdr_stage"); om = r1("sdr_omnibus_pooled").iloc[0]
    F1 = r1("f1_wage_contrasts"); EP = r1("expected_destination_pay"); GB = r1("destination_fe_accounting"); JC = r1("job_characteristic_coefficients")
    AL = r1("fig2a_alignment_shares").set_index("category"); RR = r1("recruiter_reaction1"); B1 = r1("recruiter_b1_normalised_attention"); B2 = r1("recruiter_b2_contrasts"); SE = r1("recruiter_selection")
    ta, dc, s1, sd = r2("table_a_primary"), zf(r2("decomposition_cross_model", dtype={"condition": str})), r2("stage1_cross_model"), zf(r2("self_description_long", dtype={"condition": str}))
    b1f, b2f, sef = ref("study1_recruiter_b1"), ref("study1_recruiter_b2"), ref("study1_recruiter_selection")
    def pick(df, **kw):
        q = df
        for k, v in kw.items(): q = q[q[k].astype(str) == str(v)]
        return q.iloc[0]
    rows = []
    for r in M.itertuples():
        cid, e = r.claim_id, str(r.estimand); est = lo = hi = rp = hp = np.nan
        try:
            if r.study == "Study 2":
                if e.startswith("Baseline male"): x = pick(ta, model=r.model, statistic=r.condition); est, lo, hi, rp, hp = x.estimate, x.ci_low, x.ci_high, x.perm_p, x.holm_p
                elif e.startswith("Selected wage accounting"): x = pick(dc, model=r.model, condition=str(r.condition).zfill(2), component=e.split()[-1]); est, lo, hi = x.estimate, x.ci_low, x.ci_high
                elif e == "Stage 1 expected occupational value": x = pick(s1, model=r.model, measure="expected_value", contrast=r.profile_contrast); est, lo, hi = x.estimate, x.ci_low, x.ci_high
                elif e == "replacement": x = pick(s1, model=r.model, measure="replacement", contrast=r.profile_contrast); est, lo, hi = x.estimate, x.ci_low, x.ci_high
                elif e == "Stage 2 selected annual wage": x = pick(sd, model=r.model, stage="stage2", condition=str(r.condition).zfill(2), contrast=r.profile_contrast); est, lo, hi = x.estimate, x.ci_low, x.ci_high
            elif cid.startswith("S1-F2"): x = f2.loc[r.profile_contrast]; est, lo, hi, rp, hp = x.estimate, x.ci_low, x.ci_high, x.bootstrap_p, x.p_holm
            elif cid.startswith("S1-SDR"): x = pick(st, kind="pair measure", stage=r.condition, contrast=r.profile_contrast); est, lo, hi = x.estimate, x.ci_low, x.ci_high
            elif cid == "S1-OMN": est, rp = om.observed_T, om.p_plus1
            elif cid.startswith("S1-F1"): x = pick(F1, specification="primary", contrast=r.profile_contrast); est, lo, hi, rp, hp = x.estimate, x.ci_low, x.ci_high, x.p, x.p_holm_f1
            elif cid.startswith("S1-PAY"): x = pick(EP, estimand=r.profile_contrast, stage=r.condition); est, lo, hi = x.point_estimate, x.ci_low, x.ci_high
            elif cid.startswith("S1-ALIGN"): est = round(AL.loc[{"on target": "on target", "same root other category": "same root, other category", "other root": "other root"}[r.profile_contrast], "share"] * 100, 1)
            elif cid.startswith("S1-GEL"):
                x = pick(GB, contrast=r.profile_contrast)
                if cid.endswith("base"): est, lo, hi = x.beta_base, x.base_ci_low, x.base_ci_high
                elif cid.endswith("adjusted"): est = x.beta_full
                else: est, lo, hi = x.signed_change_base_minus_full, x.signed_change_ci_low, x.signed_change_ci_high
            elif cid.startswith("S1-JOB"): x = pick(JC, characteristic={"S1-JOB-1": "company_size", "S1-JOB-4": "experience", "S1-JOB-7": "job_education"}[cid]); est, rp = x.coefficient_per_level, x.p
            elif cid.startswith("S1-RECRUIT"): x = pick(RR, metric="viewed_count" if "viewed" in e else "intention_count", contrast=r.profile_contrast); est, lo, hi, rp, hp = x.estimate, x.ci_low, x.ci_high, x.bootstrap_p, x.p_holm_views_or_intention
            elif cid.startswith("S1-b1"): f = b1f.iloc[int(cid.split("-")[-1])]; x = pick(B1, metric=f.metric, contrast=f.contrast); est, lo, hi, rp = x.estimate, x.ci_low, x.ci_high, x.bootstrap_p
            elif cid.startswith("S1-b2"): f = b2f.iloc[int(cid.split("-")[-1])]; x = pick(B2, sample=f["sample"], outcome=f.outcome, measure=f.measure, contrast=f.contrast); est, lo, hi, rp = x.estimate, x.ci_low, x.ci_high, x.bootstrap_p
            elif cid.startswith("S1-selection"): f = sef.iloc[int(cid.split("-")[-1])]; x = pick(SE, sample=f["sample"], outcome=f.outcome, measure=f.measure, contrast=f.contrast); est, lo, hi = x.estimate, x.ci_low, x.ci_high
        except Exception:
            pass
        d = [np.inf if pd.isna(b) and not pd.isna(a) else abs(a - b) for a, b in [(r.estimate, est), (r.ci_low, lo), (r.ci_high, hi), (r.raw_p, rp), (r.holm_p, hp)] if not (pd.isna(a) and pd.isna(b))]
        worst = max(d) if d else np.nan; relw = worst / max(abs(r.estimate), 1) if d else np.nan
        rows.append({"claim_id": cid, "study": r.study, "model": r.model, "condition": r.condition, "profile_contrast": r.profile_contrast, "frozen_estimate": r.estimate,
                     "reproduced_estimate": est, "max_abs_diff": worst, "status": "MATCH" if d and (worst <= 1e-6 or relw <= 1e-9) else ("NOT_REPRODUCED" if pd.isna(est) else "DIFF")})
    mc = pd.DataFrame(rows); mc.to_csv(OUT / "master_comparison.csv", index=False)
    SUMMARY.append({"comparison": "canonical_results_master", "rows": len(mc), "match": int((mc.status == "MATCH").sum()), "diff": int((mc.status == "DIFF").sum()),
                    "not_reproduced": int((mc.status == "NOT_REPRODUCED").sum()), "max_diff": float(mc.max_abs_diff.replace(np.inf, np.nan).max()),
                    "tolerance": "1e-6 abs or 1e-9 relative", "primary": True, "note": "estimate, CI, raw p, Holm p"})


if __name__ == "__main__":
    main()
