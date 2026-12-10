"""Study 1: recruiter engagement (reaction round 1), submission-normalised attention (B1), responded-job wages (B2),
response rates by wage tier (B3), selection measures, and Figure 3 data.
Inputs: data/study1/s1_recruiter_*.csv. Frozen bootstrap functions and seeds are used unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import data, frozen, out


def reaction1(r1):
    """Same loop as the frozen Phase B recruiter analysis (seed = SEED + running row count + 500; Holm per outcome)."""
    fb = frozen("wage_recruiter_phaseB_core")
    rows = []
    for metric in ["viewed_count", "intention_count"]:
        w = r1.pivot_table(index="block_id", columns="profile", values=metric, aggfunc="first").reset_index()
        for g in fb.GROUPS:                             # coverage rows (they advance the seed counter, as in the frozen code)
            q = r1[r1.profile == g]
            rows.append({"metric": metric, "profile": g, "n_profiles_nonmissing": int(q[metric].notna().sum()), "n_blocks_nonmissing": int(q.loc[q[metric].notna(), "block_id"].nunique())})
        for name in fb.F1:
            v = fb.pairwise_frame(w.set_index("block_id"), name); v = v[np.isfinite(v)]
            if len(v):
                lo, hi, p, _, _, _ = fb.bootstrap_values(v, np.mean, fb.SEED + len(rows) + 500)
                rows.append({"metric": metric, "contrast": name, "N_blocks": len(v), "estimate": v.mean(), "ci_low": lo, "ci_high": hi, "bootstrap_p": p})
    rr = pd.DataFrame(rows)
    for metric in ["viewed_count", "intention_count"]:
        ix = rr.metric.eq(metric) & rr.contrast.notna(); rr.loc[ix, "p_holm_views_or_intention"] = fb.holm(rr.loc[ix, "bootstrap_p"].to_numpy())
    out(rr[rr.contrast.notna()].drop(columns=["profile", "n_profiles_nonmissing", "n_blocks_nonmissing"]), "study1", "recruiter_reaction1")
    out(rr[rr.contrast.isna()][["metric", "profile", "n_profiles_nonmissing", "n_blocks_nonmissing"]], "study1", "recruiter_reaction1_coverage")


def b1(r1):
    m = frozen("recruiter_b1_core")
    pc = r1.assign(viewed_norm_attention=r1.viewed_count / r1.successful_apps_r1, intention_norm_attention=r1.intention_count / r1.successful_apps_r1)
    defs = {"MB-FB": {"MB": 1, "FB": -1}, "MH-MB": {"MH": 1, "MB": -1}, "MT-MB": {"MT": 1, "MB": -1}, "FH-FB": {"FH": 1, "FB": -1}, "FT-FB": {"FT": 1, "FB": -1},
            "H×Gender_AGENTS": {"FH": 1, "FB": -1, "MH": -1, "MB": 1}, "T×Gender_AGENTS": {"FT": 1, "FB": -1, "MT": -1, "MB": 1},
            "MH-FH": {"MH": 1, "FH": -1}, "MT-FT": {"MT": 1, "FT": -1}}   # labels as frozen (female-minus-male interaction direction for B1)
    rows = []
    for metric in ["viewed_norm_attention", "intention_norm_attention"]:
        wide = pc.pivot(index="block_id", columns="profile", values=metric)
        for name, wt in defs.items():
            x = wide[list(wt)].dropna().copy(); x["contrast"] = sum(wt[p] * x[p] for p in wt)
            z = m.bootstrap_contrast(x, "contrast", len(x), seed_key=name + "|" + metric); z.update({"metric": metric, "contrast": name}); rows.append(z)
    out(pd.DataFrame(rows), "study1", "recruiter_b1_normalised_attention")


def b2_b3_selection():
    p = frozen("recruiter_results23_core"); s = frozen("recruiter_selection_core")
    met = data("study1/s1_recruiter_block_metrics.csv").rename(columns={"block_id": "sample_id"})
    b2 = p.contrast_table(met, ["mean_annual_wage", "wage_link_rate", "share_jobs_without_wage", "low_share", "middle_share", "high_share"], "B2")
    out(b2, "study1", "recruiter_b2_contrasts")
    out(b2[(b2["sample"] == "primary") & (b2.measure == "mean_annual_wage") & b2.contrast.isin(["MB-FB", "MH-FH", "MT-FT"])], "study1", "fig3_wage_gap_source_data")
    ps = met.groupby(["outcome", "profile"], as_index=False).agg(
        block_n=("sample_id", "count"), blocks_no_positive=("n_positive_jobs", lambda x: int(x.fillna(1).eq(0).sum())),
        mean_n_applied_jobs=("n_applied_jobs", "mean"), mean_n_positive_jobs=("n_positive_jobs", "mean"), mean_annual_wage=("mean_annual_wage", "mean"),
        wage_link_rate=("wage_link_rate", "mean"), share_jobs_without_wage=("share_jobs_without_wage", "mean"), low_share=("low_share", "mean"),
        middle_share=("middle_share", "mean"), high_share=("high_share", "mean"), tier_link_rate=("tier_link_rate", "mean"))
    out(ps, "study1", "recruiter_b2_profile_summary")                                    # SI Table E2
    rc = data("study1/s1_recruiter_reconciliation_cells.csv").rename(columns={"block_id": "sample_id"})
    rr = data("study1/s1_recruiter_response_rates.csv").rename(columns={"block_id": "sample_id"})
    rows = []
    for lab in ["primary", "exclude_reconciliation_failures"]:
        for outc in ["viewed", "intention"]:
            q = rr[rr.outcome.eq(outc)].copy()
            if lab != "primary":
                bad = set(map(tuple, rc[(rc.outcome == outc) & (rc.absolute_discrepancy > 0)][["sample_id", "profile"]].to_numpy()))
                q = q[~q.apply(lambda r: (r.sample_id, r.profile) in bad, axis=1)]
            for tier in ["all", "low", "middle", "high"]:
                wd = q[q.tier.eq(tier)].pivot(index="sample_id", columns="profile", values="response_rate")
                for name, wt in p.CONTRASTS.items():
                    z = wd[list(wt)].dropna(); vals = sum(wt[k] * z[k] for k in wt).to_numpy(float)
                    o = p.bootstrap(vals, f"B3|{lab}|{outc}|{tier}|{name}"); o.update({"sample": lab, "outcome": outc, "tier": tier, "contrast": name}); rows.append(o)
    out(pd.DataFrame(rows), "study1", "recruiter_b3_response_rates")
    bad_blocks = set(rc.loc[rc.absolute_discrepancy.gt(0), "sample_id"])
    app = met[met.outcome.eq("applied")][["sample_id", "profile", "mean_annual_wage", "low_share", "middle_share", "high_share"]].rename(columns=lambda c: c if c in ("sample_id", "profile") else c + "_app")
    parts = []
    for outc in ["viewed", "intention"]:
        q = app.merge(met[met.outcome.eq(outc)][["sample_id", "profile", "mean_annual_wage", "low_share", "middle_share", "high_share"]], on=["sample_id", "profile"], how="outer")
        q["outcome"] = outc
        for m in ["wage", "low", "middle", "high"]:
            q[f"S_{m}"] = q["mean_annual_wage" if m == "wage" else f"{m}_share"] - q["mean_annual_wage_app" if m == "wage" else f"{m}_share_app"]
        q["bad"] = q.sample_id.isin(bad_blocks); parts.append(q)
    sel = pd.concat(parts, ignore_index=True); rows = []
    for lab, d in [("primary", sel), ("exclude_reconciliation_failures", sel[~sel.bad])]:
        for outc in ["viewed", "intention"]:
            q = d[d.outcome.eq(outc)]
            for measure in ["S_wage", "S_low", "S_middle", "S_high"]:
                wd = q.pivot(index="sample_id", columns="profile", values=measure)
                for name, wt in s.CONTRASTS.items():
                    z = wd[list(wt)].dropna(); vals = sum(wt[k] * z[k] for k in wt).to_numpy(float)
                    o = s.bootstrap(vals, f"S|{lab}|{outc}|{measure}|{name}"); o.update({"sample": lab, "outcome": outc, "measure": measure, "contrast": name}); rows.append(o)
    out(pd.DataFrame(rows), "study1", "recruiter_selection")


def main():
    r1 = data("study1/s1_recruiter_reaction1_profile.csv")
    reaction1(r1); b1(r1); b2_b3_selection()


if __name__ == "__main__":
    main()
