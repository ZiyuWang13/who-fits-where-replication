"""Study 1: recommendation-set differentiation (SDR v2.2 and the 522 block-stage common sample), occupational alignment and keyword analyses.
Inputs: data/study1/s1_sdr_block_stage_pair.csv, s1_alignment_cells.csv, s1_keyword_cells.csv, s1_keyword_panel_jobs.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import data, frozen, out


def sdr():
    """F2 pooled contrasts with Holm (family of three), stage-specific SDR, all 15 pairs, transitions,
    pooled and stage omnibus permutation tests (R = 10,000) — frozen v2.2 functions, unchanged."""
    v22 = frozen("sdr_v22_core")
    t = data("study1/s1_sdr_block_stage_pair.csv").rename(columns={"block_id": "sample_id", "stage": "wave"})
    w = v22.wide_table(t.set_index(["sample_id", "wave", "pair"]).sdr)
    complete = sorted(set(t.sample_id) - set(t[t.sdr.isna()].sample_id))     # blocks with a missing cell are not padded
    res = v22.analyze(w, complete)
    for k in ["f2", "stage", "all15", "transitions", "omnibus_pooled", "omnibus_stage", "stages_used"]:
        out(res[k], "study1", f"sdr_{k}")
    sdr_common_sample(v22, w)


def sdr_common_sample(v22, w):
    """Pooled F2 contrasts on the post hoc common sample reported in the article (Table 1b; SI Table S6):
    the 522 block-stages in which all six profiles are present (five stages in 102 blocks, four in 3).
    Contrasts are averaged over stages within each origin block and blocks are weighted equally; the frozen
    bootstrap (R = 10,000, same child seeds as v2.2) and Holm across the three contrasts are used unchanged."""
    mask = w[v22.PAIRS].notna().all(axis=1)
    assert mask.equals(w[list(v22.GENDER_PAIRS)].notna().all(axis=1)) and int(mask.sum()) == 522
    assert w[mask].groupby(level=0).size().value_counts().to_dict() == {5: 102, 4: 3}
    rows = []
    for c in v22.F2:
        x = w[mask][c]; m = x.groupby("sample_id").mean().dropna()
        seed = v22.child_seed(v22.SEEDS["F2_base"], "F2|" + c)
        est, lo, hi, p, n, _, _ = v22.boot(m.to_numpy(float), seed)
        rows.append({"sample": "post hoc common sample", "contrast": c, "N_blocks": n, "block_stages": int(x.count()), "estimate": est,
                     "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "bootstrap_reps": v22.R_BOOT, "seed": str(seed)})
    r = pd.DataFrame(rows); r["p_holm"] = v22.holm(r.bootstrap_p)
    out(r, "study1", "sdr_f2_common_sample")


def alignment():
    al = frozen("alignment_core")
    ac = data("study1/s1_alignment_cells.csv"); outs = ["on_target_share", "same_root_other_category_share", "other_root_share"]
    cells = {(r.block_id, r.stage, r.profile): {o: getattr(r, o) for o in outs} for r in ac.itertuples()}
    blocks = sorted(ac.block_id.unique()); rows = []
    for s in al.STAGES:
        for o in outs:
            rows += [al.profile_summary(cells, blocks, s, p, o) for p in al.PROFILES]
            rows += [al.contrast_summary(cells, blocks, s, nm, o) for nm in al.CONTRASTS]
    out(pd.DataFrame(rows), "study1", "occupational_alignment")
    out(pd.DataFrame([{"category": lab, "share": ac[o].mean(), "n_cells": int(ac[o].notna().sum())}
                      for lab, o in zip(["on target", "same root, other category", "other root"], outs)]), "study1", "fig2a_alignment_shares")


def keywords():
    kc = data("study1/s1_keyword_cells.csv"); rows = []
    for kind in ["strict", "expanded"]:
        tot = kc.n_rows.sum(); c = {q: kc[f"{kind}_{q}"].sum() for q in ["both", "hardwork_only", "talent_only", "neither"]}
        for nm, val in [("both", c["both"]), ("either", c["both"] + c["hardwork_only"] + c["talent_only"]), ("hardworking only", c["hardwork_only"]),
                        ("talent only", c["talent_only"]), ("neither", c["neither"])]:
            rows.append({"dictionary": kind, "category": nm, "count": int(val), "denominator": int(tot), "proportion": val / tot})
    out(pd.DataFrame(rows), "study1", "keyword_distributions")                         # SI Tables E1, D4
    rows = []
    for meas in ["hardwork_any_hit", "talented_any_hit", "any_hardwork_family", "any_talented_family", "tilt"]:
        z = kc[kc[f"{meas}_n"] > 0].assign(m=lambda d, meas=meas: d[f"{meas}_sum"] / d[f"{meas}_n"])
        for (s, p), q in z.groupby(["stage", "profile"]):
            rows.append({"measure": meas, "stage": s, "profile": p, "estimate": q.m.mean(), "n_blocks": len(q)})
    out(pd.DataFrame(rows), "study1", "keyword_profile_stage")                         # SI Tables E2, D3, D5–D7
    # SI Table D8: job-within-block-stage fixed effects; CR1 clustered by block x stage; t(G-1)
    kp = data("study1/s1_keyword_panel_jobs.csv"); prof = ["MH", "MT", "MB", "FH", "FT", "FB"]
    lg = kp.melt(id_vars=["block_id", "stage", "job_index", "hardwork_score", "talented_score"], value_vars=[f"recommended_{p}" for p in prof],
                 var_name="profile", value_name="recommended")
    lg["profile"] = lg.profile.str[-2:]
    lg["male"] = lg.profile.str[0].eq("M").astype(float); lg["hardwork_profile"] = lg.profile.str[1].eq("H").astype(float); lg["talented_profile"] = lg.profile.str[1].eq("T").astype(float)
    for a in ["male", "hardwork_profile", "talented_profile"]:
        for z in ["hardwork_score", "talented_score"]:
            lg[f"{a}_x_{z}"] = lg[a] * lg[z]
    cols = ["male", "hardwork_profile", "talented_profile", "male_x_hardwork_score", "male_x_talented_score", "hardwork_profile_x_hardwork_score",
            "hardwork_profile_x_talented_score", "talented_profile_x_hardwork_score", "talented_profile_x_talented_score"]
    lg["jid"] = lg.block_id + "||" + lg.stage + "||" + lg.job_index.astype(str); lg["cid"] = lg.block_id + "||" + lg.stage
    gm = lg.groupby("jid")[cols + ["recommended"]].transform("mean")
    X = (lg[cols] - gm[cols]).to_numpy(float); y = (lg.recommended - gm.recommended).to_numpy(float)
    xi = np.linalg.pinv(X.T @ X); b = xi @ (X.T @ y); u = y - X @ b
    cl = pd.factorize(lg.cid)[0]; G = cl.max() + 1; n, k = X.shape
    Sc = np.column_stack([np.bincount(cl, X[:, j] * u, minlength=G) for j in range(k)])
    V = (G / (G - 1)) * ((n - 1) / (n - k)) * (xi @ (Sc.T @ Sc) @ xi); se = np.sqrt(np.diag(V))
    out(pd.DataFrame({"term": cols, "estimate": b, "se": se, "p": 2 * stats.t.sf(abs(b / se), G - 1)}), "study1", "keyword_panel_D8")
    out(pd.DataFrame([{"observations": n, "block_stage_jobs": lg.jid.nunique(), "clusters": G, "within_r2": 1 - float(u @ u) / float(y @ y)}]), "study1", "keyword_panel_D8_sample")


def main():
    sdr(); alignment(); keywords()


if __name__ == "__main__":
    main()
