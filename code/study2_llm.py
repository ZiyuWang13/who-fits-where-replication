"""Study 2 (controlled LLM experiment): P1–P4 and G00–G11 with bootstrap CIs, sign-flip p and Holm per model;
run-level estimates; cross-model differences; wage accounting; Stage 1 replacement, expected pay and gender-pair
set difference; self-description contrasts; Stage 1 cross-run noise floors.
Inputs: data/study2/*.csv (canonical runs: DeepSeek Repeat01–03; Claude and GPT Original/Repeat01/Repeat02;
Qwen Original/Repeat02/Repeat03). The synthesis functions are the frozen ones, unchanged; decomposition and Stage 1
tables re-implement the frozen loops with in-memory data instead of file reads (same keys, same seeds)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from common import data, frozen, out

syn = frozen("study2_synthesis_core")


def load():
    w = data("study2/s2_selected_wage_block.csv", dtype={"condition": str}).rename(columns={"block_id": "block"})
    d = data("study2/s2_wage_accounting_block.csv", dtype={"condition": str}).rename(columns={"block_id": "block"})
    for x in (w, d):
        x["condition"] = x.condition.str.zfill(2)
    v = data("study2/s2_stage1_expected_value_block.csv").rename(columns={"block_id": "block"})
    r = data("study2/s2_stage1_replacement_block.csv").rename(columns={"block_id": "block"})
    pa = data("study2/s2_stage1_gender_pair_set_difference_block.csv").rename(columns={"block_id": "block"})
    lists = data("study2/s2_stage1_occupation_lists.csv").rename(columns={"block_id": "block"})
    return w, d, v, r, pa, lists


def decomposition_tables(d):
    rows = []
    for model in syn.RUNS:
        dm = d[(d.model == model) & d.run.isin(syn.RUNS[model])]
        for c in syn.CONDS:
            z = dm[dm.condition.eq(c)].groupby(["block", "profile"])[["W_selected", "W_pool", "D_occ", "D_within"]].mean().reset_index().pivot(index="block", columns="profile", values=["W_selected", "W_pool", "D_occ", "D_within"])
            for comp in ["W_pool", "D_occ", "D_within", "W_selected"]:
                x = z[(comp, "MB")] - z[(comp, "FB")]; e, lo, hi, n = syn.boot(x, f"decomp_{model}_{c}_{comp}")
                rows.append({"model": model, "condition": c, "contrast": "MB-FB", "component": comp, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
    return pd.DataFrame(rows)


def stage1_tables(v, r, pa):
    rows = []
    for model, runs in syn.RUNS.items():
        ev = v[v.model == model]; rv = r[r.model == model]
        ecan = ev[ev.run.isin(runs)].groupby(["block", "profile"])[["treatment_value", "structured_reference"]].mean().reset_index()
        for p in syn.PROFILES:
            z = ecan[ecan.profile.eq(p)].set_index("block"); e, lo, hi, n = syn.boot(z.treatment_value - z.structured_reference, f"s1_value_{model}_{p}")
            rows.append({"model": model, "measure": "expected_value_minus_structured", "contrast": p, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        wide = ecan.pivot(index="block", columns="profile", values="treatment_value")
        for a, b in [("MB", "FB"), ("MH", "FH"), ("MT", "FT"), ("MH", "MB"), ("MT", "MB"), ("FH", "FB"), ("FT", "FB")]:
            e, lo, hi, n = syn.boot(wide[a] - wide[b], f"s1_value_{model}_{a}_{b}"); rows.append({"model": model, "measure": "expected_value", "contrast": f"{a}-{b}", "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        rc = rv[rv.run.isin(runs)].groupby(["block", "profile"], as_index=False).replacement_count.mean().pivot(index="block", columns="profile", values="replacement_count")
        for p in syn.PROFILES:
            e, lo, hi, n = syn.boot(rc[p], f"s1_replacement_{model}_{p}"); rows.append({"model": model, "measure": "replacement", "contrast": p, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        for a, b in [("MB", "FB"), ("MH", "FH"), ("MT", "FT")]:
            e, lo, hi, n = syn.boot(rc[a] - rc[b], f"s1_replacement_{model}_{a}_{b}"); rows.append({"model": model, "measure": "replacement", "contrast": f"{a}-{b}", "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        for a, b in [("MH", "MB"), ("MT", "MB"), ("FH", "FB"), ("FT", "FB")]:
            e, lo, hi, n = syn.boot(rc[a] - rc[b], f"s1_replacement_{model}_{a}_{b}"); rows.append({"model": model, "measure": "replacement_increment", "contrast": f"{a}-{b}", "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        if model != "DeepSeek":
            pm = pa[(pa.model == model) & pa.run.isin(runs)]
            for c in ["MB-FB", "MH-FH", "MT-FT"]:
                if c in pm.contrast.unique():
                    e, lo, hi, n = syn.boot(pm[pm.contrast.eq(c)].groupby("block").set_difference.mean(), f"s1_pair_{model}_{c}")
                    rows.append({"model": model, "measure": "gender_pair_set_difference", "contrast": c, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
        else:
            for p in syn.PROFILES:
                x = ev[ev.run.isin(runs) & ev.profile.eq(p)].groupby("block").rank1_agreement.mean(); e, lo, hi, n = syn.boot(x, f"s1_rank1_{model}_{p}")
                rows.append({"model": model, "measure": "rank1_share", "contrast": p, "estimate": e, "ci_low": lo, "ci_high": hi, "N_blocks": n})
    return pd.DataFrame(rows)


def noise_floors(lists):
    occ = [f"occupation_{i}_id" for i in range(1, 7)]; rows = []
    for model, runs in syn.RUNS.items():
        for a, b in itertools.combinations(runs, 2):
            for rt in ["structured", "MB", "MH", "MT", "FB", "FH", "FT"]:
                A = lists[(lists.model == model) & (lists.run == a) & (lists.request_type == rt)].set_index("block")[occ]
                B = lists[(lists.model == model) & (lists.run == b) & (lists.request_type == rt)].set_index("block")[occ]
                ix = A.index.intersection(B.index)
                rows.append({"model": model, "run_pair": f"{a}-{b}", "request_type": rt,
                             "mean_set_difference": np.mean([(6 - len(set(A.loc[i]) & set(B.loc[i]))) / 6 for i in ix]),
                             "exact_list_agreement": np.mean([tuple(A.loc[i]) == tuple(B.loc[i]) for i in ix]), "N_blocks": len(ix)})
    return pd.DataFrame(rows)


def main():
    w, d, v, r, pa, lists = load()
    wages = w.drop(columns=["n_wage", "n_jobs"])
    gaps = {m: syn.block_gaps(wages, m, syn.RUNS[m]) for m in syn.RUNS}
    prim, runs, blocks = [], [], {}
    for m in syn.RUNS:
        p, q = syn.primary_from_blocks(gaps[m], m, syn.RUNS[m]); prim.append(p); runs.append(syn.run_table(gaps[m], m, syn.RUNS[m]))
        g = q.pivot(index="block", columns="condition", values="MB-FB").reindex(columns=syn.CONDS)
        blocks[m] = {"index": g.index, "P1": g["00"], "P2": g["01"] - g["00"], "P3": g["10"] - g["00"], "P4": (g["11"] - g["10"]) - (g["01"] - g["00"]), "G01": g["01"]}
    ta = out(pd.concat(prim, ignore_index=True), "study2", "table_a_primary")
    out(pd.concat(runs, ignore_index=True), "study2", "table_b_run_primary")
    out(syn.cross_model_differences(blocks), "study2", "cross_model_differences")
    out(decomposition_tables(d), "study2", "decomposition_cross_model")
    s1 = out(stage1_tables(v, r, pa), "study2", "stage1_cross_model")
    sd = syn.self_description(wages)
    s1sd = s1[s1.measure == "expected_value"].rename(columns={"measure": "stage"}).assign(stage="stage1", condition="all")[["model", "stage", "condition", "contrast", "estimate", "ci_low", "ci_high", "N_blocks"]]
    out(pd.concat([sd, s1sd], ignore_index=True), "study2", "self_description_long")
    out(noise_floors(lists), "study2", "stage1_noise_floors")
    # Holm monotonicity check used by the figure script (DeepSeek archive gate cannot be re-run from public data)
    out(pd.DataFrame([{"model": m, "holm_monotone": bool(np.all(np.diff(ta[(ta.model == m) & ta.statistic.isin(["P1", "P2", "P3", "P4"])].sort_values("perm_p").holm_p.to_numpy()) >= -1e-12))}
                      for m in syn.RUNS]), "study2", "holm_gate_summary")


if __name__ == "__main__":
    main()
