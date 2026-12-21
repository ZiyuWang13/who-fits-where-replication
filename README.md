# Replication package: aggregated analytical data and code

This repository contains:
- the public **aggregated analytical datasets (T1)** for Study 1 (recommendation audit on an online recruitment platform) and Study 2 (controlled LLM experiment);
- the code that reproduces, from these datasets, the main-text results and every Supplementary Information analysis listed as reproducible in `docs/analysis_availability.csv`.

All inference resamples the **105 matched origin blocks**. Every reported estimate, bootstrap confidence interval, permutation or sign-flip p-value and Holm adjustment can therefore be recomputed exactly from block- or cell-level aggregates. No job-level record, job-advertisement text, company, URL, résumé, profile identity, recruiter identity or LLM prompt/response is included.

**What this package does not do.** It cannot rebuild the analytical variables from source material. The data-collection pipeline, the model queries and the construction of derived variables require restricted records that are not released (see "Reproducibility limits").

## Repository structure

```
README.md                         this file
LICENSE                           code licence (MIT)
CITATION.cff                      citation metadata
data/LICENSE-DATA.md              data licence (CC BY 4.0)
requirements.txt                  pinned Python dependencies
data/
  data_dictionary.csv             every variable: definition, unit, type, range, missing count, primary key, script that uses it
  MANIFEST.sha256                 SHA-256 of every data file
  study1/                         13 T1 tables (Study 1)
  study2/                         6 T1 tables (Study 2)
code/
  common.py                       paths (relative to the repository), helpers, cell-level OLS with CR1 standard errors
  study1_wage_and_accounting.py   F1 wage contrasts (Table 2), incl. the two exploratory direct gender gaps; destination-category accounting; expected destination pay; job characteristics
  study1_sdr_alignment_keywords.py  recommendation-set differentiation (SDR v2.2 and the 522 block-stage common sample of Table 1b); occupational alignment; keyword analyses (incl. SI Table S24)
  study1_recruiter.py             recruiter engagement (reaction 1), normalised attention, responded-job wages, response rates, selection
  study2_llm.py                   Study 2 P1–P4, G00–G11, run-level, cross-model, wage accounting, Stage 1, self-description, noise floors
  figures/plot_fig2.py            Figure 1 of the article (draft numbering: Figure 2)
  figures/plot_fig3.py            Figure 2 of the article, with 95% CIs (draft numbering: Figure 3)
  figures/plot_fig4_fig5.py       Study 2 summary figures (draft Figures 4 and 5; not in the current manuscript)
  frozen_functions/               functions copied verbatim from the frozen analysis scripts (bootstrap, permutation, Holm, estimators)
  run_all.py                      runs every analysis, then the figures
  verify_against_reference.py     compares results/ with reference/ and writes results/verification/
  run_isolated_check.py           optional: runs everything with file and network access confined to this repository
reference/                        frozen aggregate results (the values reported in the paper) used for verification
docs/
  analysis_availability.csv       every analysis: reproducible from T1 or requires restricted data, script, verification result
  availability_statements.md      Data Availability and Code Availability statements
  release_notes.md                release decisions, documented disclosure risks, security scan scope
results/                          created by run_all.py (not version-controlled)
```

## Datasets (all T1, aggregated)

| File | Unit (primary key) | Used for |
|---|---|---|
| `study1/s1_blocks.csv` | origin block | batch and anonymised origin-occupation code per block |
| `study1/s1_wage_cells.csv` | block × occupation × stage × profile | F1 advertised-wage regression (62,249 wage rows after the min-3 cell filter) |
| `study1/s1_wage_cells_by_destination.csv` | block × stage × profile × destination category | destination-category accounting, expected destination pay, Fig. 1b–c, SI Tables S15–S16 (61,777 rows) |
| `study1/s1_job_characteristic_cells.csv` | block × occupation × stage × profile × characteristic level | job-characteristic coefficients and SI Tables S9–S14 |
| `study1/s1_sdr_block_stage_pair.csv` | block × stage × profile pair | SDR v2.2 and common sample, Table 1, SI Tables S5–S6, omnibus tests |
| `study1/s1_alignment_cells.csv` | block × stage × profile | occupational alignment, Fig. 1a |
| `study1/s1_keyword_cells.csv` | block × stage × profile | SI keyword Tables S17–S23 (64,909-row layer) |
| `study1/s1_keyword_panel_jobs.csv` | block × stage × job (job index valid only within block × stage) | SI Table S24 |
| `study1/s1_recruiter_*.csv` | block × profile (× outcome, tier) | recruiter engagement, normalised attention, responded-job wages, response rates, selection, Fig. 2, SI Tables S26–S27 |
| `study1/s1_table_A1_descriptives.csv` | broad occupation group | SI Table S1 (published aggregate) |
| `study2/s2_selected_wage_block.csv` | model × run × block × condition × profile | P1–P4, G00–G11, self-description contrasts (SI Tables S31–S32, S34–S35) |
| `study2/s2_wage_accounting_block.csv` | model × run × block × condition × profile | wage accounting (SI Table S33) |
| `study2/s2_stage1_*.csv` | model × run × block × profile/request | Stage 1 expected pay, replacement, gender-pair set difference, occupation lists, noise floors |

**Identifiers.** All identifiers are anonymous research codes:
- Study 1 blocks: B001–B105; Study 2 blocks: S2B001–S2B105. The codes of the two studies are not linked to each other.
- Origin occupations: OCC001–OCC104 (one code is shared by two blocks).
- Destination categories: DC001–DC222.
- Study 2 occupations: the study's own list codes O001–O240.

The codes are assigned in the sorted order of the original keys. This is what lets the frozen bootstrap and permutation draws reproduce exactly. `block_order` in `s1_wage_cells_by_destination.csv` records the order in which the frozen destination-accounting bootstrap visited blocks.

**Wages.**
- Annual advertised wage = midpoint of the advertised monthly salary range × number of salary months (12 when no bonus months are stated).
- Missing wages are not imputed.
- Values are kept at full precision, including cells that contain a single job advertisement.

**Profiles.** MB, MH, MT, FB, FH, FT: male/female × baseline/hardworking/talented self-description. The frozen functions also use the original Chinese labels for these six profiles internally; they appear in code only.

## Requirements

- Python 3.14.0, with the packages pinned in `requirements.txt` (numpy 2.4.1, pandas 2.3.3, scipy 1.17.1, matplotlib 3.10.8). Other versions will usually give the same results to floating-point precision, but exact equality was verified only with these versions.
- About 1 GB of memory and 2–10 minutes of run time on a laptop. The 10,000-permutation SDR tests dominate the run time.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python code/run_all.py
```

```bash
python code/verify_against_reference.py
```

The second script exits with code 0 only if every primary comparison matches.

```bash
python code/run_isolated_check.py
```

This last command is optional. It runs both scripts above while blocking file access outside the repository and all network access.

**Execution order.**
1. `study1_wage_and_accounting.py`
2. `study1_sdr_alignment_keywords.py`
3. `study1_recruiter.py`
4. `study2_llm.py`
5. `figures/plot_fig2.py`
6. `figures/plot_fig3.py`
7. `figures/plot_fig4_fig5.py`

`run_all.py` runs them in this order. Each analysis script can also be run on its own; the figure scripts need the study outputs first.

**Expected outputs.**
- `results/study1/*.csv` and `results/study2/*.csv`: estimates, confidence intervals, p-values and Holm-adjusted p-values for every analysis.
- `results/figures/`: article Figures 1–2 and the Study 2 summary figures, saved under their draft names `fig2`–`fig5` (PDF; also SVG for draft Figures 3–5; PNG), and the Study 2 figure source data.
- `results/verification/`: the comparison summary, one file per comparison, and `master_comparison.csv`.

## Update of 2026-12-21

This update aligns the package with the submitted manuscript. No data file changed.

- **Table 1b / SI Table S6.** The pooled SDR contrasts are now reported on a post hoc common sample: the 522 block-stages in which all six profiles are present (five stages in 102 blocks, four in the other three), averaged over stages within each block, with blocks weighted equally. `study1_sdr_alignment_keywords.py` writes `results/study1/sdr_f2_common_sample.csv` (H×Gender 0.0402, 95% CI 0.0100 to 0.0719, Holm p = 0.0330; T×Gender 0.0269, −0.0078 to 0.0625, Holm p = 0.2668; HvsT 0.0134, Holm p = 0.4936). The earlier v2.2 estimates, which use every available stage per contrast (523 block-stages for H×Gender and T×Gender), are still produced (`sdr_f2.csv`) and are reported as a sensitivity result in the note to SI Table S6.
- **Table 2 / SI Table S8.** The two exploratory male–female gaps within hardworking (MH–FH) and talented (MT–FT) profiles are now produced from the same model as the F1 contrasts (`results/study1/f1_direct_gender_gaps.csv`). Their Holm-adjusted p-values are computed within these two contrasts only, so the seven-contrast F1 family is unchanged.
- **Numbering.** `docs/analysis_availability.csv` and this README now use the figure and table numbers of the submitted manuscript and Supplementary Information. Script and output file names keep their draft numbering: `plot_fig2.py` draws article Figure 1 and `plot_fig3.py` draws article Figure 2.
- **Statements.** `docs/availability_statements.md` now gives the repository URL.

## Verification (release candidate 2026-12-10; re-run 2026-12-21)

The scripts were run in isolation: zero file accesses outside the repository and no network access. The outputs were compared with the frozen results in `reference/`.

| Comparison | Result |
|---|---|
| Frozen canonical results master (estimate, CI, raw p, Holm p) | 359 / 359 match |
| Study 2 P1–P4 / G00–G11, run-level, cross-model, accounting, Stage 1, self-description, noise floors | 555 / 555 match (reference stored with 9 decimals) |
| Study 1 F1 (incl. sensitivity and batch split), SDR v2.2 (incl. Holm and permutation tests), destination accounting, expected pay, job characteristics, alignment, keywords, recruiter analyses | all match |
| Added 2026-12-21: Table 2 exploratory direct gender gaps (MH–FH, MT–FT, Holm within the two) | 2 / 2 match |
| Added 2026-12-21: SDR common-sample contrasts, Table 1b (522 block-stages, Holm) | 3 / 3 match |
| Figure data: article Fig. 1a–c (draft Fig. 2a–c, Tables 5–6), article Fig. 2 (draft Fig. 3), Study 2 summary figures (draft Figs 4–5) | all match (draft Table 5 reference rounded to 2 decimals) |
| Exploratory B2 bootstrap tail p-values (not reported in the paper) | 112 / 126 identical; 14 differ by ≤ 0.0064 |

The 14 differing p-values are tie-sensitive: many block contrasts are exactly zero, so some bootstrap means fall exactly on zero, where floating-point rounding decides which tail they are counted in. Estimates and CIs for these rows are identical.

The largest differences elsewhere are floating-point (≤ 3.5 × 10⁻⁹ for coefficients in RMB). `docs/analysis_availability.csv` lists every analysis with its result.

## Reproducibility limits

The following are **not** reproducible from this package. They require restricted data, which are described in the Data Availability statement:
- Study 2 Top-10 cross-run agreement and Stage 2 rank alignment (request-level selections and pool composition);
- same-vacancy recruiter comparisons (SI Table S25);
- Study 2 first-pass-only and formatting-rate analyses;
- model-specific sensitivity checks (Qwen split-sample and manual-correction exclusion; GPT pool replacement);
- the qualified-match share;
- constructing any analytical variable from source material.

SI Table S1 is included as published.

The released code starts from the aggregated analytical data. It does not contain:
- the data-collection procedures on the recruitment platform;
- the LLM querying code;
- the classification and keyword pipelines.

**The equivalence of the cell-level computations with the original row-level analyses has been verified numerically, not assumed.** The OLS/CR1 regressions use cell sufficient statistics, which is exact because every regressor is constant within a cell (see `code/common.py`).

## Provenance

- `code/frozen_functions/` holds functions copied verbatim from the frozen analysis scripts. The header of each file gives the SHA-256 of its source script.
- The study scripts call these functions unchanged. Only data loading was rewritten, so that the scripts read the public tables instead of internal files.
- `figures/plot_fig4_fig5.py` is the frozen figure script with paths changed. One check was dropped: an archive gate flag that cannot be re-run from public data.
- `figures/plot_fig2.py` contains the plotting block of the frozen Figure 2 build script, copied verbatim. Only its data loading was replaced: the original re-derived the inputs from restricted files, while this version reads the verified public results. The numbers it plots are verified in `results/verification/` (`fig2a`, `fig2b_table5`, `fig2c_table6`).
- `reference/` contains frozen values copied without recomputation. Only identifiers were recoded, and columns holding internal paths or drafting notes were dropped (`reference/REFERENCE_MANIFEST.json`).

## Licence, citation and contact

- **Code:** MIT licence (`LICENSE`), copyright (c) 2026 Ziyu Wang.
- **Data:** CC BY 4.0 (`data/LICENSE-DATA.md`).
- **Citation:** please cite the associated article and this repository (`CITATION.cff`). A DOI-archived version will be added later.
- **Restricted-data access enquiries:** Ziyu Wang (ziyu.wang.6@warwick.ac.uk). Enquiries receive a response within seven calendar days; this is a response target, not a guarantee of access. Any access is subject to data-provider permissions and approval; see `docs/availability_statements.md`.
