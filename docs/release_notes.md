# Release notes and disclosure record

## Scope

Only the T1 aggregated analytical datasets and the analysis code are public. Request-level LLM data (T2), record-level platform data (T3) and account or identity material (T4) are not released.

## Update (2026-12-21)

- Added the post hoc common-sample SDR contrasts reported in Table 1b and SI Table S6, and the two exploratory direct gender gaps reported in Table 2 and SI Table S8, with their frozen reference values and verification.
- Updated figure and table references to the numbering of the submitted manuscript; filled in the repository URL in the availability statements.
- No data file changed; the disclosure decisions below are unchanged.

## Decisions (confirmed by the researcher, 2026-12-10)

- Data-sharing permissions for the T1 datasets were reviewed and confirmed by the researcher.
- Exact advertised wages are kept, including cells that contain a single job advertisement. The disclosure risks below were reviewed and accepted.
- Licences: code MIT; data CC BY 4.0; copyright holder Ziyu Wang.
- The platform is not named in the article; its identity is disclosed to the editors.

## Documented disclosure risks (accepted)

- **Single-job cells.** 10,256 cells in `s1_wage_cells_by_destination.csv` and 7,733 in `s1_job_characteristic_cells.csv` contain one job advertisement. They reveal that advertisement's exact annual wage, category code, block, stage and profile.
- **Cross-file linkage.** 20 such records can be combined across the two files into wage + category + three job-characteristic levels.
- **Nature of the risk.** These are attributes of job advertisements, not of people. The category labels are not released.
- **Identifiers.** The identifiers are order-preserving research codes. Anyone holding the ordered lists of origin occupations or category labels could recover the mapping. These lists and the mapping keys are not released.

## Security scan (see the final release report)

The scan covered the files and the Git history. It checked for:
- personal or absolute paths;
- names, phone numbers, e-mail addresses (other than the access contact given in the statements), URLs (other than licence links) and companies;
- job text, credentials, API keys and tokens, and URL-derived hashes;
- restricted data, T2 files and ID mappings.

The only 64-character hexadecimal strings are the SHA-256 checksums of the frozen source scripts (headers in `code/frozen_functions/`) and of the released files.

## Analyses not reproducible from the public release

The analyses marked RESTRICTED in `docs/analysis_availability.csv`:
- Study 2 Top-10 cross-run agreement and rank alignment;
- same-vacancy recruiter comparisons;
- first-pass and formatting-rate analyses;
- model-specific sensitivity checks;
- qualified-match share;
- construction of variables from source records.
