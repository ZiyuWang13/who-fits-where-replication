# Data Availability and Code Availability statements

Repository: https://github.com/ZiyuWang13/who-fits-where-replication. An archived version with a DOI will be added after review; until then cite the GitHub repository and commit.

## Data availability

The aggregated analytical datasets supporting the findings of this study are publicly available at https://github.com/ZiyuWang13/who-fits-where-replication under a CC BY 4.0 licence. They consist of origin-block-, cell- and profile-level aggregates for both studies:
- Study 1: advertised-wage sufficient statistics by origin block, observation stage and profile, including by destination occupation category and job-characteristic level; recommendation-set difference rates; occupational-alignment shares; keyword counts; recruiter-engagement counts and metrics.
- Study 2: per-request mean wages of selected vacancies, wage-accounting components, Stage 1 occupation selections and derived measures for the four language models.

Identifiers are anonymous research codes. These datasets are sufficient to reproduce all main-text results and the Supplementary Information analyses identified as publicly reproducible in the repository documentation.

The study used recommendation and job-advertisement data from a third-party online recruitment platform, which is not named in the article; its identity has been disclosed to the editors. The record-level data are not publicly available. These comprise:
- job advertisements and their text;
- recommendation lists and job identifiers;
- application and recruiter-response records;
- the fictitious profiles and their account information;
- request-level selections and pool composition from the language-model experiment;
- the populated prompts and raw responses of the language models.

They contain third-party content and identifiers. Enquiries about access to these restricted data can be sent to Ziyu Wang (ziyu.wang.6@warwick.ac.uk). Enquiries will receive a response within seven calendar days. Any access is subject to the applicable data-provider permissions, ethical approval and institutional requirements, and cannot be guaranteed.

## Code availability

The code that reproduces the reported analyses from the public aggregated datasets is available at https://github.com/ZiyuWang13/who-fits-where-replication under the MIT licence. It covers:
- the estimators and the bootstrap, permutation and sign-flip procedures;
- the Holm adjustments;
- the scripts that produce Figures 1 and 2 and the main-text and Supplementary tables listed in the repository documentation.

A verification script compares every output with the frozen results reported in the article.

The code starts from the aggregated analytical datasets. It does not include, and the public release cannot reproduce:
- data collection on the recruitment platform;
- the queries to the language-model APIs;
- the construction of analytical variables from source records (wage parsing, occupation classification, keyword coding, recruiter-response linkage, and Stage 2 pool construction).

The analyses that require restricted data are listed in the repository documentation (`docs/analysis_availability.csv`).
