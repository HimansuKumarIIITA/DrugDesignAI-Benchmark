# ADMET analysis results

## ADME

The ADME result set contains 114,426 valid molecule rows, 97 targets, and all
12 workflows. `adme/molecule_level_scores.csv.gz` includes the 17 retained
ADMET-AI endpoint predictions used by the analysis, Lipinski descriptors,
domain pass flags, a four-domain score, and the supplied soft-pass result.
There are 100,667 `adme_soft_pass=True` and 13,759 `False` rows.

Endpoint resolution and interpretation are recorded in
`adme/endpoint_resolution.json` and `adme/analysis_metadata.json`. Binary
probabilities use 0.5; continuous distribution/excretion non-extreme bands are
pooled 5th-95th percentiles and are comparative, not clinical cutoffs.

## Toxicity

The toxicity folder contains the 113,888-row molecule burden table, target- and
workflow-level summaries, endpoint harmonization records, quality control,
rank tables, Friedman statistics, and pairwise Wilcoxon results. Predictions
are computational liabilities and must not be described as experimental
outcomes.

The cleaned notebook is
[`scripts/05_admet/toxicity/Combined_12_Tool_ADMETAI_Toxicity.ipynb`](../../scripts/05_admet/toxicity/Combined_12_Tool_ADMETAI_Toxicity.ipynb).
Its machine paths and saved outputs were removed. A from-scratch replay still
requires the external per-workflow toxicity source tables; the final harmonized
public tables are included here.

Main figures are under [`figure/main/05_admet/`](../../figure/main/05_admet/)
and per-workflow ADME figures are under
[`figure/supplementary/05_admet/`](../../figure/supplementary/05_admet/).
