# Docking and multi-objective analysis results

This directory contains the retained final analysis tables for the 65-target,
12-workflow complete-case docking cohort.

The molecule-level Pareto table contains 73,501 rows and 4,674 supplied
`pareto_optimal=True` assignments. The retained threshold columns use:

- QED >= 0.7;
- normalized SA >= 0.667;
- Vina score <= -7 kcal/mol.

No pActivity threshold is part of this analysis. Target-normalized Vina fields,
within-target ranks, joint pass rates, prioritization coverage, Pareto yields,
Friedman tests, and Holm-adjusted paired comparisons are supplied as separate
CSV files. Figure 4 renderings are under
[`figure/main/04_docking_and_multiobjective_analysis/`](../../figure/main/04_docking_and_multiobjective_analysis/).

The retained source notebook `Combined_176_qed_sa_vina.ipynb` was zero bytes.
Consequently the final tables and figures are publishable and auditable, but
the original analysis/figure-generation code is not claimed to be retained.
Raw docking poses and native docking logs are also not included.
