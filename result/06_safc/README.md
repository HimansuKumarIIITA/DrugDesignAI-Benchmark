# SAFC results

[Post-v1 EquiScore-TL analysis](../../doc/safc_post_v1.md):
[recomputed BRAF scores](post_v1/candidates.csv), [validation](post_v1/expected/),
[benchmark comparisons](post_v1/docking/) and [TNIK summary](post_v1/tnik_summary/).

## Historical results

- `model_comparison/`: fold/repeat/OOF metrics for the target-specific head
  comparison and a qualified DNN reference.
- `model_selection/`: benchmark configuration, decision report, and selected
  head record.
- `braf_safc_scores/`: ExtraTrees scores for all 1,117 BRAF/3SKC generated
  molecules, per-workflow tables, ensemble-member scores, and DNN reference
  outputs.
- `candidate_prioritization/`: score ranking, workflow summary, and the
  top-five figure manifest.

The selected candidate ranking is SAFC-score-only. QED, SA, and Vina values
are annotations and are not joint selection criteria.
