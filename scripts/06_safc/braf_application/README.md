# BRAF application scripts

These scripts are the retained BRAF-specific provenance layer used to build
training features, compare transfer heads, score the 1,117 generated
molecules, and render score/candidate figures.

They implement the historical `engineered_extra_trees_v1` backend. Despite a
legacy script name containing `equiscore_tl`, its 128-D input is the project
engineered representation, not the official EquiScore graph embedding. The
new, non-overwriting official-encoder path is in `../equiscore_tl/`.

Scripts 10--19 preserve the historical stage numbering because later scripts
import earlier stages by filename. The current target-configurable workflow is
in `../safc_workflow/`; the canonical BRAF configuration is in
`../../../config/06_safc/`.

The historical training scripts expect the original run-tree layout. Their
scientific defaults and CLI arguments are preserved, but source data have been
moved into the repository task domains. For audit and reuse, pass the
repository paths explicitly. The figure scripts have portable repository
defaults after migration.

Key artifacts:

- training labels: `data/06_safc/model_development/labeled_data/`;
- selected receptors: `data/06_safc/braf_application/receptor_ensemble/`;
- selected models: `data/06_safc/model_development/model_artifacts/`;
- generated features: `data/06_safc/braf_application/candidate_features/`;
- final scores: `result/06_safc/braf_safc_scores/`;
- figures: `figure/supplementary/06_safc/`.

Raw docking poses, training graph objects, trajectories, and machine-local
executables are not vendored.
