> Historical archive. See [the post-v1 SAFC analysis](safc_post_v1.md) for the corrected graph-based pipeline and results. The figures and metrics below were not produced by the same model.

# SAFC status and scope

## Implemented BRAF branch

The repository now contains the actual BRAF/3SKC case-study data found under
the old `../safc` workspace. The target-specific scientific branch
is organized separately from the reusable workflow code.

| Component | Included evidence |
|---|---|
| BRAF labels | 2,570 CHEMBL5145 ligands; 2,272 positive and 298 negative |
| Label semantics | source-provided binary label; 2,272 positive and 298 negative |
| Receptor candidates | 600-row selection record, 200 per state |
| Selected ensemble | 50 receptors: 18 x 2FB8, 22 x 1UWH, 10 x 3SKC |
| Receptor structures | 50 PDB and 50 PDBQT files with SHA-256 |
| Training records | compressed Vina record and compressed graph manifest |
| Selected artifact | 75 ExtraTrees estimators, 5 folds x 15 repeats |
| Generated input | 1,117 rows from 12 workflows |
| Generated features | one 128-D aggregate plus 50 receptor-specific arrays |
| Final result | 1,117 complete scores; 1,113 unique canonical structures |
| Figures | violin plot and 60 top-five molecule cards |

The benchmark unit is BRAF/3SKC. 3SKC is the generation structure; 2FB8,
1UWH, and 3SKC jointly define the SAFC receptor ensemble.

## Model selection

Six classical heads were compared: random forest, regularized random forest,
ExtraTrees, histogram gradient boosting, logistic regression, and RBF-SVM. A
DNN result is retained as a qualified reference. Classical candidates used
five-fold Bemis-Murcko scaffold CV, 15 positive-undersampling repeats per fold,
mean aggregation of 128-dimensional features, and seed 42.

ExtraTrees was selected with OOF ROC-AUC 0.9563, PR-AUC 0.9937, balanced
accuracy 0.8734, specificity 0.8758, and F1 0.9230. The included estimator
bundle contains 75 fitted models. These values are model-selection estimates
from the internal labeled set. There is no retained independent external
labeled test.

The DNN record used a different fold design. Its direct numerical comparison
with the scaffold-CV classical heads is therefore informative but not strictly
matched.

These metrics belong to backend `engineered_extra_trees_v1`. The retained
128-D features are engineered arrays and must not be described as outputs of
the official EquiScore encoder.

## True EquiScore-TL parallel implementation

Backend `equiscore_tl_v1` is now implemented separately under
`scripts/06_safc/equiscore_tl/`. It verifies a pinned official EquiScore
checkout and checkpoint, constructs the upstream graph representation,
extracts the ligand-pooled 128-D embedding, freezes the encoder, and trains a
distinct `128 -> 64 -> 32 -> 1` BRAF head. It consumes only the source-provided
binary `label`; `label_threshold` is null.

This backend is currently `smoke_validated`. Both official checkpoint profiles
completed an upstream-sample graph/model forward pass, and one retained BRAF
candidate completed all 50 conformations through preparation, official 128-D
embedding extraction, and aggregation. It has no published CV metric,
candidate score, ranking, or figure. It was added after bioRxiv v1. Full
recomputation requires redocking the 2,570 labeled ligands against the 50
receptors because the 128,500 training pose files were not retained. The
complete 55,850-pose candidate runtime is available externally, but candidate
scores cannot be produced until the target head is trained.

## Canonical configuration decision

The canonical `config/06_safc/config.yaml` consumes the retained binary `label`
column directly. The unrelated legacy runtime configuration and its unsupported
threshold fields are not published. The BRAF state-map provenance remains
available because it describes the 2FB8/1UWH/3SKC ensemble. Scientific result
tables and saved estimator parameters were not rewritten.

The reusable workflow is under `scripts/06_safc/safc_workflow/`, and historical
BRAF application scripts are under `scripts/06_safc/braf_application/`.
Machine-specific defaults were replaced with repository-relative paths.

## Included versus external

Included files support result audit and prediction replay from the saved
generated feature matrix. They do not support a full MD-to-score rerun without
external inputs.

The following remain external:

- original three-state MD systems and trajectories;
- 550 unselected candidate receptor files;
- 2,570 training ligand structures and 128,500 raw docking poses, which must be
  regenerated for the true EquiScore-TL path;
- 128,500 serialized training graph objects, approximately 46 GB;
- generated-candidate raw docking poses/tasks/logs;
- DNN checkpoint bundle;
- third-party executables and local environments.

The complete 61,357,482,346-byte BRAF training ZIP remains external and is identified by
SHA-256
`a5e49bf526e7ab2e1c3b26ef1cb7ca46320badb790e2497e66f9943e7ac2be39`.

## MD/MMGBSA boundary

Neither the old workspace nor the 256,042-entry training archive contains a
BRAF MD trajectory, MM/GBSA input, or MM/GBSA result. Only configuration and
selected snapshots remain. The absence is recorded in
`data/06_safc/md_mmgbsa_followup/availability.tsv`.

Future MM/GBSA or MM/PBSA output must be labeled an exploratory
trajectory-based interaction-energy estimate. It is not evidence of stable
binding and is not a validation of the SAFC ranking.
