> Historical archive. See [the post-v1 SAFC analysis](safc_post_v1.md) for the corrected graph-based pipeline and results. The figures and metrics below were not produced by the same model.

# Application of SAFC to BRAF/3SKC-generated molecules

## Scope and data provenance

SAFC was applied to molecules generated against the BRAF structure 3SKC
(`ADB_3skc_BR2_A_801`). The application comprised three stages: construction
of a BRAF activity dataset, representation of receptor flexibility using a
three-state molecular-dynamics (MD) ensemble, and training and selection of a
BRAF-specific transfer head. The selected head was subsequently used to score
molecules produced by 12 generative methods.

The values reported below were verified against the retained ligand table,
receptor-selection manifest, training configuration, model-selection report,
prediction table, and plotting scripts. Quantities that cannot be recovered
from the retained archive are identified explicitly.

## BRAF activity dataset

### Assay selection and retained labels

BRAF records are associated with ChEMBL target **CHEMBL5145**. The retained
table contains 2,570 ligand-level records and 4,517 contributing measurements.
It already supplies the binary `label` used by the saved models: 2,272 positive
and 298 negative records. The repository treats this source-provided column as
authoritative and does not recreate labels from the numerical `pActivity`
field.

| Dataset property | Value |
|---|---:|
| ChEMBL target ID | CHEMBL5145 |
| Retained assay type | IC50 |
| Minimum assay confidence score recorded by the source | 8 |
| Contributing measurements | 4,517 |
| Unique retained ligands | 2,570 |
| Positive labels | 2,272 |
| Negative labels | 298 |
| Labels outside 0/1 | 0 |
| Bemis-Murcko scaffolds | 943 |

Bemis-Murcko scaffolds were calculated with RDKit without including
chirality. All 2,570 retained ligand records had nonempty scaffold
assignments, yielding 943 unique scaffolds.

### Dataset exclusions and traceability limitation

The raw ChEMBL assay export and intermediate preprocessing tables were not
retained. Therefore the original record exclusions, repeated-measurement
aggregation rule, and binary-label construction procedure cannot be recovered
from the available files. Numeric ranges in the retained table and historical
filenames must not be used to infer an activity cutoff. Reproduction starts
from the included binary `label` column unless the missing raw provenance is
supplied.

### Data splitting and validation design

The configuration declares a nominal 70%/15%/15% train/validation/test split
with random seed 42, but no corresponding fixed split files are present in the
archive. This nominal split was not used for the final ExtraTrees head
selection. Instead, performance was estimated by five-fold Bemis-Murcko
scaffold cross-validation, with complete scaffolds assigned to only one fold.
No independent held-out or external labeled test set was used.

| Fold | Training ligands | Validation ligands | Validation active | Validation inactive | Validation scaffolds |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,056 | 514 | 438 | 76 | 209 |
| 2 | 2,055 | 515 | 459 | 56 | 206 |
| 3 | 2,056 | 514 | 459 | 55 | 210 |
| 4 | 2,056 | 514 | 453 | 61 | 165 |
| 5 | 2,057 | 513 | 463 | 50 | 153 |

## BRAF receptor ensemble

The generation target was the 3SKC BRAF structure. Receptor flexibility was
represented using three functional states initialized from distinct BRAF
structures: a Type I state initialized from 2FB8, a Type II state initialized
from 1UWH, and a Type I/II intermediate state initialized from 3SKC.

| SAFC state | Functional assignment | Starting PDB | MD length | Retained window | Candidate conformations | Selected conformations |
|---|---|---|---:|---:|---:|---:|
| `BRAF_Type1_2FB8` | Type I | 2FB8 | 500 ns | 300-500 ns | 200 | 18 |
| `BRAF_Type2_1UWH` | Type II | 1UWH | 500 ns | 300-500 ns | 200 | 22 |
| `BRAF_Type12_3SKC` | Type I/II intermediate | 3SKC | 500 ns | 300-500 ns | 200 | 10 |

For each state, candidate structures were sampled every 1 ns from the final
200 ns of the trajectory. The manifest therefore contains 200 candidates per
state at timestamps from 300 to 499 ns within the retained 300-500 ns window.
Candidates from all three states were pooled for representative selection.
RMSD-based redundancy removal used a threshold of **0.9 A**, after which 50
representative conformations were retained: 18 from the 2FB8 state, 22 from
the 1UWH state, and 10 from the 3SKC state. Each generated molecule was scored
against all 50 conformations.

## Selection of the BRAF transfer head

Transfer-head selection was repeated specifically for the BRAF dataset. It
was not assumed that the original DNN would remain optimal. Six classical
heads were evaluated: random forest, regularized random forest, ExtraTrees,
histogram gradient boosting, logistic regression, and an RBF support-vector
machine. The existing DNN was included as a reference baseline.

Each classical candidate received the same 128-dimensional, mean-aggregated
SAFC feature representation. Model selection used five-fold scaffold
cross-validation with seed 42. Within the training portion of each fold,
positive ligands were repeatedly undersampled to obtain a 1:1 active/inactive
training ratio. Fifteen independently sampled fits were performed per fold,
and their predictions were averaged for the fold-level score. ExtraTrees used
500 trees per fit. The deployed ensemble consequently contains 75 fitted
ExtraTrees models (five folds multiplied by 15 resampling repeats).

ExtraTrees gave the strongest out-of-fold performance among the tested
classical heads and was selected as the candidate primary BRAF transfer head.

| Transfer head | ROC-AUC | PR-AUC | Balanced accuracy | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| ExtraTrees | 0.9563 | 0.9937 | 0.8734 | 0.8758 | 0.9230 |
| RBF-SVM | 0.9510 | 0.9932 | 0.8622 | 0.8591 | 0.9187 |
| HistGradientBoosting | 0.9509 | 0.9929 | 0.8611 | 0.8490 | 0.9226 |
| Logistic regression | 0.9269 | 0.9889 | 0.8454 | 0.8255 | 0.9166 |
| Random forest | 0.9254 | 0.9892 | 0.8293 | 0.8188 | 0.9013 |
| Regularized random forest | 0.9231 | 0.9887 | 0.8311 | 0.8356 | 0.8945 |
| DNN reference | 0.8974 | 0.9851 | 0.8130 | 0.7752 | 0.9050 |

Binary predictions and balanced accuracy were calculated using a fixed score
threshold of 0.5. This threshold was not optimized or calibrated on a
BRAF-specific held-out validation set. ROC-AUC and PR-AUC are independent of
this classification threshold.

### Qualification of the head-selection result

The ExtraTrees metrics above are scaffold-cross-validated out-of-fold
estimates, not external-test results. Furthermore, the archived DNN metadata
identifies its predictions as originating from stratified five-fold
cross-validation, whereas the classical candidates used scaffold folds.
Consequently, selection of ExtraTrees over the other classical candidates is
supported by a matched grouped-CV comparison, but the numerical comparison
against the DNN is not based on identical training folds. A DNN retrained on
the same BRAF scaffold folds and an independent labeled external test are
required before making an irreversible replacement claim.

## SAFC evaluation of generated molecules

The combined input contained 1,117 molecules from 12 generative methods. All
1,117 records were complete, produced RDKit-readable molecular structures,
and were successfully scored by the ExtraTrees SAFC ensemble using all 50
receptor conformations.

| Generative method | Extracted input | RDKit-valid | Canonical unique | Actually scored |
|---|---:|---:|---:|---:|
| DrugFlow | 77 | 77 | 77 | 77 |
| FLOWR | 100 | 100 | 100 | 100 |
| FlowMol | 99 | 99 | 99 | 99 |
| MolJO | 97 | 97 | 97 | 97 |
| PFM | 97 | 97 | 97 | 97 |
| Pocket2Mol | 100 | 100 | 100 | 100 |
| REINVENT4 | 100 | 100 | 100 | 100 |
| ShEPhERD | 100 | 100 | 100 | 100 |
| TargetDiff | 88 | 88 | 88 | 88 |
| PrexSyn | 99 | 99 | 99 | 99 |
| ReaSyn | 60 | 60 | 60 | 60 |
| SynFormer | 100 | 100 | 96 | 100 |
| **Total** | **1,117** | **1,117** | **1,113** | **1,117** |

Here, "extracted input" denotes the molecules present in the consolidated
12-method CSV supplied to SAFC. The original raw outputs of the generators are
not retained in this directory; therefore, attempted generation counts before
upstream extraction cannot be reconstructed.

The input contained 1,117 distinct SMILES strings but 1,113 unique structures
after RDKit normalization and InChIKey generation. The difference arose from
four redundant SynFormer records: its 100 input rows corresponded to 96 unique
canonical structures. Structure-level deduplication was not performed before
SAFC scoring, so all 100 SynFormer rows and all 1,117 total input rows were
included in the prediction and violin-plot datasets.

## Distribution and structural-candidate analysis

The SAFC violin plot used every successfully scored molecule and did not use
equal-size subsampling. Sample sizes therefore ranged from 60 for ReaSyn to
100 for several methods. The plotting option `density_norm="width"` normalized
the maximum width of each violin but did not equalize the number of molecules
contributing to each distribution. Violin width must therefore not be
interpreted as an indication of sample size. The dashed horizontal line at
0.5 represents the fixed ExtraTrees classification threshold.

For structural inspection, molecules were ranked independently within each
generative method by decreasing ExtraTrees SAFC score. The identifier was used
as an ascending tie-breaker, and the five highest-ranked complete records were
selected. SA, QED, Vina score, and SAFC score were displayed as annotations,
but SA, QED, and Vina values were not used as selection thresholds. No
scaffold-diversity filter, clustering step, or multi-objective reranking was
applied. Thus, the displayed structures represent the five highest SAFC scores
for each method rather than five chemically diverse or jointly optimized
candidates.

## Reproducibility records

- Final ligand table: `data/06_safc/model_development/labeled_data/braf_chembl5145_binary_labels.csv`
- Canonical model configuration: `config/06_safc/config.yaml`
- Receptor-state configuration: `config/06_safc/state_map.yaml`
- Receptor-selection manifest: `data/06_safc/braf_application/receptor_ensemble/receptor_selection_manifest.csv`
- Transfer-head benchmark: `result/06_safc/model_selection/REPORT.md`
- Transfer-head benchmark configuration: `result/06_safc/model_selection/benchmark_config.json`
- Generated-molecule predictions: `result/06_safc/braf_safc_scores/all_12_workflows_braf_3skc_safc_extra_trees.csv`
- Violin-plot script: `scripts/06_safc/braf_application/17_plot_safc_violin.py`
- Top-molecule plotting script: `scripts/06_safc/braf_application/plot_safc_top_molecules.py`

