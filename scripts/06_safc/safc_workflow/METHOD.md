# SAFC method for the BRAF/3SKC case

The benchmark case is the combined BRAF/3SKC system. Molecules were generated
for 3SKC, while SAFC receptor flexibility was modeled with three distinct BRAF
states initialized from 2FB8, 1UWH, and 3SKC.

## Labeled BRAF data

The retained table contains 2,570 CHEMBL5145 ligands and an authoritative
source-provided binary `label` column: 2,272 positive and 298 negative records.
The repository consumes that column directly. It does not derive BRAF classes
from a pActivity cutoff, and the retained `pActivity` field is treated only as
an assay-summary field. Raw assay exports and preprocessing logs are required
to reconstruct the original labeling procedure.

## Receptor ensemble

Each of the three state trajectories was reported as 500 ns. Candidate
snapshots were sampled every 1 ns from 300 to 499 ns, producing 200 candidates
per state. Candidates were pooled and greedily de-duplicated by pocket RMSD at
0.9 Angstrom. Fifty structures were retained:

| State | Starting PDB | Candidates | Selected |
|---|---|---:|---:|
| BRAF Type I | 2FB8 | 200 | 18 |
| BRAF Type II | 1UWH | 200 | 22 |
| BRAF Type I/II intermediate | 3SKC | 200 | 10 |

The repository publishes the 600-row selection record and all 50 selected
PDB/PDBQT pairs. Original MD systems, trajectories, and 550 unselected
candidate structures are not present.

## Features and transfer head

Every ligand was docked against all 50 selected receptors. The feature builder
produced the retained 128-dimensional representation and mean aggregation was
used for model comparison. Six classical heads were compared with a DNN
reference under five-fold validation. Classical heads shared the same scaffold
folds and 15 repeated positive-undersampling fits per fold.

ExtraTrees, with 500 trees in each repeated fit, was selected. The deployed
artifact contains 75 estimators: 5 folds x 15 repeats. The fixed decision
threshold is 0.5.

## Generated molecules

The BRAF application scored 1,117 rows from 12 generative workflows. All rows
were RDKit-readable and had complete 50-receptor feature coverage. There were
1,113 unique canonical structures because four SynFormer rows were structural
duplicates after normalization. Ranking for the displayed candidates used
SAFC score only, descending within each workflow; SA, QED, and Vina were shown
as annotations and were not selection filters.

## Interpretation boundary

Model-comparison values are cross-validation estimates. No independent labeled
external test was retained. The DNN and classical comparisons did not use
identical fold definitions, so their numerical difference is qualified.

No BRAF MD/MMGBSA output was found. Future MM/GBSA analysis is downstream and
exploratory; it is not a validation of stable binding or of the SAFC rank.
