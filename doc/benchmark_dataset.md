# Benchmark dataset

The current benchmark contains 176 target directories: 61 from AlignDockBench, 40 from PoseBusters, and 75 from PLINDER. The count was verified against the target asset tree, archive inventory, and generated target index.

The canonical local asset index is `data/01_benchmark_dataset/metadata/target_index.tsv`. Each row connects a target ID to its source cohort, PDB/source identifier, protein structure, reference ligand, available pocket-related asset, metadata, archive, and membership in the current standardized-molecule release.

AlignDockBench targets contain PDB, MOL2, reference-ligand SDF, `cavity.as`, and metadata. PoseBusters targets contain PDB, reference-ligand SDF, and two metadata records. PLINDER targets contain PDB/CIF structures, FASTA sequences, one or more ligand SDF files, and entry/system annotations.

The tracked cohort archives are under `data/01_benchmark_dataset/source_datasets/archives/`. The matching uncompressed `target_assets/` tree is intentionally ignored by Git but is present in this local working copy.

## 5OHE

`PL_5ohe__2__1.C_1.D__1.N_1.O` remains in the 176-target benchmark. Its Fe–N dative coordination representation can prevent RDKit ligand preprocessing for some workflows. This is an input-preprocessing limitation, not a generated-molecule quality failure. No exact affected-workflow list is asserted without native logs.

## Pocket availability boundary

The supplied July 2026 run bundle contains a current-execution input set with
175 raw and 175 normalized ligand-centered 10 A pocket PDBs. It also retains
the exact preparation failure for 5OHE. The Git release includes those inputs
in `data/02_generation_workflows/current_execution_inputs_2026/`; they are
labeled as July 2026 current-execution inputs, not as the original paper-run
pocket tree.

The migrated canonical target assets include AlignDockBench `cavity.as` files,
but those are not treated as equivalent to generation pocket PDBs. Likewise,
the current 10 A pocket archive does not establish byte identity with the
unavailable historical 175-pocket paper input tree.
