# ADMET input and prediction data

## ADME

`adme/molecule_validity_cohort.csv.gz` is the authoritative supplied validity
cohort: 114,429 rows over 97 targets and 12 workflows, with 114,426
`rdkit_valid=True` and 3 `rdkit_valid=False` rows. The current canonical
standardized molecule index is exactly the 114,426 valid-key subset, and its
canonical SMILES agree for every shared row.

`adme/unique_smiles_predictions.csv.gz` contains complete ADMET-AI predictions
for 112,035 unique canonical SMILES. Of these, 106,994 were recovered from
compatible retained predictions and 5,041 were generated incrementally. The
recorded inference environment used ADMET-AI 1.4.0 and RDKit 2026.3.4; see
[`config/05_admet/retained_environment.txt`](../../config/05_admet/retained_environment.txt).

## Toxicity

`toxicity/common_target_molecule_cohort.tsv.gz` contains 113,888 harmonized
toxicity rows over the same 97 targets and 12 workflows. The values are
computational ADMET-AI predictions, not experimental toxicity measurements.

Molecule linkage was repaired only where exact and unique: 79,029 supplied IDs
already matched the canonical index and 30,054 additional rows were linked by
exact workflow, target, and SMILES. The remaining 4,805 rows are explicitly
classified by `molecule_id_link_status`; no fuzzy or structure-similarity match
was used.

All machine paths in `source_file` are represented as logical
`external_provenance/...` locators.
