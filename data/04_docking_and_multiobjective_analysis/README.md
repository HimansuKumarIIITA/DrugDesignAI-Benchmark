# Docking and multi-objective analysis data

`molecule_level/common_target_molecules_normalized.csv.gz` is the retained
complete-case input used for the cross-workflow docking/QED/SA comparison.
It contains 73,501 molecule rows from 12 workflows across a 65-target common
complete-case cohort. All rows have QED, normalized SA, and Vina values.

Machine-specific `source_file` values were converted to logical
`external_provenance/legacy_hkumar1/Benchmarking/...` locators. Scientific
values were not changed.

## Molecule linkage

The imported table used more than one historical molecule-ID convention.
During integration:

- 60,788 IDs already matched the current canonical molecule index;
- 12,667 were uniquely linked by exact workflow, target, and SMILES;
- 38 source-row matches had different SMILES and were not forced;
- 8 workflow/target/SMILES matches were ambiguous and were not forced.

`molecule_id_original` preserves the supplied identifier and
`molecule_id_link_status` records the row-level decision.
