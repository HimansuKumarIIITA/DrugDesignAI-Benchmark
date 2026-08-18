# July 2026 current-execution inputs

`generation_current_inputs_2026.tar.gz` is a portable deterministic repack of
the prepared structures, pockets, manifest, and failure record supplied under
`native_inputs/` in the retained generation run bundle. It is provided for
current adapter execution and is not labeled as the original paper-run input
tree.

## Coverage

| Item | Count / size |
|---|---:|
| Benchmark target directories | 176 |
| Prepared target files | 352 (one protein and one ligand per target) |
| Runnable manifest targets | 175 |
| Normalized 10 A pockets | 175 |
| Raw 10 A pockets | 175 |
| Input-preparation failures | 1 |
| Portable files in the published archive | 704 |
| Published uncompressed file bytes | 84,940,740 |
| Published archive bytes | 18,253,080 |

The excluded target is `PL_5ohe__2__1.C_1.D__1.N_1.O`. Its ligand contains an
RDKit dative-bond representation that raised
`KeyError(rdkit.Chem.rdchem.BondType.DATIVE)` during 10 A pocket preparation.
The target remains part of the 176-target benchmark; only the supplied runnable
pocket manifest has 175 rows.

## Prepared-input boundary

The 352 prepared protein/ligand files were compared by SHA-256 with the
canonical files under `data/01_benchmark_dataset/target_assets/`:

- 282 are byte-identical;
- 69 prepared protein PDBs differ because of run-input normalization;
- the prepared 5OHE ligand SDF differs;
- no prepared target file is absent from the canonical target tree.

For this reason the run-specific files are retained in their own archive and
do not overwrite the canonical benchmark assets.

The source subtree also contained three `native_inputs/original/` provenance
files (155,816 bytes) whose only additional content was machine-specific source
paths. They remain in the checksummed external bundle and are omitted from the
Git archive; the portable manifest, portable failure record, prepared
structures, and every pocket are included.

## Files

- `manifest_portable.csv`: exact 175-row supplied manifest. Paths are relative
  to the extraction root and begin with `native_inputs/`.
- `input_failures.tsv`: the retained 5OHE preparation exception.
- `generation_current_inputs_2026.tar.gz`: prepared proteins, ligands, raw
  pockets, normalized pockets, manifest, and failure record.
- `generation_current_inputs_2026.sha256`: archive checksum.

Verify and extract from this directory with:

```bash
sha256sum -c generation_current_inputs_2026.sha256
mkdir -p unpacked
tar -xzf generation_current_inputs_2026.tar.gz -C unpacked
```

The supplied `manifest_portable.csv` is the run-bundle inventory schema, not
the harness CLI schema. To build the harness manifest after extraction, run
from the repository root:

```bash
python scripts/02_generation_workflows/smd_generation_benchmark/scripts/prepare_manifest.py \
  --targets-root data/02_generation_workflows/current_execution_inputs_2026/unpacked/native_inputs/targets \
  --pockets-root data/02_generation_workflows/current_execution_inputs_2026/unpacked/native_inputs/pockets_10A \
  --output data/02_generation_workflows/current_execution_inputs_2026/unpacked/manifest_harness.csv
```

An end-to-end check with the retained RDKit environment produced 176 rows: 175
`ready` and 5OHE as `ready_without_pocket`; all 176 normalized ligands yielded a
reference SMILES. `input_failures.tsv` preserves the earlier dative-bond error
that prevented the supplied 10 A pocket preparation. Pocket-conditioned subsets
can select the 175 rows with a pocket. Run a configured method with
`smd-benchmark run --manifest` pointing to that generated file. No
source-machine absolute path is required.

