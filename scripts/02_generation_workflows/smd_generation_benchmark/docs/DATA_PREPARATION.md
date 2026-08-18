# Data Preparation

## Target Layout

The preparation script accepts one directory per target:

```text
data/targets/
  TARGET_A/
    protein.pdb
    ligand.sdf
  TARGET_B/
    protein.pdb
    ligand.sdf
```

An optional pocket tree may contain `TARGET_ID/pocket.pdb` or flat files whose names begin with the target ID. The script does **not** silently create pockets because pocket definitions are part of the experimental protocol. RDKit is required for ligand SMILES and centroid extraction; install the harness with `pip install -e '.[data]'`.

```bash
python scripts/prepare_manifest.py \
  --targets-root data/targets \
  --pockets-root data/pockets \
  --output data/manifest.csv
```

The script extracts the largest carbon-containing ligand fragment as canonical isomeric SMILES and computes the heavy-atom centroid used by Pocket2Mol. It keeps targets with missing SMILES or pockets in the manifest so unaffected methods can still run; `preparation_status`, availability flags, and empty fields make the limitation visible. The denominator is always the number of target directories, not the number of successfully prepared pockets.

## Pocket Policy

Use one documented pocket definition for PFM and TargetDiff. The current SMD protocol uses prepared pocket PDB files. MolJO, DrugFlow, and FLOWR accept the full protein plus reference ligand and cut a pocket internally using their own configured radii. Pocket2Mol uses the full protein and a ligand-derived center/box.

Do not call these procedures equivalent. Record pocket radius, protonation, retained waters/cofactors, alternate-location handling, and whether the crystal ligand was used only to define the pocket or also to condition generation.

## Audited 176-Target Set

The source set used while developing this harness contains 176 target directories and 176 protein/ligand pairs, but only 175 precomputed pockets. The missing pocket is `PL_5ohe__2__1.C_1.D__1.N_1.O`, whose ligand contains Fe coordination represented with dative bonds. Keep the paper denominator at 176 and mark this target unavailable for methods requiring the missing pocket; do not shrink the benchmark globally to 175.

## Relative Paths

The generated manifest stores paths relative to the manifest location. Moving the complete `data/` tree therefore does not require editing rows. Never commit private benchmark structures unless their distribution terms permit it.
