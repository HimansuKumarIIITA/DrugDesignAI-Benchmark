# BRAF SAFC input contract

The repository separates published audit artifacts from inputs required to
rerun expensive stages.

## Included

- 2,570-row labeled BRAF ligand table;
- 600-row receptor-selection record;
- 50 selected receptor structures in both PDB and PDBQT;
- per-receptor box centres;
- compressed training docking and graph manifests;
- 75 selected ExtraTrees estimators;
- 1,117 generated-candidate input and ligand manifests;
- generated-candidate 128-dimensional feature arrays;
- model-comparison and scoring results.

## External inputs for a full rerun

For every state, `inputs/md_systems/<state>/replica1` must contain either a
prepared starting system (`complex.gro`, `topol.top`, and local topology
includes) or an existing production run (`md.tpr` and `md.xtc`). The XTC
must contain the complete receptor selection required by the state map.

Training ligand files must be supplied as
`inputs/training_ligands_pdbqt/<inchikey>.pdbqt`. The filename stem must
match the `inchikey` in the labeled CSV. Missing ligands are fatal.

The 600-row selection manifest is published, but only its 50 selected
structures are included. Repeating receptor selection requires all 600
candidate PDBs. Repeating training feature construction also requires the
external docking poses or serialized graph objects.

## Generated-candidate rescoring

The included `aggregated_mean.npz` and selected model estimators are enough
to reproduce predictions from the retained feature matrix without redocking.
A redocking run additionally requires Open Babel, the configured Vina backend,
and the generated ligand PDBQTs/poses.

From the repository root, replay the published 75-member ExtraTrees ensemble
directly with:

```bash
python scripts/06_safc/braf_application/15_predict_generated_extra_trees.py \
  --phase predict
```

The command reads the published molecule manifest and aggregate feature matrix
by default and writes regenerated tables below
`result/06_safc/braf_safc_scores/runtime/`. Use `--molecule-manifest` and
`--aggregate-features` to replay another aligned artifact pair.

## MD/MMGBSA follow-up

MM/GBSA or MM/PBSA requires a ligand parameterized and simulated in the same
protein-ligand complex represented by its topology and trajectory. Docking
poses alone are not sufficient. No BRAF trajectory or binding-energy result
was present in the supplied workspace.
