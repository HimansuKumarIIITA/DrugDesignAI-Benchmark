# SAFC workflow

This directory contains the current target-configurable MD, receptor-selection,
ensemble-docking, 128-dimensional feature, and transfer-head comparison
workflow. The canonical configuration in this repository is the BRAF/3SKC
case and its 2FB8, 1UWH, and 3SKC receptor ensemble.

## Layout

```text
run_safc.sh
workflow/
  run_md.sh
  sample_snapshots.sh
  select_representative_states.py
  prepare_receptors.py
  ensemble_docking.py
  build_complex_features.py
  train_models.py
  training/
analysis/
  trajectory_metrics.sh
  binding_energy.sh
  plot_binding_energy.py
configs/ -> ../../../../config/06_safc
```

Install with `micromamba create -f environment.yml`, then activate the
created environment. GROMACS, Vina or Vina-GPU, Open Babel, and gmx_MMPBSA are
external executables and are required only for their corresponding stages.

## BRAF configuration

`configs/config.yaml` records the final retained label boundaries,
50-receptor scoring setup, and selected ExtraTrees head.
`configs/state_map.yaml` defines three enabled arms:

- `BRAF_Type1_2FB8`
- `BRAF_Type2_1UWH`
- `BRAF_Type12_3SKC`

The repository includes the 50 selected receptor PDB/PDBQT pairs, their box
centres, the generated-candidate feature matrices, and the selected model
artifacts. It does not include the original MD systems, trajectories, all 600
candidate receptor files, training ligand PDBQTs, docking poses, or 46 GB of
serialized training graphs.

The published results can therefore be audited and the saved generated
features can be rescored. A full rerun beginning from MD requires the external
inputs described in [INPUTS.md](INPUTS.md).

## Running a fresh prepared case

Prepared MD inputs use the paths declared in `configs/state_map.yaml`. For
one state:

```bash
STATE=BRAF_Type1_2FB8 REPLICA=1 PROD_NS=500 GPU_ID=0 NTOMP=8 \
  bash run_safc.sh md
STATE=BRAF_Type1_2FB8 REPLICA=1 LAST_NS=200 STEP_NS=1 \
  bash run_safc.sh sample
```

Repeat for all three states, then run:

```bash
NCPU=4 bash run_safc.sh select prepare dock
NCPU=8 bash run_safc.sh features
bash run_safc.sh train summary
```

Do not run `select` against the published 50-file subset: representative
selection originally started from 600 candidates and those 550 unselected
candidate structures are external.

## Model interpretation

The BRAF transfer-head comparison used five-fold Bemis-Murcko scaffold CV and
15 repeated positive-undersampling fits per fold. ExtraTrees was the strongest
classical head and is the selected candidate primary model. Its metrics are
internal out-of-fold estimates, not an independent external-test result. The
DNN comparison used a different fold construction and remains a reference,
not a strictly matched replacement test.

## Optional analysis

Trajectory PBC/RMSD/RMSF/radius-of-gyration and MM/GBSA/MM/PBSA scripts live
under [analysis/](analysis/README.md). No BRAF trajectory or binding-energy
result was found in the supplied BRAF workspace. Any future MM/GBSA value must
be described as an exploratory trajectory-based interaction-energy estimate,
not proof of stable binding.
