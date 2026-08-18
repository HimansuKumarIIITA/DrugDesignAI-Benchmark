# Optional downstream analysis

This directory is separate from the SAFC docking, feature-building, and
classifier workflow. None of these analyses are required to train or run the
SAFC classifier.

## Trajectory quality and structural metrics

```bash
bash analysis/trajectory_metrics.sh md/state_a/replica1
```

The trajectory-metrics script applies periodic-boundary correction before
fitting, then calculates backbone RMSD, per-residue RMSF, radius of gyration,
SASA, and hydrogen bonds. Inspect its corrected trajectory as well as its
numeric outputs; a completed command alone does not establish that the chosen
groups are scientifically appropriate.

For a multi-component receptor, provide a source index and retain its union as
the PBC group:

```bash
bash analysis/trajectory_metrics.sh md/state_a/replica1 \
  --index receptor_groups.ndx \
  --pbc-group Receptor_with_cofactor \
  --fit-group Backbone \
  --output-group Protein
```

The script builds a compact analysis-only TPR before `nojump` and
`cluster/center`, so non-contiguous protein/cofactor selections are not
misinterpreted as the first atoms of the full-system topology.

## Endpoint MM/GBSA and MM/PBSA

`binding_energy.sh` runs a single-trajectory endpoint calculation with
`gmx_MMPBSA`. It supports `--method gb`, `--method pb`, and
`--method both`.

### Required groups and inputs

The receptor and ligand groups are always explicit. The script does not infer a
ligand and does not fall back to the GROMACS `Other` group.

```bash
bash analysis/binding_energy.sh md/state_a/replica1 \
  --method gb \
  --receptor-group Protein \
  --ligand-group LIG
```

Group names must match the source index exactly. Supply a custom index when the
default groups generated from the TPR are not sufficient:

```bash
bash analysis/binding_energy.sh md/state_a/replica1 \
  --method pb \
  --index endpoint_groups.ndx \
  --receptor-group Receptor_with_cofactor \
  --ligand-group LIG \
  --fit-group Backbone
```

The fit group defaults to the receptor group and must be a subset of it. If a
metal, cofactor, structural water, or other parametrized component is intended
to remain part of the receptor endpoint state, create a receptor group that
explicitly contains it. Receptor and ligand groups must be non-empty,
non-overlapping, and together define the entire complex to be evaluated.

The topology and all included ITP/force-field files must be available relative
to the topology directory. By default, `run.top` from `run_md.sh` is preferred
when present, otherwise `topol.top` is used. The script runs `gmx_MMPBSA` from
that directory; it does not create Amber force-field symlinks.

### Trajectory preparation and frame selection

`--xtc` names a source trajectory only. It is never passed directly to
`gmx_MMPBSA`. Every run creates a complex-only TPR/index and applies:

```text
whole -> nojump -> cluster/center -> rot+trans fit
```

The resulting `endpoint_complex_fitted_noPBC.xtc` is checked with
`gmx check` before it can be used. Transformation logs, the generated index,
the complex TPR, `group_validation.txt`, `prepared_trajectory_check.log`,
and `run_settings.txt` are retained in the output directory. Visual inspection
of the prepared trajectory is still recommended, especially for multi-component
receptors.

Source times and sampling can be selected explicitly:

```bash
bash analysis/binding_energy.sh md/state_a/replica1 \
  --method both \
  --start-ps 50000 \
  --end-ps 100000 \
  --interval-ps 100 \
  --receptor-group Protein \
  --ligand-group LIG
```

`--start-ps` and `--end-ps` trim the source trajectory.
`--interval-ps` subsamples the prepared trajectory. In plots, `Frame #` is
an ordinal by default; it is converted to relative time only when an explicit
frame interval is supplied. The first retained frame is then plotted at
relative time zero.

### Physical settings

Defaults are 300 K, 0.150 M salt, and `PBRadii=3`:

```bash
bash analysis/binding_energy.sh md/state_a/replica1 \
  --method gb \
  --temperature-k 300 \
  --salt-molar 0.150 \
  --pbradii 3 \
  --receptor-group Protein \
  --ligand-group LIG
```

These values can be changed with `--temperature-k`, `--salt-molar`, and
`--pbradii`. Record and justify non-default settings. The GB input uses
`igb=5`; `PBRadii=3` is the corresponding mbondi2 default. The PB input uses
the requested salt concentration, a fill ratio of 4.0, and `radiopt=0` so the
radii assigned in the generated Amber topology are retained for parametrized
ligands.

### Interpretation

Report the per-frame `TOTAL` column and its frame mean as an
**endpoint/effective ΔTOTAL estimate** for the stated protocol. This workflow
does not calculate an entropy term and does not establish a rigorous
standard-state or absolute binding free energy. Accordingly, neither the script
nor its plots label `TOTAL` as an absolute `ΔG`.

The plotted frame SD describes dispersion among sampled frames; it is not an
uncertainty or confidence interval for the mean because MD frames are
time-correlated. For comparisons, use matched protocols, independent replicas,
and an appropriate block or replica-level uncertainty analysis.

For input semantics and trajectory requirements, see the
[gmx_MMPBSA command-line documentation](https://valdes-tresanco-ms.github.io/gmx_MMPBSA/gmx_MMPBSA_command-line/)
and
[input-file documentation](https://valdes-tresanco-ms.github.io/gmx_MMPBSA/input_file/).
