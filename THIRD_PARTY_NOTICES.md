# Third-party notices and license boundaries

This document records provenance and redistribution boundaries. It is not a
substitute for reviewing the license supplied by each upstream project or data
provider.

## Molecular-generation workflows

The repository contains original benchmark adapters and records but does not
vendor the twelve upstream source repositories or their pretrained weights.
The audit-time upstream license status is:

| Workflow | Upstream repository | Audit-time license status |
|---|---|---|
| PFM | <https://github.com/kurisu92725/PFM> | MIT |
| MolJO / MolCRAFT | <https://github.com/GenSI-THUAIR/MolCRAFT> | CC-BY-NC-SA-4.0 |
| FlowMol | <https://github.com/Dunni3/FlowMol> | MIT |
| DrugFlow | <https://github.com/LPDI-EPFL/DrugFlow> | MIT |
| TargetDiff | <https://github.com/guanjq/targetdiff> | No repository-level license detected |
| FLOWR | <https://github.com/jule-c/flowr> | No repository-level license detected |
| Pocket2Mol | <https://github.com/pengxingang/Pocket2Mol> | MIT |
| PrexSyn | <https://github.com/luost26/prexsyn> | MIT |
| ReaSyn | <https://github.com/NVIDIA-BioNeMo/ReaSyn> | Apache-2.0 |
| REINVENT4 | <https://github.com/MolecularAI/REINVENT4> | Apache-2.0 |
| ShEPhERD | <https://github.com/coleygroup/shepherd> | MIT |
| SynFormer | <https://github.com/wenhao-gao/synformer> | Apache-2.0 |

These licenses describe the audited upstream repositories. They are not an
automatic license determination for pretrained weights, generated outputs,
building-block catalogs, or other separately distributed assets. In
particular, absence of a detected TargetDiff or FLOWR license is not permission
to copy or redistribute their code or weights.

Exact audit-time commits and evidence are recorded in
[`doc/workflow_versions_and_repositories.tsv`](doc/workflow_versions_and_repositories.tsv).
They are discoverability snapshots, not asserted paper-run revisions.

## Optional SAFC-EquiScore-TL backend

- [EquiScore](https://github.com/Intelligent-Drug-Discovery-Lab/EquiScore) is
  fetched at runtime at commit
  `8b2a9289cf7d181fa49de6ac6712260e8c500c4a`. Its repository license is MIT,
  Copyright (c) 2021 CAODH. The two official weight files are hash-pinned in
  `config/06_safc/equiscore_tl.yaml`. Neither source nor weights are relicensed
  by this repository.
- The checkpoint-associated environment is traced to commit
  `15a13585cb650c2d0288e4e51fb100a5076b5f8c` of the public
  [TeletcheaLab/CADD-EquiScore fork](https://github.com/TeletcheaLab/CADD-EquiScore).
  Its two weight hashes match the pinned files and it specifies
  [ProLIF](https://github.com/chemosim-lab/ProLIF) 1.0.0. Bootstrap verifies
  the revision-addressed environment and both weights. ProLIF is Apache
  License 2.0. The dependency is installed externally and is not vendored or
  relicensed here.
- The transfer-head design and preprocessing order follow the method lineage
  visible in [Dynamic-GLEP](https://github.com/orange2350/Dynamic-GLEP) at
  audited commit `925705db39a1c4ed9513c28d2c6e5d50a2987266`. No repository-level
  license file was detected at that revision, so no Dynamic-GLEP source code
  is copied here. The adapter and head are independently implemented project
  code; the citation is methodological provenance, not a license grant.

## Data and scientific assets

- Benchmark target archives contain source structures and annotations from
  AlignDockBench, PoseBusters, PLINDER, PDB-linked records, and related source
  datasets. Their source terms continue to apply to the underlying records.
- BRAF ligand records are derived from ChEMBL-linked material. The repository's
  curation, mapping, and analysis do not relicense the source records.
- ADMET tables are project-retained results, but ADMET-AI software and model
  assets are not vendored and remain under their upstream terms.
- The held BRAF training ZIP contains a Vina-GPU tree. It must not be published
  as a uniformly CC BY 4.0 dataset unless that subtree is removed or its
  redistribution terms are separately satisfied.
- Upstream model weights and licensed catalogs are external dependencies and
  are not covered by either repository license.

For source locations and availability boundaries, see
[`doc/external_large_file_manifest.tsv`](doc/external_large_file_manifest.tsv).
