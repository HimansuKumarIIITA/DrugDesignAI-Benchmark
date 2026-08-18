# Method and Input Matrix

The benchmark uses one target manifest, but the conditioning information differs by method. A fair paper must state this explicitly.

| Method | Mode used by this harness | Protein | Pocket | Reference ligand / SMILES | Primary output |
|---|---|---:|---:|---:|---|
| PFM | pocket-conditioned, no reference ligand | no | yes | no | PyTorch sample bundle |
| MolJO | pocket-based gradient-guided optimization | yes | derived internally | 3D ligand | upstream generated molecules |
| FlowMol | unconditional 3D baseline | no | no | no | SDF |
| DrugFlow | protein-conditioned generation | yes | derived internally | 3D ligand for pocket | SDF |
| TargetDiff | pocket-conditioned diffusion | no | yes | no | TargetDiff result directory |
| FLOWR | structure-aware pocket generation | yes | cut internally | 3D ligand for pocket | SDF |
| Pocket2Mol | autoregressive pocket generation | yes | center + box | ligand center only | SDF files |
| PrexSyn | synthesizable analogue generation | no | no | SMILES | pickle |
| ReaSyn | synthesizable projection / hit expansion | no | no | SMILES | CSV |
| REINVENT4 Mol2Mol | ligand-neighborhood generation | no | no | SMILES | CSV |
| ShEPhERD | reference 3D profile inpainting | no | no | 3D ligand | raw pickle + SDF |
| SynFormer | synthesizable projection | no | no | SMILES | CSV |

`FlowMol` and the four ligand-only synthesis/neighborhood methods are target-indexed so outputs and cost can be joined to the common benchmark, but they do not inspect the protein. They must not be described as pocket-conditioned methods.

## Upstream Sources

| Method | Upstream |
|---|---|
| PFM | <https://github.com/kurisu92725/PFM> |
| MolJO | <https://github.com/AlgoMole/MolCRAFT> (`MolJO`) |
| FlowMol | <https://github.com/Dunni3/FlowMol> |
| DrugFlow | <https://github.com/LPDI-EPFL/DrugFlow> |
| TargetDiff | <https://github.com/guanjq/targetdiff> |
| FLOWR | <https://github.com/jule-c/flowr> |
| Pocket2Mol | <https://github.com/pengxingang/Pocket2Mol> |
| PrexSyn | <https://github.com/luost26/prexsyn> |
| ReaSyn | <https://github.com/NVIDIA-BioNeMo/ReaSyn> |
| REINVENT4 | <https://github.com/MolecularAI/REINVENT4> |
| ShEPhERD | <https://github.com/coleygroup/shepherd> |
| SynFormer | <https://github.com/wenhao-gao/synformer> |

The audit-time HEAD and repository license status are recorded in
`../../../../doc/workflow_versions_and_repositories.tsv`. Those SHAs are
current-source snapshots, not reconstructed paper-run versions. A new native
run must capture its actual checkout SHA alongside `run_context.json`.

