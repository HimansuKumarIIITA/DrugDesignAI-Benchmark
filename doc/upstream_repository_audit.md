# Upstream repository and license audit

The 12 official upstream repositories were checked on **2026-08-17**. The
machine-readable record is `workflow_versions_and_repositories.tsv`. Each SHA
is the HEAD of the repository's default branch at audit time, not a claim about
which revision produced the paper's retained molecules.

The optional SAFC-EquiScore-TL scoring backend separately pins
[EquiScore](https://github.com/Intelligent-Drug-Discovery-Lab/EquiScore) to
`8b2a9289cf7d181fa49de6ac6712260e8c500c4a`. The repository-level license is
MIT, Copyright (c) 2021 CAODH; no file-specific checkpoint terms were observed.
The checkout and weights are fetched at runtime and verified against the hashes
in `config/06_safc/equiscore_tl.yaml` rather than vendored or relicensed.
The public [TeletcheaLab/CADD-EquiScore](https://github.com/TeletcheaLab/CADD-EquiScore)
fork at commit `15a13585cb650c2d0288e4e51fb100a5076b5f8c` provides the
environment record used to select ProLIF 1.0.0: its `environment.yaml` has SHA-256
`b2fa97a75f8b82b555e9da2a7d9555a4df7892ffae5d3b15ed89c3694e81a507`,
and its `save_best_f1_model_LeadOpt.pt` and
`save_best_f1_model_screen.pt` bytes match the hashes pinned by this adapter.
Bootstrap caches and verifies all three revision-addressed files. The modern
CPU adapter runtime is separately version-locked and golden-tested; it is not
represented as byte-identical to the archived upstream CUDA environment.
The independently implemented transfer-head path also records Dynamic-GLEP
method lineage at commit `925705db39a1c4ed9513c28d2c6e5d50a2987266` of
<https://github.com/orange2350/Dynamic-GLEP>. No repository-level license was
detected there, and no Dynamic-GLEP code is copied into this repository.

| License status | Workflows |
|---|---|
| MIT | PFM, FlowMol, DrugFlow, Pocket2Mol, PrexSyn, ShEPhERD |
| Apache-2.0 | ReaSyn, REINVENT4, SynFormer |
| CC-BY-NC-SA-4.0 | MolJO / MolCRAFT |
| No repository-level license detected | TargetDiff, FLOWR |

MolCRAFT's license text is CC BY-NC-SA 4.0 although GitHub's automatic SPDX
field reports `NOASSERTION`. TargetDiff and FLOWR returned no repository-level
license file during the audit; absence of a license is not permission to
redistribute their code or weights. The benchmark vendors none of the upstream
source trees or checkpoints.

For exact reproduction, a future native run must record its checked-out SHA in
`run_context.json`. The audit-time SHA is only a discoverability snapshot and
must not silently replace an unknown paper-run revision.
