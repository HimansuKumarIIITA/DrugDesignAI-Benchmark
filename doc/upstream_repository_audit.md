# Upstream repository and license audit

The 12 official upstream repositories were checked on **2026-08-17**. The
machine-readable record is `workflow_versions_and_repositories.tsv`. Each SHA
is the HEAD of the repository's default branch at audit time, not a claim about
which revision produced the paper's retained molecules.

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
