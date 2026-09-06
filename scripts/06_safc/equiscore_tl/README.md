# SAFC-EquiScore-TL backend

This directory implements a second, isolated SAFC scoring backend. It does not
replace the retained BRAF results or the scripts under `../braf_application/`.

## The two choices

| Backend ID | Representation and head | Current status | Output column |
|---|---|---|---|
| `engineered_extra_trees_v1` | Historical engineered 128-D complex features, mean aggregation, ExtraTrees | Retained historical result; 1,117 scores remain valid under this method | `safc_extra_trees_score` |
| `equiscore_tl_v1` | Pinned official EquiScore graph encoder, frozen 128-D pooled representation, mean aggregation, BRAF `128 -> 64 -> 32 -> 1` head | Smoke validated; CV and candidate scores must be recomputed | `safc_equiscore_tl_score` |

The historical feature arrays are **not** EquiScore embeddings. No script in
this directory accepts them. This prevents the previous results from being
silently relabeled while preserving their analysis value.

## What makes this a real EquiScore transfer path

The adapter fetches the official
[EquiScore repository](https://github.com/Intelligent-Drug-Discovery-Lab/EquiScore)
at revision `8b2a9289cf7d181fa49de6ac6712260e8c500c4a`. It executes the
official `ESDataset` graph construction and `EquiScore` model, including atom
and bond encoders, ProLIF interaction edges, aromatic virtual nodes, two
EquiScore layers, ligand masking, and `WeightAndSum`. A forward pre-hook on the
official task MLP captures its 128-D input. That tensor, rather than a
handcrafted descriptor, is averaged across the 50 BRAF receptor conformations
and supplied to the new target head.

The protein-ligand interaction graph is model-defining, so ProLIF is not left
floating. The public
[TeletcheaLab/CADD-EquiScore fork](https://github.com/TeletcheaLab/CADD-EquiScore)
at revision `15a13585cb650c2d0288e4e51fb100a5076b5f8c` contains an `environment.yaml`
(SHA-256 `b2fa97a75f8b82b555e9da2a7d9555a4df7892ffae5d3b15ed89c3694e81a507`)
with ProLIF 1.0.0 and the same LeadOpt and screen checkpoint bytes used here.
Bootstrap downloads those three immutable revision paths into ignored cache
storage and verifies all three hashes. The adapter therefore fixes ProLIF
1.0.0. The executable CPU stack is a modern compatibility lock, not a claim
that every package equals the archived environment; the official-sample graph
and numerical golden contracts guard the resulting adapter semantics.

An independent compatibility check also ran the unmodified model in an
upstream-style Python 3.8 / PyTorch 1.11 / DGL 0.8.1 / RDKit 2022.03.3 /
ProLIF 1.0.0 stack. Official-sample graph sizes and IFP pairs were identical;
the maximum absolute 128-D differences were `1.43e-6` for LeadOpt and
`2.87e-6` for screen. Two retained BRAF poses, including the zero-contact
case described below, differed by at most `3.34e-6`. These comparisons are
within the pinned `1e-5` numerical tolerance; they are compatibility evidence,
not a claim of bitwise equality across package stacks.

The EquiScore backbone is frozen. Scientifically, this is feature-based
transfer learning, not end-to-end fine-tuning.

The default `leadopt` profile follows the 128-D Dynamic-GLEP lineage:

- `save_model_LeadOpt.pt`, SHA-256
  `c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba`.

The official virtual-screening checkpoint is an explicit alternative:

- `save_model_screen.pt`, SHA-256
  `d4367bb73686b2363e238abb778fab55e2924458ec1ced561072bd82f711695d`.

Set `PROFILE=screen` to use it. Profile-specific embeddings, heads, and scores
are stored separately and cannot be mixed by the prediction validator.

## Input contract

Each complex-manifest row represents one docked ligand against one receptor
conformation and must contain:

```text
complex_id, ligand_id, canonical_smiles, inchi_key, state_arm,
receptor_id, receptor_pdb, pose_pdbqt or pose_sdf
```

Paths in a manifest are relative. The corresponding root is supplied at run
time. For PDBQT input, coordinates are transferred to the
`canonical_smiles` topology and the InChIKey is checked. A bare
PDBQT-to-SDF conversion is intentionally rejected because PDBQT does not
preserve reliable bond orders.

The official 8 Å ligand-centered residue pocket is serialized as an RDKit
ligand/pocket pair. EquiScore graph construction operates on a disposable
copy because upstream code adds cached interaction pairs to that pickle.
Failures are recorded by complex and cause a nonzero exit unless the caller
explicitly requests a partial diagnostic run.

An IFP computation exception is a failed complex. A valid empty interaction
set is different: it is retained, counted in provenance, and contributes its
ordinary EquiScore graph embedding to the 50-conformation mean. Complete
ensemble validation is based on all 50 receptor complexes, not on every pose
having at least one fingerprint edge.

## Label and validation contract

The BRAF head accepts only the retained binary `label` values 0 and 1.
`label_source` is `retained_binary_label` and `label_threshold` is `null`;
neither pActivity nor an activity cutoff is used.

The canonical new run uses five repeated five-fold Bemis-Murcko scaffold
validation, BCE-with-logits, Adam at 0.001, 25 epochs, and base seed 42.
Each model seed is recorded as `42 + repeat*1000 + fold`. Min-max parameters
are fitted over all 50 complex embeddings belonging to training ligands in
each fold, then applied to complex vectors before the ligand mean. Because the
transform is affine, applying that fold scaler to the raw ligand mean is
mathematically identical at inference. Validation ligands never enter scaler
fitting. The manuscript's seed 2026 refers to external-cohort sampling and is
not the seed of this transfer head; historical workflow-specific paper seeds
also remain distinct.

Candidate prediction is the unweighted mean of all 25 repeated-CV fold-head
probabilities; no extra model is refitted on the full labeled set. The emitted
member standard deviation describes dispersion among these correlated heads.
It is not a calibrated uncertainty estimate or confidence interval.

## Running

Create the isolated environment and verify upstream:

```bash
micromamba create -f config/06_safc/environment-equiscore-tl.yml
micromamba activate safc-equiscore-tl
bash scripts/06_safc/equiscore_tl/run_equiscore_tl.sh bootstrap
```

The run is deliberately staged:

```bash
bash scripts/06_safc/equiscore_tl/run_equiscore_tl.sh manifest-training

TRAINING_POSE_ROOT=/path/to/redocked/training/runtime \
  bash scripts/06_safc/equiscore_tl/run_equiscore_tl.sh \
  prepare-training embed-training aggregate-training train

CANDIDATE_POSE_ROOT=/path/to/candidate/docking/poses \
  bash scripts/06_safc/equiscore_tl/run_equiscore_tl.sh \
  manifest-candidates prepare-candidates embed-candidates \
  aggregate-candidates predict
```

The canonical `equiscore_tl_v1` contract accepts only `DEVICE=cpu`. The CPU
environment file is the exact adapter reference lock, including
checkpoint-associated ProLIF 1.0.0 semantics. The smoke stage checks package
versions, official-sample graph sizes, IFP counts, the complete 128-D
embedding and its summary statistics, and the official classifier probability
for both checkpoint profiles. The
upstream archived environment is separately available at
[Zenodo record 10417452](https://doi.org/10.5281/zenodo.10417452). A different
GPU implementation must use a separate configuration and golden numerical
contract; changing only the device string is rejected.

Pinned EquiScore uses the retired DGL spelling `src_mul_edge`. With DGL 1.1.3,
the adapter installs the exact runtime alias `src_mul_edge = u_mul_e`; this
preserves the same source-node-times-edge message operation and is recorded in
run provenance. No upstream file is patched.

The bootstrap normalizes `origin` to the configured official repository and
removes only untracked `__pycache__` bytecode from its disposable checkout.
Every scientific stage then requires the pinned commit, official origin, exact
checkpoint hash, and a completely clean worktree; executable cache files are
not exempted from that integrity check.

Canonical source tables and every output location are config-locked. Limited
or partial runs require a safe `--diagnostic-id` and are written under
`data/06_safc/equiscore_tl_runtime/diagnostics/`, never over canonical
artifacts. Provenance carries a SHA-256 fingerprint over all scientific adapter
modules. Training writes every fold into a sibling staging directory, verifies
the complete set, and only then replaces the published model directory as one
unit; starting a replacement run invalidates any downstream scoring status.

## Current data boundary

The 1,117 generated candidates retain all 55,850 PDBQT poses in the external
SAFC workspace. The 128,500 training pose files required for 2,570 ligands
against 50 receptors were not found. The 46 GB historical PKL collection
contains engineered arrays, not official EquiScore inputs. Consequently:

- candidate preprocessing can be run now;
- the supervised BRAF head requires the training ligands to be redocked;
- there are no new EquiScore-TL CV metrics or candidate scores in the
  repository yet;
- bioRxiv v1 predates this implementation, so future recomputed results must be
  described as post-v1 results rather than retroactively attributed to v1.

Both official checkpoint profiles pass a pinned golden upstream-sample
graph/model forward contract: 414 nodes, 1,308 graph edges, and 16 ProLIF atom
pairs. In addition, all 50 poses for one retained BRAF candidate passed
topology-safe preparation, official graph construction, 128-D extraction, and
50-to-1 aggregation. That real ensemble contained 297 IFP pairs in total; one
successfully parsed, topology-valid but unfavorable docking pose had zero IFP
pairs and zero ligand-protein atom pairs below the model's 5.5 Å geometric
cutoff (minimum atom distance about 5.96 Å). It remained in the required
50-pose mean and is explicitly visible in geometric-QC provenance. This
establishes `smoke_validated`, not a model metric or candidate-scoring result.

Runtime outputs are ignored under `data/06_safc/equiscore_tl_runtime/` and
`result/06_safc/equiscore_tl_runtime/`.

## Provenance and licensing

The adapter, runner, and tests are original Apache-2.0 project code. The
checked-out EquiScore source and official weights remain MIT-licensed,
Copyright (c) 2021 CAODH; they are fetched into ignored `.third_party/` and
are not relicensed by this repository. BRAF labels, structures, poses, and
derived mixed-origin artifacts retain their applicable source terms.
