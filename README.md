# DrugDesignAI-Benchmark

## Paper

**Systematic Benchmarking of AI-Based Molecular Generation Models for
Structure-Based Drug Design**

Himansu Kumar<sup>1,†</sup>, Zhengxiao Yang<sup>1,†</sup>, Yankai
Yu<sup>2</sup>, Jianguo Wen<sup>1</sup>, Pora Kim<sup>1</sup>, and Xiaobo
Zhou<sup>1,*</sup>

**Preprint:** [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.08.14.744939v1)
· **DOI:** [10.64898/2026.08.14.744939](https://doi.org/10.64898/2026.08.14.744939)

<sup>†</sup> Himansu Kumar and Zhengxiao Yang contributed equally to this
work. See [Citation](#citation) for affiliations, correspondence information,
and a copyable citation.

> **SAFC correction (post-v1).** The archived BRAF scores and figures used
> engineered features and ExtraTrees, not the graph encoder described in the
> abstract. The [separate EquiScore-TL analysis](doc/safc_post_v1.md) provides
> recomputed scores, validation against docking and fingerprint baselines, and
> instructions for reproducing the statistics. The v1 abstract below is unchanged.

## Abstract (bioRxiv v1)

Generative artificial intelligence is accelerating molecular design, yet the
relative suitability of available models for different targets and stages of
preclinical drug discovery remains unclear. Here we benchmarked 12 molecular
generation and optimization methods across 176 curated protein–ligand systems
spanning diverse therapeutic target classes, with experimentally validated
ligands providing reference chemical space. The evaluated methods encompassed
pocket-conditioned 3D generation, diffusion and flow-based modeling,
autoregressive construction, reference-conditioned optimization and
synthesis-aware design. Performance was assessed using operational robustness,
chemical validity, uniqueness, molecular and scaffold diversity, quantitative
estimate of drug-likeness, synthetic accessibility, docking, physicochemical
and ADMET properties, and computational resource requirements. The results
revealed architecture-dependent trade off such as receptor-conditioned methods
exploited binding-pocket geometry, flow-based approaches enabled efficient
sampling, reference-conditioned methods favored analogue generation, and
synthesis-aware approaches improved chemical feasibility, but no method
consistently optimized all criteria. To address the functional potential of
generated molecules, we further developed a state-aware functional classifier
(SAFC) that integrates molecular dynamics derived receptor ensembles, ensemble
docking and protein ligand interaction graphs. SAFC provided dynamics-aware
functional activity rankings for generated molecules that were partly
complementary to docking, drug-likeness and synthetic accessibility scores.
These findings support hybrid, stage specific deployment of generative models
rather than reliance on any single architecture or evaluation metric. This
study provides practical guidelines for generative AI based preclinical drug
development processes.

## Repository overview

This repository organizes data, executable materials, and traceability records
for a benchmark of 12 molecular-generation workflows. The local release
contains 176 benchmark targets, a standardized 97-target molecule release, and
a BRAF/3SKC SAFC case study with its 2FB8, 1UWH, and 3SKC receptor ensemble.

![Overview of the molecular-generation benchmarking framework](figure/main/Figure_1_Benchmarking_Overview.png)

*Figure 1. Overview of the benchmark, from target and model selection through
molecule generation, molecular-property and docking evaluation, ADMET
assessment, and state-aware functional prioritization.*

## Current contents

- 176 protein-ligand systems: 61 AlignDockBench, 40 PoseBusters, and 75 PLINDER targets.
- 1,168 target asset files with SHA-256 verification and three distributable cohort archives.
- 114,426 standardized molecule records from 12 workflows, representing 112,035 unique canonical SMILES across a common 97-target cohort.
- Portable adapters and resource monitoring for 12 generation workflows.
- A July 2026 current-execution input archive with 176 prepared protein/ligand pairs, 175 raw/normalized 10 A pockets, and one explicit 5OHE preparation failure.
- 2,076 retained July 2026 run attempts over 2,071 unique workflow-target pairs, plus coverage-aware runtime, CPU, GPU, power, and energy summaries.
- 73,501 complete docking/QED/SA records over a 65-target common cohort, with target normalization, ranks, threshold analysis, and Pareto results.
- An authoritative 114,429-row molecule-validity cohort, complete ADMET-AI predictions for 112,035 unique SMILES, 114,426 ADME score rows, and a 113,888-row toxicity cohort.
- Portable ADME analysis, toxicity harmonization/statistics, and figure-generation scripts.
- BRAF SAFC materials: 2,570 labeled ligands, a 600-candidate/50-selected three-state receptor record, 50 PDB/PDBQT receptor pairs, historical ExtraTrees artifacts and separate post-v1 EquiScore-TL scores for 1,117 records.
- One manually drawn benchmark overview workflow figure in PNG and PDF format, with recorded checksums.

## Task domains

1. `01_benchmark_dataset`: target structures, source archives, metadata, checksums, and cohorts.
2. `02_generation_workflows`: native workflow adapters, commands, resource logging, and run evidence.
3. `03_smiles_standardization_and_measurements`: unified molecule records and SMILES-based measurements.
4. `04_docking_and_multiobjective_analysis`: retained 65-target complete-case docking and integrated QED-SA-docking analysis.
5. `05_admet`: ADMET-AI inference, ADME analysis, toxicity analysis, and related figures.
6. `06_safc`: target-specific SAFC modeling, BRAF/3SKC scoring, and MD/MMGBSA follow-up records.

```text
01 benchmark targets
  -> 02 native generation workflows
  -> 03 standardized molecule records
       -> 04 docking and multiobjective analysis
       -> 05 ADMET
       -> 06 BRAF/3SKC SAFC case study
```

## Repository layout

| Path | Role |
|---|---|
| `data/` | Source or intermediate data that downstream tasks still read |
| `result/` | Analysis-level outputs that support conclusions or figures |
| `scripts/` | Existing executable code, organized by task domain |
| `config/` | Actual or authoritative configuration records |
| `figure/` | Main and supplementary figures |
| `doc/` | Public data dictionaries, methods, provenance, scientific scope, and upstream version/license records |

Only task-domain directories with real content are present. Empty placeholder
domains were not created.

## Generation workflows

The canonical harness identifiers are:

```text
pfm
moljo
flowmol
drugflow
targetdiff
flowr
pocket2mol
prexsyn
reasyn
reinvent4_mol2mol
shepherd
synformer
```

These workflows do not receive identical conditioning. FlowMol and the
ligand-only synthesis/neighborhood workflows must not be described as
protein- or pocket-conditioned. See the
[method/input matrix](scripts/02_generation_workflows/smd_generation_benchmark/docs/METHODS.md)
and [workflow mapping](doc/workflow_versions_and_repositories.tsv).

## Core indexes

- [Target index](data/01_benchmark_dataset/metadata/target_index.tsv): all 176 targets, structural assets, source cohort, current molecule-release membership, and the 5OHE special case.
- [Generation data guide](data/02_generation_workflows/README.md): separates downstream output evidence, July 2026 run metadata, and current-execution inputs.
- [Current-execution input archive](data/02_generation_workflows/current_execution_inputs_2026/README.md): 175 runnable pocket inputs plus all 176 prepared protein/ligand pairs.
- [Retained July 2026 run metadata](data/02_generation_workflows/run_records/retained_2026_runs/README.md): 2,076 attempts, contexts, explicit seeds, resource fields, and failures with method-level availability boundaries.
- [Partial workflow-target evidence](data/02_generation_workflows/run_records/workflow_target_output_evidence.tsv): 1,164 downstream workflow-target observations; this is not a native run-completion log.
- [Current molecule index](data/03_smiles_standardization_and_measurements/standardized_molecules/combined/all_12_models_generated_molecules.csv.gz): stable molecule ID, workflow, target, canonical SMILES, and provenance.
- [Generation resource summaries](result/02_generation_workflows/resource_usage/README.md): retained target/run-attempt and device/process measurement scope with explicit coverage.
- [Docking complete-case data](data/04_docking_and_multiobjective_analysis/README.md): 73,501 rows from 12 workflows over 65 common targets.
- [ADMET input data](data/05_admet/README.md): authoritative validity, unique-SMILES ADME predictions, and harmonized toxicity cohort.
- [ADMET results](result/05_admet/README.md): molecule-, target-, workflow-, endpoint-, and statistical outputs.
- [BRAF receptor selection](data/06_safc/braf_application/receptor_ensemble/receptor_selection_manifest.csv): 600 candidates, 50 selected receptors, and repository paths for the included structures.
- [Historical BRAF ExtraTrees generated-candidate scores](result/06_safc/braf_safc_scores/all_12_workflows_braf_3skc_safc_extra_trees.csv): 1,117 molecules with complete 50-conformation coverage.

## Benchmark asset verification

The uncompressed `target_assets/` tree is available locally but ignored by
Git because the cohort archives are the distributable copies.

```bash
sha256sum -c data/01_benchmark_dataset/metadata/benchmark_archive_checksums.sha256
sha256sum -c data/01_benchmark_dataset/metadata/benchmark_target_checksums.sha256
(cd data/02_generation_workflows/current_execution_inputs_2026 && sha256sum -c generation_current_inputs_2026.sha256)
```

## SAFC scope

The benchmark system is BRAF/3SKC: molecules were generated for 3SKC, while
SAFC used a receptor ensemble initialized from 2FB8, 1UWH, and 3SKC. It must
not be represented as a 3SKC-only model.

The retained BRAF label set contains 2,570 CHEMBL5145 ligands with a
source-provided binary class: 2,272 positive and 298 negative records. The
repository consumes those labels directly and does not infer a BRAF activity
cutoff from `pActivity`. Fifty receptors were selected from 600 final-window
candidates: 18 from 2FB8, 22 from 1UWH, and 10 from 3SKC. The historical ExtraTrees head achieved OOF ROC-AUC 0.9563 and PR-AUC
0.9937 under five-fold scaffold CV. These are internal model-selection
estimates, not external-test performance.

The historical table contains 1,117 scored rows from 12 workflows and 1,113 unique
canonical structures. Every row has 50-conformation coverage. Detailed
provenance, qualifications, and paths are in the
[BRAF case-study report](doc/safc_braf_case_study.md) and
[SAFC scope audit](doc/safc_status_and_scope.md).

The [post-v1 results](doc/safc_post_v1.md) include new BRAF
[candidate scores](result/06_safc/post_v1/candidates.csv) after re-docking,
[scaffold-CV results](result/06_safc/post_v1/expected/performance.csv) and a
TNIK evaluation summary. The replay script joins both rankings by molecule UID. Historical engineered-feature ExtraTrees scores
are retained under their original names, not relabeled as EquiScore.
See [backend status rules](doc/safc_backends.md).

Original MD trajectories, the 550 unselected candidate receptor structures, training
ligand PDBQTs, raw docking poses, and 46 GB of serialized training graphs are
not tracked. A 61.4 GB legacy retained bundle remains external with a recorded
SHA-256, but it is incomplete for EquiScore-TL because it lacks the 128,500
training poses. No BRAF MM/GBSA result was found. Future MM/GBSA values are
exploratory trajectory-based interaction-energy estimates, not proof of stable
binding.

## Generation, docking, and ADMET scope

The generation harness does not vendor upstream repositories or weights. Seed
2026 is the canonical default for future repository runs. The paper's retained
outputs came from native workflow runs with different workflow-specific seeds;
seed 2026 is not retroactively attributed to them. The supplied July 2026 run
bundle contains 1,056 source-explicit seed records for six methods; those are
documented as 2026 execution records and are not relabeled as exact paper-run
seeds.

Runtime and resource summaries are included with explicit measurement coverage,
but they are descriptive and not a controlled hardware-normalized speed
benchmark. The external July 2026 bundle includes raw outputs and logs for five
local methods; the other seven methods remain table/path evidence only. Missing
payloads must not be inferred from downstream molecule presence.

The docking release contains a 65-target complete-case cohort, not the full
176-target benchmark or the 97-target standardized-molecule cohort. Final
normalized, rank, threshold, Pareto, statistics, and Figure 4 assets are
included. The original docking analysis notebook was empty, and raw docking
poses/logs were not retained.

The authoritative ADME validity cohort and raw unique-SMILES predictions are
included. It establishes that the 114,426-row canonical molecule release is the
valid subset of a 114,429-row cohort containing three invalid records. Toxicity
results cover the 97-target cohort; row-level linkage status identifies records
that cannot be connected unambiguously to the current molecule index.

## Documentation

Start with:

- [Benchmark dataset](doc/benchmark_dataset.md)
- [Data dictionary](doc/data_dictionary.md)
- [Structure and data flow](doc/repository_structure_and_data_flow.md)
- [BRAF case-study report](doc/safc_braf_case_study.md)
- [SAFC scope audit](doc/safc_status_and_scope.md)
- [Upstream repository/license audit](doc/upstream_repository_audit.md)
- [Workflow version mapping](doc/workflow_versions_and_repositories.tsv)
- [External resource manifest](doc/external_large_file_manifest.tsv)

## License

- Original repository code is licensed under the
  [Apache License 2.0](LICENSE).
- Original documentation, tables, figures, analysis outputs, project-trained
  artifacts, and other data confirmed as redistributable are licensed under
  [CC BY 4.0](LICENSES/CC-BY-4.0.txt).
- Third-party datasets, structures, workflow outputs, source code, model
  weights, catalogs, and restricted assets retain their own terms and are not
  relicensed by this repository.

See [LICENSING.md](LICENSING.md),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and the
[machine-readable scope map](doc/license_scope.tsv) before redistributing mixed
data or model assets.

## Citation

**Title:** *Systematic Benchmarking of AI-Based Molecular Generation Models
for Structure-Based Drug Design*

**Authors:** Himansu Kumar¹†, Zhengxiao Yang¹†, Yankai Yu², Jianguo Wen¹,
Pora Kim¹, and Xiaobo Zhou¹*

† Himansu Kumar and Zhengxiao Yang contributed equally and share first
authorship.

¹ Center for Computational Systems Medicine, McWilliams School of Biomedical
Informatics, The University of Texas Health Science Center at Houston

² School of Computing and Artificial Intelligence, Southwest Jiaotong
University, China

*Correspondence: Xiaobo Zhou (`xiaobo.zhou@uth.tmc.edu`)*

**Preprint:** Kumar H, Yang Z, Yu Y, Wen J, Kim P, Zhou X. (2026).
*Systematic Benchmarking of AI-Based Molecular Generation Models for
Structure-Based Drug Design.* bioRxiv.
[doi:10.64898/2026.08.14.744939](https://doi.org/10.64898/2026.08.14.744939)
([version 1](https://www.biorxiv.org/content/10.64898/2026.08.14.744939v1)).

The study summary in this README was reconciled against the author manuscript
dated 2026-08-14. The title, author order, equal-contribution statement,
affiliations, and corresponding-author information were supplied by the
manuscript authors. Public preprint metadata were verified against the DOI
record on 2026-08-18. The available ORCID for Himansu Kumar is recorded in
[`CITATION.cff`](CITATION.cff); identifiers not present in the public record
remain unset. Journal-publication metadata will be added if and when available.
