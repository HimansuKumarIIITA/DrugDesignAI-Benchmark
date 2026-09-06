# Licensing

DrugDesignAI-Benchmark uses a layered licensing model. Inclusion in this
repository does not imply that every file is covered by one repository-wide
license.

## Original code: Apache License 2.0

Original software code created for this repository is licensed under the
[Apache License 2.0](LICENSE). This includes the benchmark's original Python
and shell code, adapters, analysis scripts, tests, and executable configuration
unless a file carries a different notice.

SPDX identifier: `Apache-2.0`.

## Original documentation and redistributable research material: CC BY 4.0

Original documentation, figures, annotations, tables, analysis results, and
research data for which the project has redistribution authority are licensed
under the [Creative Commons Attribution 4.0 International Public License](LICENSES/CC-BY-4.0.txt).
This category also includes project-trained model artifacts where they do not
embed third-party material subject to different terms.

SPDX identifier: `CC-BY-4.0`.

Preferred attribution for the public bioRxiv v1 manuscript:

> Himansu Kumar, Zhengxiao Yang, Yankai Yu, Jianguo Wen, Pora Kim, and Xiaobo
> Zhou, *Systematic Benchmarking of AI-Based Molecular Generation Models for
> Structure-Based Drug Design*, bioRxiv (2026),
> doi:10.64898/2026.08.14.744939, together with the DrugDesignAI-Benchmark
> repository release/version used.

Himansu Kumar and Zhengxiao Yang contributed equally and share first
authorship.

See the [bioRxiv record](https://www.biorxiv.org/content/10.64898/2026.08.14.744939v1).
The repository's CC BY 4.0 grant does not relicense the bioRxiv manuscript;
the preprint remains governed by the terms displayed on its bioRxiv record.
For repository material that is CC BY 4.0, users must identify changes and
link to the license.

## Third-party and mixed-origin material

Third-party datasets, structures, generated outputs, model weights, source
code, copied configuration fragments, and restricted assets are not
relicensed by `LICENSE` or CC BY 4.0. They remain subject to their original
licenses, terms of use, attribution requirements, and redistribution limits.
An adjacent file notice or source-specific license always overrides the
defaults above for that material.

Important mixed-origin categories include:

- source benchmark structures and annotations from AlignDockBench,
  PoseBusters, PLINDER, PDB-linked sources, and their upstream dependencies;
- ChEMBL-derived ligand/activity records and source-provided labels;
- raw or processed outputs produced with the twelve third-party molecular
  generation workflows;
- ADMET-AI runtime/model assets and other upstream prediction software;
- upstream pretrained checkpoints, building-block catalogs, indices, and
  runtime environments;
- Vina-GPU and any other third-party tools retained only in an external or held
  archive.

Where redistribution authority is unknown or no upstream license was detected,
the material must be treated as not redistributable until permission or an
applicable license is established. Local availability is not evidence of such
permission.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), the
[upstream audit](doc/upstream_repository_audit.md), and the machine-readable
[license scope map](doc/license_scope.tsv).

## Scope rule

The scope map records defaults, not a legal reclassification of source assets.
When a file combines original and third-party content, only the project's
licensable original contribution is offered under the stated repository
license. Rights in the underlying third-party content are unchanged.
