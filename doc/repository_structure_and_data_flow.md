# Repository structure and data flow

The repository follows six task domains. A domain appears under `data`,
`result`, `scripts`, or `config` only when real content justifies it.

## Implemented flow

```text
data/01_benchmark_dataset/target_assets + 176-target index
        +
July 2026 prepared input archive: 176 target pairs / 175 pockets
        |
        +--> scripts/02_generation_workflows/smd_generation_benchmark
        |      portable adapters; upstream code/weights external
        |             |
        |             +--> data/02_generation_workflows/run_records
        |             |      2,076 attempts / 2,071 method-target keys
        |             |
        |             +--> result/02_generation_workflows/resource_usage
        |                    2,071 latest workflow-target summaries
        |
        +--> data/03_smiles_standardization_and_measurements
               114,426 valid molecules; 97-target common release
                      |
                      +--> data/04_docking_and_multiobjective_analysis
                      |      73,501 complete cases; 65 common targets
                      |             |
                      |             +--> normalized docking, ranks,
                      |                  thresholds, Pareto and Figure 4
                      |
                      +--> data/05_admet
                      |      114,429-row validity cohort
                      |      112,035 unique-SMILES ADME predictions
                      |      113,888-row toxicity cohort
                      |             |
                      |             +--> result/05_admet and figures
                      |
                      +--> data/06_safc/braf_application/generated_candidates
                             BRAF/3SKC 1,117-row application subset
                                  +
                             2FB8 / 1UWH / 3SKC receptor ensemble
                                  |
                                  +--> 50-receptor candidate features
                                  +--> selected ExtraTrees ensemble
                                  +--> result/06_safc/braf_safc_scores
```

SAFC model development has a separate target-specific branch:

```text
2,570 BRAF labels
  + 600 candidate receptor selection records
  + training docking manifest
  + external 128,500 graph objects
        |
        +--> six classical heads + DNN reference
        +--> ExtraTrees selected (75 fitted estimators)
```

## Traceability status

- Target traceability covers all 176 systems with metadata, relative asset paths, cohorts, checksums, and archives.
- July 2026 generation traceability includes prepared inputs plus 2,076 attempt/context rows. Five local methods have complete supplied payloads in the external run bundle; seven methods have table/path evidence only. These records are not asserted to be byte-identical paper-run artifacts.
- Standardized molecule traceability covers 114,426 valid rows over the 97-target common cohort.
- Docking traceability covers 73,501 complete cases over 65 common targets; 73,455 rows link to the current molecule index and 46 retain explicit unresolved historical-ID status.
- ADME validity and prediction traceability is complete for 112,035 unique canonical SMILES; retained environment versions and endpoint mapping are recorded.
- Toxicity final tables cover 113,888 rows. Exactly 109,083 rows link to the current molecule index, and 4,805 retain explicit non-match or historical-only status.
- BRAF SAFC traceability connects labels, receptor selection, selected structures, model selection, generated inputs, feature coverage, scores, rankings, and figures.
- Raw historical docking poses/logs, per-workflow toxicity source tables, original BRAF MD trajectories, and BRAF MM/GBSA inputs/results are not part of the Git release.
