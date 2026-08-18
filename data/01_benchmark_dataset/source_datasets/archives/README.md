# Benchmark target archives

The complete 176-system benchmark is distributed as three compressed archives:

| Archive | Cohort | Systems |
|---|---|---:|
| `AlignDockBench_61_systems.tar.gz` | AlignDockBench | 61 |
| `PoseBusters_40_systems.tar.gz` | PoseBusters | 40 |
| `PLINDER_75_systems.tar.gz` | PLINDER | 75 |

## Extraction

From the repository root, run:

```bash
mkdir -p data/01_benchmark_dataset/target_assets
tar -xzf data/01_benchmark_dataset/source_datasets/archives/AlignDockBench_61_systems.tar.gz \
  -C data/01_benchmark_dataset/target_assets --strip-components=1
tar -xzf data/01_benchmark_dataset/source_datasets/archives/PoseBusters_40_systems.tar.gz \
  -C data/01_benchmark_dataset/target_assets --strip-components=1
tar -xzf data/01_benchmark_dataset/source_datasets/archives/PLINDER_75_systems.tar.gz \
  -C data/01_benchmark_dataset/target_assets --strip-components=1
```

All three archives use the top-level prefix `benchmark_targets/`; stripping that
prefix reconstructs the canonical paths referenced by `metadata/target_index.tsv`.
The resulting target directories are placed directly under:

```text
data/01_benchmark_dataset/target_assets/
```

## Integrity verification

```bash
sha256sum -c data/01_benchmark_dataset/metadata/benchmark_archive_checksums.sha256
```

The archives retain the protein structures, reference ligands, pocket-related files and metadata used as model inputs. Third-party source datasets remain subject to their original licenses and terms of use.
