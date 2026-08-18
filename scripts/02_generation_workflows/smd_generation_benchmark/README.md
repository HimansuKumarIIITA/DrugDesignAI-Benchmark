# SMD 12-Method Generation Benchmark

This repository contains portable **wrappers**, target preparation utilities, and resource logging for 12 molecular-generation methods. It intentionally does not redistribute upstream source code, model weights, benchmark structures, or licensed building-block catalogs.

## Methods

PFM, MolJO, FlowMol, DrugFlow, TargetDiff, FLOWR, Pocket2Mol, PrexSyn, ReaSyn, REINVENT4 Mol2Mol, ShEPhERD, and SynFormer.

These methods do not solve an identical task. See [docs/METHODS.md](docs/METHODS.md) before comparing their outputs.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[data]'
cp config.example.json config.json

python scripts/prepare_manifest.py \
  --targets-root data/targets \
  --pockets-root data/pockets \
  --output data/manifest.csv

smd-benchmark validate --config config.json
smd-benchmark run --config config.json --manifest data/manifest.csv \
  --method pfm --gpu 0 --num-samples 100 --dry-run
smd-benchmark run --config config.json --manifest data/manifest.csv \
  --method pfm --gpu 0 --num-samples 100
```

All paths in `config.json` are resolved relative to that file. Paths in the manifest are resolved relative to the manifest. Environment variables and `~` are expanded. This is the central portability rule; no machine-specific filesystem root is required.

## Output Contract

Each method/target directory contains:

- `run_context.json`: exact command, inputs, seed, GPU and sample count.
- `run.log`: merged upstream stdout/stderr.
- `resource_samples.csv`: sampled GPU-device and process-tree measurements.
- `.complete`: written only after a zero exit code.
- Upstream-specific model artifacts.

Each method also receives `resource_summary.csv`. GPU utilization, memory, power, and temperature are whole-device measurements; CPU and RSS are measured for the launched process tree. Do not share the measured GPU with unrelated jobs when collecting paper resource numbers.

Create a paper-oriented 12-row resource table and a provenance snapshot with:

```bash
python scripts/summarize_resources.py --output-root outputs --output reports/resources.csv
python scripts/capture_provenance.py --config config.json --output reports/provenance.json
```

## Documentation

- [Data preparation](docs/DATA_PREPARATION.md)
- [Method/task matrix](docs/METHODS.md)
- [Installation and resource setup](docs/SETUP.md)
- [Resource metrics](docs/RESOURCE_LOGGING.md)
- [Verification status](docs/VERIFICATION.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)

## Licensing

This harness needs its own license before publication. Every upstream method, checkpoint, and dataset retains its own license and citation requirements. Do not add upstream code, checkpoints, Enamine catalogs, or benchmark structures to this repository merely because a local run depends on them.
