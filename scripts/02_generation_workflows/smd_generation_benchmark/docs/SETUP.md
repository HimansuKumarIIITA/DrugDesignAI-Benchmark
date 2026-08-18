# Upstream Setup

Use a separate environment for each upstream method. The top-level harness environment only needs Python; chemistry and deep-learning dependencies stay inside method environments. Clone repositories into any location, then point `config.json` to them. The example uses `upstreams/`, `environments/`, and `checkpoints/` only as local, ignored conventions.

Always record the tested commit:

```bash
git -C upstreams/REPOSITORY rev-parse HEAD
```

## PFM

Clone `kurisu92725/PFM`, build the environment from its requirements/environment, and obtain the PFM guidance checkpoint plus the position/type predictor checkpoints referenced by `training_yml`. Create a local copy of `configs/sampling.yml` and replace every checkpoint/training-config path with paths valid on your installation. The harness calls `scripts/sample_fm_single.py` with a prepared pocket and deliberately omits `--ref_ligand`.

## MolJO

Use the `MolJO` subdirectory of `AlgoMole/MolCRAFT`. Install its Docker/conda environment and place the backbone, affinity, and SA checkpoints as required by the upstream README. The local source inspected during preparation contained an absolute `work_dir`; audit your checkout and run:

```bash
python scripts/patch_moljo_portability.py --moljo-repo upstreams/MolCRAFT/MolJO
```

Set `backbone_checkpoint` to the model checkpoint whose filename includes `mol_stable` or `complete`. Set `backbone_config` to the training `config.yaml` associated with that checkpoint. The harness creates a target-local accounting tree and symlinks the checkpoint rather than copying it.

## FlowMol

Clone `Dunni3/FlowMol`, create the upstream environment, and download/configure the FlowMol3 trained model directory. It must contain `config.yaml` and `checkpoints/last.ckpt`. This is an unconditional baseline; the target protein and ligand are recorded but ignored.

## DrugFlow

Clone `LPDI-EPFL/DrugFlow`, follow its installation instructions, obtain `drugflow.ckpt`, and install/configure GNINA if desired. Set `data_dir` to DrugFlow's runtime data directory. The adapter passes full protein and reference ligand paths.

## TargetDiff

Clone `guanjq/targetdiff`, install its environment, download `pretrained_models/pretrained_diffusion.pt`, and audit `configs/sampling.yml` for local checkpoint/data paths. The adapter supplies a pre-cut pocket PDB.

## FLOWR

Clone `jule-c/flowr`, create the `environment.yml` environment, download `flowr.ckpt` from the Zenodo resource linked by the upstream README, and set `PYTHONPATH` through the harness. ADFR is needed for parts of upstream preparation/evaluation. The adapter follows the official `python -m flowr.gen.generate_from_pdb` path with full protein and ligand, a 6 A pocket cutoff, sampled molecule sizes, and valid/unique filtering.

## Pocket2Mol

Clone `pengxingang/Pocket2Mol`, install the documented environment, and download `pretrained_Pocket2Mol.pt`. The harness writes a target-local sampling YAML and passes the ligand heavy-atom centroid plus a 23 A box. Some checkouts use a no-pool helper such as `sample_for_pdb_no_pt.py`; set `sample_script` to the file present in your tested checkout.

## PrexSyn

Clone `luost26/prexsyn` and follow its current documentation. Install the PrexSyn engine and third-party package, then download `v1_converted.ckpt` and associated resources from the upstream data/weights release. The harness runs `python -m prexsyn.applications.analog` with 100 requested samples by default.

## ReaSyn

Clone `NVIDIA-BioNeMo/ReaSyn`, create `env.yml`, obtain `model.ckpt`, and prepare the reaction-template/building-block index exactly as documented. Enamine US Stock data is licensed and must be obtained separately; do not publish it in this harness. The official runner is normally `scripts/sample.py`. If reproducing a previously patched `run_sample_patched.py`, record and publish that patch rather than silently changing `runner`.

The example retains `reward_model = "jnk3"` because that was used in the inspected local benchmark. It is not protein-target conditioning and should be removed or changed if the intended protocol is pure reconstruction.

## REINVENT4 Mol2Mol

Clone `MolecularAI/REINVENT4`, install with its `install.py` (or `uv`), and download the public Mol2Mol prior from the Zenodo collection linked by the upstream README. The harness generates one target-local sampling TOML and requests 100 outputs from one reference SMILES. Set `strategy` and the exact prior variant in the paper; medium-similarity is the example.

## ShEPhERD

Clone `coleygroup/shepherd`, create the pinned environment, and download `x1x3x4_diffusion_mosesaq_20240824_submission.ckpt`. `helpers/shepherd_generate.py` follows the official conditional notebook: it constructs molecular surface/electrostatics/pharmacophores from the reference 3D ligand and inpaints x3/x4 while generating x1. It keeps all raw samples in `samples.pkl`, writes valid unique molecules to `generated.sdf`, and records failed/duplicate conversion attempts in `invalid_summary.tsv`.

ShEPhERD is ligand-profile conditioned and has no protein knowledge. `steps` is retained as protocol metadata; the actual diffusion schedule comes from the checkpoint.

## SynFormer

Clone `wenhao-gao/synformer`, create `env.yml`, download the trained checkpoint and the required `fpindex.pkl`/`matrix.pkl`, and respect the Enamine catalog terms described upstream. Set `sample_script` to `sample.py` or `scripts/sample.py` according to the pinned checkout. The example uses search width 64, exhaustiveness 100, and a 30-minute per-input internal time limit.

