from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import Target


METHODS = (
    "pfm", "moljo", "flowmol", "drugflow", "targetdiff", "flowr",
    "pocket2mol", "prexsyn", "reasyn", "reinvent4_mol2mol", "shepherd", "synformer",
)


@dataclass
class RunContext:
    method: str
    target: Target
    output_dir: Path
    num_samples: int
    seed: int
    gpu_id: int
    config: dict[str, Any]
    project_root: Path
    dry_run: bool = False


def _need(path: Path | None, label: str) -> str:
    if path is None:
        raise ValueError(f"{label} is required")
    return str(path)


def _python(cfg: dict[str, Any]) -> str:
    return str(cfg.get("python") or "python")


def _repo(cfg: dict[str, Any]) -> Path:
    return Path(str(cfg["repo"]))


def _extra(cfg: dict[str, Any]) -> list[str]:
    return [str(item) for item in cfg.get("extra_args", [])]


def _repo_file(repo: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else repo / path)


def _write_smiles_input(ctx: RunContext, suffix: str = ".smi") -> Path:
    if not ctx.target.reference_smiles:
        raise ValueError("reference_smiles is required")
    path = ctx.output_dir / f"input{suffix}"
    if suffix == ".csv":
        path.write_text(f'smiles,molecule_id,target_id\n"{ctx.target.reference_smiles}","{ctx.target.target_id}","{ctx.target.target_id}"\n', encoding="utf-8")
    else:
        path.write_text(ctx.target.reference_smiles + "\n", encoding="utf-8")
    return path


def _moljo_runtime_config(source: Path, destination: Path, output: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    result: list[str] = []
    in_accounting = False
    inserted = False
    for line in lines:
        if line.startswith("accounting:"):
            in_accounting = True
            result.extend([
                "accounting:",
                f"  logdir: {output}",
                f"  dump_config_path: {output / 'config.yaml'}",
                f"  wandb_logdir: {output}",
                f"  checkpoint_dir: {output / 'checkpoints'}",
                f"  generated_mol_dir: {output / 'generated_mol'}",
                f"  test_outputs_dir: {output / 'test_outputs'}",
            ])
            inserted = True
            continue
        if in_accounting and line.startswith("data:"):
            in_accounting = False
        if not in_accounting:
            result.append(line)
    if not inserted:
        raise ValueError(f"Could not find accounting section in {source}")
    destination.write_text("\n".join(result) + "\n", encoding="utf-8")


def prepare(ctx: RunContext) -> None:
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = ctx.config
    if ctx.method == "moljo" and not ctx.dry_run:
        runtime = ctx.output_dir / "sampling_runtime.yaml"
        _moljo_runtime_config(Path(cfg["sampling_config"]), runtime, ctx.output_dir)
        shutil.copy2(cfg["backbone_config"], ctx.output_dir / "config.yaml")
        checkpoints = ctx.output_dir / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        link = checkpoints / Path(cfg["backbone_checkpoint"]).name
        if not link.exists():
            link.symlink_to(Path(cfg["backbone_checkpoint"]).resolve())
    elif ctx.method == "pocket2mol":
        runtime = ctx.output_dir / "sampling_runtime.yml"
        runtime.write_text(
            "model:\n"
            f"  checkpoint: {cfg['checkpoint']}\n"
            "sample:\n"
            f"  seed: {ctx.seed}\n  num_samples: {ctx.num_samples}\n"
            f"  beam_size: {int(cfg.get('beam_size', 300))}\n"
            f"  max_steps: {int(cfg.get('max_steps', 50))}\n"
            "  threshold:\n    focal_threshold: 0.5\n    pos_threshold: 0.25\n"
            "    element_threshold: 0.3\n    hasatom_threshold: 0.6\n    bond_threshold: 0.4\n",
            encoding="utf-8",
        )


def command(ctx: RunContext) -> tuple[list[str], Path, dict[str, str]]:
    cfg, target, out = ctx.config, ctx.target, ctx.output_dir
    py, repo = _python(cfg), _repo(cfg)
    env = {
        "CUDA_VISIBLE_DEVICES": str(ctx.gpu_id),
        "PYTHONPATH": str(repo) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONNOUSERSITE": str(cfg.get("python_no_user_site", "1")),
    }

    if ctx.method == "pfm":
        cmd = [py, "scripts/sample_fm_single.py", "--pdb", _need(target.pocket_path, "pocket_path"),
               "--config", cfg["sampling_config"], "--result_path", str(out),
               "--num_samples", str(ctx.num_samples), "--device", "cuda:0",
               "--seed", str(ctx.seed), "--sampler", str(cfg.get("sampler", "guidance"))]
    elif ctx.method == "moljo":
        cmd = [py, "sample_for_pocket_guided.py", "--config_file", str(out / "sampling_runtime.yaml"),
               "--protein_path", _need(target.protein_path, "protein_path"),
               "--ligand_path", _need(target.ligand_path, "ligand_path"),
               "--objective", str(cfg.get("objective", "vina_sa")), "--num_samples", str(ctx.num_samples),
               "--sample_steps", str(cfg.get("sample_steps", 200)), "--sample_num_atoms", str(cfg.get("sample_num_atoms", "prior")),
               "--pos_grad_weight", str(cfg.get("pos_grad_weight", 50)), "--type_grad_weight", str(cfg.get("type_grad_weight", 50)),
               "--guide_mode", str(cfg.get("guide_mode", "param_naive")), "--seed", str(ctx.seed), "--no_wandb"]
    elif ctx.method == "flowmol":
        cmd = [py, "test.py", "--model_dir", cfg["model"], "--n_mols", str(ctx.num_samples),
               "--n_timesteps", str(cfg.get("n_timesteps", 250)), "--max_batch_size", str(cfg.get("batch_size", 100)),
               "--output_file", str(out / "samples.sdf"), "--seed", str(ctx.seed)]
        env["DGLBACKEND"] = "pytorch"
    elif ctx.method == "drugflow":
        cmd = [py, "src/generate.py", "--protein", _need(target.protein_path, "protein_path"),
               "--ref_ligand", _need(target.ligand_path, "ligand_path"), "--checkpoint", cfg["checkpoint"],
               "--output", str(out / "samples.sdf"), "--n_samples", str(ctx.num_samples),
               "--batch_size", str(cfg.get("batch_size", 32)), "--pocket_distance_cutoff", str(cfg.get("pocket_cutoff", 8.0)),
               "--datadir", cfg["data_dir"], "--seed", str(ctx.seed), "--device", "cuda:0"]
        if cfg.get("gnina"):
            cmd += ["--gnina", cfg["gnina"]]
    elif ctx.method == "targetdiff":
        cmd = [py, "scripts/sample_for_pocket.py", cfg["sampling_config"],
               "--pdb_path", _need(target.pocket_path, "pocket_path"), "--device", "cuda:0",
               "--batch_size", str(cfg.get("batch_size", ctx.num_samples)), "--result_path", str(out),
               "--num_samples", str(ctx.num_samples)]
    elif ctx.method == "flowr":
        cmd = [py, "-m", "flowr.gen.generate_from_pdb", "--pdb_file", _need(target.protein_path, "protein_path"),
               "--ligand_file", _need(target.ligand_path, "ligand_path"), "--cut_pocket", "--pocket_cutoff", str(cfg.get("pocket_cutoff", 6)),
               "--gpus", "1", "--batch_cost", str(cfg.get("batch_cost", 100)), "--arch", "pocket", "--pocket_type", "holo",
               "--ckpt_path", cfg["checkpoint"], "--save_dir", str(out), "--max_sample_iter", str(cfg.get("max_sample_iter", 20)),
               "--sample_n_molecules_per_target", str(ctx.num_samples), "--categorical_strategy", "uniform-sample", "--filter_valid_unique", "--sample_mol_sizes"]
    elif ctx.method == "pocket2mol":
        center = target.raw.get("pocket_center", "").strip()
        if not center:
            center = ",".join(target.raw.get(key, "") for key in ("center_x", "center_y", "center_z"))
        if not center.strip(","):
            raise ValueError("Pocket2Mol requires pocket_center or center_x/center_y/center_z")
        cmd = [py, _repo_file(repo, str(cfg.get("sample_script", "sample_for_pdb.py"))), "--pdb_path", _need(target.protein_path, "protein_path"),
               "--center", center, "--bbox_size", str(cfg.get("bbox_size", 23.0)),
               "--config", str(out / "sampling_runtime.yml"), "--device", "cuda", "--outdir", str(out / "samples")]
    elif ctx.method == "prexsyn":
        inp = _write_smiles_input(ctx, ".csv")
        cmd = [py, "-m", "prexsyn.applications.analog", "--model", cfg["model"], "-i", str(inp),
               "-o", str(out / "samples.pkl"), "--max-length", str(cfg.get("max_length", 16)),
               "--num-samples", str(ctx.num_samples), "--device", "cuda"]
    elif ctx.method == "reasyn":
        if not target.reference_smiles:
            raise ValueError("reference_smiles is required")
        inp = out / "input.smi"
        inp.write_text(f"SMILES NAME\n{target.reference_smiles} {target.target_id}\n", encoding="utf-8")
        cmd = [py, _repo_file(repo, str(cfg.get("runner", "scripts/sample.py"))), "-m", cfg["model"], "-i", str(inp),
               "-o", str(out / "samples.csv"), "--exhaustiveness", str(cfg.get("exhaustiveness", ctx.num_samples))]
        if cfg.get("reward_model"):
            cmd += ["--reward_model", str(cfg["reward_model"])]
    elif ctx.method == "reinvent4_mol2mol":
        inp = _write_smiles_input(ctx)
        runtime = out / "sampling.toml"
        runtime.write_text(
            'run_type = "sampling"\ndevice = "cuda:0"\n[parameters]\n'
            f'model_file = {json.dumps(cfg["model"])}\nsmiles_file = {json.dumps(str(inp))}\n'
            f'sample_strategy = {json.dumps(str(cfg.get("strategy", "multinomial")))}\n'
            f'temperature = {float(cfg.get("temperature", 1.0))}\noutput_file = {json.dumps(str(out / "samples.csv"))}\n'
            f'num_smiles = {ctx.num_samples}\nunique_molecules = false\nrandomize_smiles = true\n', encoding="utf-8")
        executable = str(cfg.get("executable") or "")
        cmd = [executable, str(runtime)] if executable else [py, "-m", "reinvent", str(runtime)]
    elif ctx.method == "shepherd":
        helper = Path(str(cfg.get("helper") or ctx.project_root / "helpers/shepherd_generate.py"))
        cmd = [py, str(helper), "--repo", str(repo), "--checkpoint", cfg["checkpoint"],
               "--ligand", _need(target.ligand_path, "ligand_path"), "--output", str(out / "samples.pkl"),
               "--num-samples", str(ctx.num_samples), "--batch-size", str(cfg.get("batch_size", 10)),
               "--steps", str(cfg.get("steps", 400)), "--seed", str(ctx.seed)]
    elif ctx.method == "synformer":
        inp = _write_smiles_input(ctx, ".csv")
        cmd = [py, _repo_file(repo, str(cfg.get("sample_script", "sample.py"))), "--model-path", cfg["model"],
               "--input", str(inp), "--output", str(out / "samples.csv"),
               "--search-width", str(cfg.get("search_width", 64)), "--exhaustiveness", str(cfg.get("exhaustiveness", 100)),
               "--num-gpus", "1", "--num-workers-per-gpu", "1", "--time-limit", str(cfg.get("time_limit", 1800))]
    else:
        raise KeyError(ctx.method)
    return cmd + _extra(cfg), repo, env


def safe_target_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
