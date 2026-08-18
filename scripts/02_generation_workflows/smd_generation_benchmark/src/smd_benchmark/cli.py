from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .adapters import METHODS
from .config import expand, load_config, method_config
from .manifest import load_manifest
from .runner import run_target


MACHINE_ROOTS = tuple(f"{os.sep}{name}{os.sep}" for name in ("data", "home"))


def validate_method(config: dict, method: str) -> list[str]:
    cfg = method_config(config, method)
    issues = []
    repo = Path(cfg.get("repo", ""))
    if not repo.is_dir():
        issues.append(f"repo not found: {repo}")
    python = Path(cfg.get("python", ""))
    if cfg.get("python") and not python.is_file():
        issues.append(f"python not found: {python}")
    for key in ("checkpoint", "model", "sampling_config", "backbone_checkpoint", "backbone_config"):
        value = cfg.get(key)
        if value and not Path(value).exists():
            issues.append(f"{key} not found: {value}")
    repo_files = {
        "pfm": "scripts/sample_fm_single.py", "moljo": "sample_for_pocket_guided.py",
        "flowmol": "test.py", "drugflow": "src/generate.py",
        "targetdiff": "scripts/sample_for_pocket.py", "flowr": "flowr/gen/generate_from_pdb.py",
        "pocket2mol": str(cfg.get("sample_script", "sample_for_pdb.py")),
        "reasyn": str(cfg.get("runner", "scripts/sample.py")),
        "synformer": str(cfg.get("sample_script", "sample.py")),
    }
    relative_script = repo_files.get(method)
    if relative_script and not (repo / relative_script).is_file():
        issues.append(f"upstream entry point not found: {repo / relative_script}")
    for key in ("sampling_config", "backbone_config"):
        value = cfg.get(key)
        if not value or not Path(value).is_file():
            continue
        text = Path(value).read_text(encoding="utf-8", errors="replace")
        if any(root in text for root in MACHINE_ROOTS):
            issues.append(f"{key} still contains an absolute machine path: {value}")
    if method == "moljo":
        source = repo / "sample_for_pocket_guided.py"
        if source.is_file():
            text = source.read_text(encoding="utf-8", errors="replace")
            hardcoded = [line for line in text.splitlines() if line.strip().startswith("work_dir =") and
                         any(root in line for root in MACHINE_ROOTS)]
            if hardcoded:
                issues.append("MolJO sampling still has a hard-coded work_dir; run patch_moljo_portability.py")
    return issues


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="smd-benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the 12 method identifiers")
    validate = sub.add_parser("validate", help="Check configured repositories and resources")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--method", choices=METHODS)
    run = sub.add_parser("run", help="Run one method sequentially over the manifest")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--method", required=True, choices=METHODS)
    run.add_argument("--output-root", type=Path)
    run.add_argument("--num-samples", type=int)
    run.add_argument("--gpu", type=int)
    run.add_argument("--start-index", type=int, default=1)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "list":
        print("\n".join(METHODS))
        return
    config = load_config(args.config)
    if args.command == "validate":
        selected = [args.method] if args.method else list(METHODS)
        failed = False
        for method in selected:
            issues = validate_method(config, method)
            print(f"{method}: {'READY' if not issues else 'NEEDS_SETUP'}")
            for issue in issues:
                print(f"  - {issue}")
            failed = failed or bool(issues)
        raise SystemExit(1 if failed else 0)

    targets = load_manifest(args.manifest)
    benchmark = config.get("benchmark", {})
    output_root = (args.output_root.expanduser().resolve() if args.output_root else
                   expand(str(benchmark.get("output_root", "outputs")), Path(config["_config_dir"])))
    num_samples = args.num_samples or int(benchmark.get("num_samples", 100))
    gpu_id = args.gpu if args.gpu is not None else int(benchmark.get("gpu_id", 0))
    interval = float(benchmark.get("monitor_interval_sec", 5))
    selected = [target for target in targets if target.index >= args.start_index]
    if args.limit:
        selected = selected[:args.limit]
    project_root = Path(__file__).resolve().parents[2]
    failures = 0
    for target in selected:
        seed = int(benchmark.get("base_seed", 2026)) + target.index - 1
        try:
            result = run_target(project_root, config, args.method, target, output_root,
                                num_samples, seed, gpu_id, interval, args.dry_run)
            print(json.dumps(result, default=str))
            failures += str(result.get("status", "")).startswith("failed")
        except Exception as exc:
            failures += 1
            print(f"[{target.target_id}] setup failed: {exc}", file=sys.stderr)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
