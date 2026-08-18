#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smd_benchmark.adapters import METHODS
from smd_benchmark.config import load_config, method_config


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    rows = []
    for method in METHODS:
        cfg = method_config(config, method)
        repo = Path(cfg.get("repo", ""))
        resources = {}
        for key in ("checkpoint", "model", "sampling_config", "backbone_checkpoint", "backbone_config"):
            value = cfg.get(key)
            path = Path(value) if value else None
            if path and path.is_file():
                resources[key] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
            elif path:
                resources[key] = {"path": str(path), "exists": path.exists()}
        rows.append({
            "method": method, "repo": str(repo), "repo_exists": repo.is_dir(),
            "git_commit": git(repo, "rev-parse", "HEAD") if repo.is_dir() else "",
            "git_remote": git(repo, "remote", "get-url", "origin") if repo.is_dir() else "",
            "git_dirty": bool(git(repo, "status", "--porcelain")) if repo.is_dir() else None,
            "python": cfg.get("python", ""), "resources": resources,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"methods": rows}, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

