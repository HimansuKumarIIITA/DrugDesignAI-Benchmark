#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove the known absolute work_dir from MolJO sampling")
    parser.add_argument("--moljo-repo", required=True, type=Path)
    args = parser.parse_args()
    path = args.moljo_repo.expanduser().resolve() / "sample_for_pocket_guided.py"
    text = path.read_text(encoding="utf-8")
    machine_root = f"{os.sep}{'data'}{os.sep}"
    old_lines = [line for line in text.splitlines() if line.strip().startswith("work_dir =") and machine_root in line]
    if not old_lines:
        print(f"No known absolute work_dir remains in {path}")
        return
    for old in old_lines:
        indent = old[: len(old) - len(old.lstrip())]
        text = text.replace(old, indent + "work_dir = os.path.dirname(os.path.abspath(__file__))")
    path.write_text(text, encoding="utf-8")
    print(f"Patched {path}")


if __name__ == "__main__":
    main()

