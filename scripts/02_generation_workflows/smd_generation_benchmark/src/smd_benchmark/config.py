from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(path)
    config["_config_dir"] = str(path.parent)
    return config


def expand(value: str, base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = base / expanded
    return expanded.resolve()


def method_config(config: dict[str, Any], method: str) -> dict[str, Any]:
    try:
        raw = dict(config["methods"][method])
    except KeyError as exc:
        raise KeyError(f"Method '{method}' is missing from config") from exc
    base = Path(config["_config_dir"])
    for key in (
        "repo", "python", "checkpoint", "sampling_config", "training_config",
        "backbone_checkpoint", "backbone_config", "model",
        "data_dir", "gnina", "helper", "adfr_bin",
    ):
        value = raw.get(key)
        if isinstance(value, str) and value:
            raw[key] = str(expand(value, base))
    return raw
