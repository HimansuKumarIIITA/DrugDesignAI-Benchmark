from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


REQUIRED_COLUMNS = {"target_id", "protein_path", "ligand_path", "pocket_path", "reference_smiles"}


@dataclass(frozen=True)
class Target:
    index: int
    target_id: str
    protein_path: Path | None
    ligand_path: Path | None
    pocket_path: Path | None
    reference_smiles: str
    raw: dict[str, str]


def _optional_path(value: str, base: Path) -> Path | None:
    value = value.strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_manifest(path: Path) -> list[Target]:
    path = path.expanduser().resolve()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        targets = []
        for ordinal, row in enumerate(reader, start=1):
            target_id = row["target_id"].strip()
            if not target_id:
                raise ValueError(f"Empty target_id at manifest row {ordinal + 1}")
            targets.append(Target(
                index=int(row.get("index") or ordinal),
                target_id=target_id,
                protein_path=_optional_path(row["protein_path"], path.parent),
                ligand_path=_optional_path(row["ligand_path"], path.parent),
                pocket_path=_optional_path(row["pocket_path"], path.parent),
                reference_smiles=row["reference_smiles"].strip(),
                raw=dict(row),
            ))
    return targets

