#!/usr/bin/env python3
"""Prepare manifest-selected receptor snapshots for ensemble docking.

This stage is intentionally limited to trajectory-derived receptors. It can
rename ambiguous cofactor residues by atom count, validate the expected
cofactor set and protein contact, and optionally align snapshots to a common
reference frame. It does not repair or parameterize input structures.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from Bio.PDB import PDBIO, PDBParser, Superimposer


ROOT = Path(__file__).resolve().parent.parent
STATE_MAP = Path(
    os.environ.get("SAFC_STATE_MAP", ROOT / "configs" / "state_map.yaml")
)
if not STATE_MAP.is_absolute():
    STATE_MAP = ROOT / STATE_MAP

with STATE_MAP.open() as handle:
    SM = yaml.safe_load(handle)

PARSER = PDBParser(QUIET=True)
REPLICA = int(os.environ.get("SAFC_REPLICA", "1"))


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def ca_atoms(structure, chain_id: str | None) -> dict[int, object]:
    atoms: dict[int, object] = {}
    for chain in structure[0]:
        if chain_id is not None and chain.id != chain_id:
            continue
        for residue in chain:
            if "CA" not in residue:
                continue
            resid = int(residue.id[1])
            if resid in atoms:
                raise ValueError(
                    f"Duplicate residue {resid}; configure an explicit alignment chain"
                )
            atoms[resid] = residue["CA"]
    return atoms


@lru_cache(maxsize=16)
def load_reference(path: str):
    return PARSER.get_structure(f"reference_{len(path)}", path)


def align_structure(structure, receptor_cfg: dict) -> float | None:
    reference_value = receptor_cfg.get("alignment_reference_pdb")
    if not reference_value:
        return None
    reference_path = repo_path(reference_value)
    if not reference_path.is_file():
        raise FileNotFoundError(f"Alignment reference not found: {reference_path}")
    reference = load_reference(str(reference_path))
    reference_chain = receptor_cfg.get("alignment_reference_chain")
    mobile_chain = receptor_cfg.get("alignment_mobile_chain")
    reference_ca = ca_atoms(reference, reference_chain)
    mobile_ca = ca_atoms(structure, mobile_chain)
    shared = sorted(set(reference_ca) & set(mobile_ca))
    if len(shared) < 3:
        raise ValueError(
            f"Only {len(shared)} shared C-alpha atoms for alignment to {reference_path}"
        )
    superimposer = Superimposer()
    superimposer.set_atoms(
        [reference_ca[resid] for resid in shared],
        [mobile_ca[resid] for resid in shared],
    )
    superimposer.apply(list(structure.get_atoms()))
    return float(superimposer.rms)


def rename_cofactors(structure, receptor_cfg: dict) -> Counter[str]:
    aliases = receptor_cfg.get("cofactor_aliases", []) or []
    alias_by_source: dict[str, dict[int, str]] = {}
    for item in aliases:
        source = str(item["source_resname"])
        atom_count = int(item["atom_count"])
        target = str(item["target_resname"])
        if len(target) > 3:
            raise ValueError(f"PDB residue name exceeds three characters: {target!r}")
        mapping = alias_by_source.setdefault(source, {})
        if atom_count in mapping:
            raise ValueError(
                f"Duplicate cofactor alias for {source} with {atom_count} atoms"
            )
        mapping[atom_count] = target

    for residue in structure[0].get_residues():
        source = str(residue.resname)
        if source not in alias_by_source:
            continue
        atom_count = len(list(residue.get_atoms()))
        target = alias_by_source[source].get(atom_count)
        if target is None:
            raise ValueError(
                f"Unrecognized {source} residue with {atom_count} atoms; "
                "add an explicit cofactor_aliases entry"
            )
        residue.resname = target

    targets = {
        str(item["target_resname"])
        for item in aliases
    }
    targets.update(
        str(name)
        for name in (receptor_cfg.get("expected_residue_counts", {}) or {})
    )
    return Counter(
        str(residue.resname)
        for residue in structure[0].get_residues()
        if str(residue.resname) in targets
    )


def validate_cofactors(structure, receptor_cfg: dict, counts: Counter[str]) -> float | None:
    expected = Counter(
        {str(name): int(count) for name, count in
         (receptor_cfg.get("expected_residue_counts", {}) or {}).items()}
    )
    if expected and counts != expected:
        raise ValueError(
            f"Cofactor residue counts differ: observed={dict(counts)}, "
            f"expected={dict(expected)}"
        )

    threshold = receptor_cfg.get("max_cofactor_protein_distance_angstrom")
    if threshold is None or not counts:
        return None
    cofactor_names = set(counts)
    protein_xyz = []
    cofactor_groups: list[np.ndarray] = []
    for residue in structure[0].get_residues():
        coords = [
            atom.coord
            for atom in residue.get_atoms()
            if not str(atom.element or atom.name[:1]).upper().startswith("H")
        ]
        if not coords:
            continue
        if str(residue.resname) in cofactor_names:
            cofactor_groups.append(np.asarray(coords, dtype=float))
        elif residue.id[0] == " ":
            protein_xyz.extend(coords)
    if not protein_xyz or len(cofactor_groups) != sum(counts.values()):
        raise ValueError("Could not identify protein and all configured cofactors")
    protein = np.asarray(protein_xyz, dtype=float)
    nearest = []
    for cofactor in cofactor_groups:
        min_distance = float("inf")
        for start in range(0, len(protein), 1024):
            block = protein[start:start + 1024]
            distances = np.linalg.norm(
                cofactor[:, None, :] - block[None, :, :], axis=2
            )
            min_distance = min(min_distance, float(distances.min()))
        nearest.append(min_distance)
    max_nearest = max(nearest)
    if not np.isfinite(max_nearest) or max_nearest > float(threshold):
        raise ValueError(
            f"Cofactor/protein nearest distance {max_nearest:.3f} A exceeds "
            f"{float(threshold):.3f} A; this suggests a PBC artifact"
        )
    return max_nearest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=ROOT / "graphs" / "manifests" / "selected_receptors.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docking" / "receptors_prepared",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=ROOT / "graphs" / "manifests" / "prepared_receptors.csv",
    )
    args = parser.parse_args()

    input_manifest = repo_path(args.input_manifest)
    output_dir = repo_path(args.output_dir)
    output_manifest = repo_path(args.output_manifest)
    selected = pd.read_csv(input_manifest)
    required = {"snapshot_id", "state_arm", "pdb_path"}
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"Selected receptor manifest lacks columns: {sorted(missing)}")
    if "selected" in selected.columns:
        selected = selected[selected["selected"].astype(bool)].copy()
    if selected.empty:
        raise ValueError("Selected receptor manifest contains no selected rows")
    if selected.duplicated(["state_arm", "snapshot_id"]).any():
        raise ValueError("Selected receptor manifest contains duplicate state/snapshot rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in selected.to_dict("records"):
        state_key = str(row["state_arm"])
        state_cfg = SM["states"].get(state_key)
        if state_cfg is None:
            raise ValueError(f"Unknown state in selected manifest: {state_key}")
        receptor_cfg = state_cfg.get("receptor", {}) or {}
        source = repo_path(row["pdb_path"])
        if not source.is_file():
            raise FileNotFoundError(source)
        structure = PARSER.get_structure(
            f"{state_key}_{row['snapshot_id']}", str(source)
        )
        alignment_rmsd = align_structure(structure, receptor_cfg)
        cofactor_counts = rename_cofactors(structure, receptor_cfg)
        max_distance = validate_cofactors(structure, receptor_cfg, cofactor_counts)

        receptor_id = f"{state_key}__rep{REPLICA}__{row['snapshot_id']}"
        output = output_dir / f"{receptor_id}.pdb"
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(output))
        if not output.is_file() or output.stat().st_size <= 100:
            raise RuntimeError(f"Failed to write receptor PDB: {output}")
        rows.append(
            {
                **row,
                "replica": REPLICA,
                "receptor_id": receptor_id,
                "source_pdb_path": portable_path(source),
                "pdb_path": portable_path(output),
                "cofactor_residue_counts": ";".join(
                    f"{name}:{count}" for name, count in sorted(cofactor_counts.items())
                ),
                "cofactor_max_nearest_protein_distance_A": max_distance,
                "alignment_rmsd_A": alignment_rmsd,
            }
        )

    prepared = pd.DataFrame(rows)
    prepared.to_csv(output_manifest, index=False)
    print(f"[prepare] Wrote {len(prepared)} receptors to {output_dir}")
    print(f"[prepare] Manifest: {output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
