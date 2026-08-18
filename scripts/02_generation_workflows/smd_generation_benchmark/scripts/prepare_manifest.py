#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def relative(path: Path | None, base: Path) -> str:
    return os.path.relpath(path.resolve(), base) if path else ""


def find_file(root: Path, names: tuple[str, ...], glob_pattern: str) -> Path | None:
    for name in names:
        candidate = root / name
        if candidate.is_file() and candidate.stat().st_size:
            return candidate
    matches = sorted(path for path in root.glob(glob_pattern) if path.is_file() and path.stat().st_size)
    return matches[0] if matches else None


def ligand_metadata(path: Path | None) -> tuple[str, tuple[float, float, float] | None, str]:
    if path is None:
        return "", None, "missing_ligand"
    try:
        from rdkit import Chem
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        molecules = [mol for mol in supplier if mol is not None]
        if not molecules:
            return "", None, "rdkit_read_failed"
        molecule = max(molecules, key=lambda mol: mol.GetNumHeavyAtoms())
        fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
        organic = [frag for frag in fragments if any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms())]
        smiles_mol = max(organic or list(fragments), key=lambda mol: mol.GetNumHeavyAtoms())
        smiles = Chem.MolToSmiles(Chem.RemoveHs(smiles_mol), canonical=True, isomericSmiles=True)
        if molecule.GetNumConformers() == 0:
            return smiles, None, "no_3d_conformer"
        conf = molecule.GetConformer()
        xyz = [(conf.GetAtomPosition(atom.GetIdx()).x, conf.GetAtomPosition(atom.GetIdx()).y,
                conf.GetAtomPosition(atom.GetIdx()).z) for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
        center = tuple(sum(point[i] for point in xyz) / len(xyz) for i in range(3))
        return smiles, center, "ready"
    except Exception as exc:
        return "", None, f"ligand_error:{type(exc).__name__}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the portable 12-method target manifest")
    parser.add_argument("--targets-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pockets-root", type=Path)
    args = parser.parse_args()
    root = args.targets_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, target_dir in enumerate(sorted(path for path in root.iterdir() if path.is_dir()), start=1):
        protein = find_file(target_dir, ("protein.pdb", "receptor.pdb"), "*.pdb")
        ligand = find_file(target_dir, ("ligand.sdf", "reference_ligand.sdf"), "*.sdf")
        if args.pockets_root:
            pockets_root = args.pockets_root.expanduser().resolve()
            target_pocket_dir = pockets_root / target_dir.name
            if target_pocket_dir.is_dir():
                pocket = find_file(target_pocket_dir, ("pocket.pdb", "protein_pocket.pdb"), "*pocket*.pdb")
            else:
                matches = sorted(pockets_root.glob(f"{target_dir.name}*norm*.pdb"))
                matches = matches or sorted(pockets_root.glob(f"{target_dir.name}*.pdb"))
                pocket = matches[0] if matches else None
        else:
            pocket = find_file(target_dir, ("pocket.pdb", "protein_pocket.pdb"), "*pocket*.pdb")
        smiles, center, ligand_status = ligand_metadata(ligand)
        if protein is None or ligand is None:
            status = "missing_structure_input"
        elif ligand_status != "ready":
            status = ligand_status
        elif pocket is None:
            status = "ready_without_pocket"
        else:
            status = "ready"
        center_values = center or ("", "", "")
        rows.append({
            "index": index, "target_id": target_dir.name,
            "protein_path": relative(protein, output.parent),
            "ligand_path": relative(ligand, output.parent),
            "pocket_path": relative(pocket, output.parent),
            "reference_smiles": smiles,
            "center_x": center_values[0], "center_y": center_values[1], "center_z": center_values[2],
            "pocket_center": ",".join(map(str, center)) if center else "", "preparation_status": status,
            "protein_available": int(protein is not None), "ligand_available": int(ligand is not None),
            "pocket_available": int(pocket is not None), "reference_smiles_available": int(bool(smiles)),
        })
    fields = ["index", "target_id", "protein_path", "ligand_path", "pocket_path", "reference_smiles",
              "center_x", "center_y", "center_z", "pocket_center", "preparation_status",
              "protein_available", "ligand_available", "pocket_available", "reference_smiles_available"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} targets to {output}")


if __name__ == "__main__":
    main()
