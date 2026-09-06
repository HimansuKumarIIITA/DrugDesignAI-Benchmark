#!/usr/bin/env python3
"""Prepare official EquiScore ligand-pocket inputs from docked complex poses.

The input is deliberately a complex manifest, not the historical handcrafted
graph manifest.  Every row must identify one ligand-receptor complex and carry
the ligand's canonical SMILES so PDBQT coordinates can be transferred onto a
trusted molecular topology.
"""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.PDB import PDBIO, PDBParser, Select
from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    adapter_source_sha256,
    atomic_json,
    load_config,
    record_path,
    repo_path,
    require_columns,
    require_reference_runtime,
    safe_identifier,
    sha256_file,
)
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

REQUIRED_COLUMNS = {
    "complex_id",
    "ligand_id",
    "receptor_id",
    "state_arm",
    "canonical_smiles",
    "inchi_key",
    "receptor_pdb",
}


@dataclass(frozen=True)
class Job:
    row: dict[str, Any]
    pose_root: str
    receptor_root: str
    output_dir: str
    cutoff: float
    resume: bool
    preprocessor_sha256: str
    runtime_versions: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--dataset-id",
        required=True,
        choices=["training", "candidates"],
        help="Keeps training and candidate caches physically separate.",
    )
    parser.add_argument(
        "--pose-root",
        default=str(REPO_ROOT),
        help="Base for relative pose_sdf/pose_pdbqt paths.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--diagnostic-id",
        help="Required with --limit/--allow-partial; isolates noncanonical outputs.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def _resolve(base: str | Path, value: object) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        raise ValueError("Complex manifests must contain relative input paths")
    root = Path(base).expanduser().resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "Complex-manifest input path escapes its supplied root"
        ) from exc
    return resolved


def _optional_text(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def _element_from_pdbqt(line: str) -> str:
    atom_type = line[77:79].strip() if len(line) >= 79 else ""
    if not atom_type:
        fields = line.split()
        atom_type = fields[-1] if fields else ""
    cleaned = "".join(character for character in atom_type if character.isalpha())
    mapping = {
        "A": "C",
        "C": "C",
        "HD": "H",
        "H": "H",
        "N": "N",
        "NA": "N",
        "NS": "N",
        "OA": "O",
        "O": "O",
        "OS": "O",
        "F": "F",
        "P": "P",
        "S": "S",
        "SA": "S",
        "Cl": "Cl",
        "CL": "Cl",
        "Br": "Br",
        "BR": "Br",
        "I": "I",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    if len(cleaned) >= 2 and cleaned[:2].title() in {"Cl", "Br", "Si"}:
        return cleaned[:2].title()
    return cleaned[:1].upper()


def _pdbqt_first_pose_as_pdb_block(path: Path) -> str:
    lines: list[str] = []
    for source in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if source.startswith("ENDMDL") and lines:
            break
        if not source.startswith(("ATOM  ", "HETATM")):
            continue
        element = _element_from_pdbqt(source)
        if not element:
            raise ValueError(f"Cannot infer element from PDBQT line in {path}")
        padded = source[:66].ljust(76)
        lines.append(f"{padded}{element:>2}")
    if not lines:
        raise ValueError(f"No atoms found in first PDBQT pose: {path}")
    return "\n".join(lines + ["END"]) + "\n"


def _pose_source(row: dict[str, Any], pose_root: Path) -> tuple[str, Path]:
    sdf_value = _optional_text(row.get("pose_sdf", ""))
    pdbqt_value = _optional_text(row.get("pose_pdbqt", ""))
    if bool(sdf_value) == bool(pdbqt_value):
        raise ValueError("Exactly one of pose_sdf and pose_pdbqt must be populated")
    kind = "sdf" if sdf_value else "pdbqt"
    path = _resolve(pose_root, sdf_value or pdbqt_value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return kind, path


def _load_coordinate_molecule(
    row: dict[str, Any], pose_root: Path
) -> tuple[Chem.Mol, Path]:
    kind, path = _pose_source(row, pose_root)
    if kind == "sdf":
        supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
        molecule = next((mol for mol in supplier if mol is not None), None)
    else:
        molecule = Chem.MolFromPDBBlock(
            _pdbqt_first_pose_as_pdb_block(path),
            sanitize=False,
            removeHs=False,
            proximityBonding=True,
        )
    if molecule is None or molecule.GetNumConformers() != 1:
        raise ValueError(f"Could not read one 3D coordinate molecule from {path}")
    return molecule, path


def _templated_pose(
    canonical_smiles: str,
    coordinate_molecule: Chem.Mol,
    expected_inchi_key: str,
) -> Chem.Mol:
    template = Chem.MolFromSmiles(canonical_smiles)
    if template is None:
        raise ValueError("canonical_smiles is not RDKit-readable")
    template = Chem.RemoveHs(template)
    observed = Chem.RemoveHs(coordinate_molecule, sanitize=False)
    try:
        Chem.SanitizeMol(observed)
    except Exception:  # noqa: BLE001 - RDKit raises several exception families
        observed.UpdatePropertyCache(strict=False)

    if template.GetNumAtoms() != observed.GetNumAtoms():
        raise ValueError(
            "Heavy-atom count mismatch between canonical SMILES and docked pose: "
            f"{template.GetNumAtoms()} != {observed.GetNumAtoms()}"
        )
    try:
        # Symmetric templates can emit one non-actionable warning per pose.
        # Silence only this local RDKit operation; all validation still runs.
        with rdBase.BlockLogs():
            assigned = AllChem.AssignBondOrdersFromTemplate(template, observed)
    except Exception as exc:
        raise ValueError(
            "Docked coordinates do not match the canonical-SMILES connectivity"
        ) from exc

    Chem.AssignAtomChiralTagsFromStructure(assigned, replaceExistingTags=True)
    Chem.AssignStereochemistry(assigned, cleanIt=True, force=True)
    match = assigned.GetSubstructMatch(template, useChirality=True)
    if len(match) != template.GetNumAtoms():
        raise ValueError("Could not map every canonical atom to docked coordinates")
    source_conformer = assigned.GetConformer()
    result = Chem.Mol(template)
    conformer = Chem.Conformer(result.GetNumAtoms())
    for template_index, observed_index in enumerate(match):
        conformer.SetAtomPosition(
            template_index, source_conformer.GetAtomPosition(observed_index)
        )
    result.RemoveAllConformers()
    result.AddConformer(conformer, assignId=True)

    coordinates = np.asarray(result.GetConformer().GetPositions(), dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Docked pose contains non-finite coordinates")
    for bond in result.GetBonds():
        distance = float(
            np.linalg.norm(
                coordinates[bond.GetBeginAtomIdx()] - coordinates[bond.GetEndAtomIdx()]
            )
        )
        if not 0.45 <= distance <= 3.0:
            raise ValueError(
                f"Implausible mapped covalent-bond length: {distance:.3f} Å"
            )

    output_smiles = Chem.MolToSmiles(result, canonical=True, isomericSmiles=True)
    reference_smiles = Chem.MolToSmiles(template, canonical=True, isomericSmiles=True)
    if output_smiles != reference_smiles:
        raise ValueError(
            "Topology or stereochemistry changed during coordinate transfer"
        )
    # InChI may infer additional, unspecified stereocenters from a 3D
    # conformer. Identity is therefore checked on the canonical annotated
    # graph after removing coordinates; specified stereochemistry was already
    # enforced during the coordinate mapping above.
    identity_graph = Chem.Mol(result)
    identity_graph.RemoveAllConformers()
    output_key = Chem.MolToInchiKey(identity_graph)
    if output_key != expected_inchi_key:
        raise ValueError(
            f"InChIKey mismatch after coordinate transfer: {output_key} != {expected_inchi_key}"
        )
    return result


class _PocketSelect(Select):
    def __init__(self, ligand_xyz: np.ndarray, cutoff: float):
        self.ligand_xyz = ligand_xyz
        self.cutoff_squared = cutoff * cutoff

    def accept_residue(self, residue: Any) -> int:
        residue_xyz = np.asarray(
            [
                atom.coord
                for atom in residue.get_atoms()
                if np.isfinite(atom.coord).all()
            ],
            dtype=float,
        )
        if residue_xyz.size == 0:
            return 0
        differences = residue_xyz[:, None, :] - self.ligand_xyz[None, :, :]
        return int(
            float(np.square(differences).sum(axis=2).min()) < self.cutoff_squared
        )


def _extract_pocket(receptor_path: Path, ligand: Chem.Mol, cutoff: float) -> Chem.Mol:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", str(receptor_path))
    output = StringIO()
    writer = PDBIO()
    writer.set_structure(structure)
    ligand_xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=float)
    writer.save(output, _PocketSelect(ligand_xyz, cutoff))
    block = output.getvalue()
    # Match the official EquiScore get_pocket.py call to MolFromPDBFile(),
    # whose RDKit default removes receptor hydrogens.
    pocket = Chem.MolFromPDBBlock(block, sanitize=True, removeHs=True)
    if pocket is None:
        metal_symbols = {"ZN", "FE", "MN", "MG", "CA", "CU", "CO", "NI"}
        filtered = []
        for line in block.splitlines():
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if element not in metal_symbols:
                filtered.append(line)
        pocket = Chem.MolFromPDBBlock(
            "\n".join(filtered) + "\n",
            sanitize=True,
            removeHs=True,
        )
    if pocket is None or pocket.GetNumAtoms() == 0 or pocket.GetNumConformers() != 1:
        raise ValueError(
            f"RDKit could not construct an 8 Å pocket from {receptor_path}"
        )
    return pocket


def _portable_output_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError as exc:
        raise ValueError(
            f"Output must be inside the repository so manifests stay portable: {path}"
        ) from exc


def _cache_is_current(
    output_path: Path,
    cache_path: Path,
    fingerprint: dict[str, Any],
) -> bool:
    if not output_path.is_file() or not cache_path.is_file():
        return False
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if any(cached.get(key) != value for key, value in fingerprint.items()):
        return False
    return cached.get("output_sha256") == sha256_file(output_path)


def _input_fingerprint(job: Job, row: dict[str, Any]) -> dict[str, Any]:
    pose_kind, pose_path = _pose_source(row, Path(job.pose_root))
    receptor_path = _resolve(job.receptor_root, row["receptor_pdb"])
    if not receptor_path.is_file():
        raise FileNotFoundError(receptor_path)
    return {
        "schema_version": 1,
        "complex_id": str(row["complex_id"]),
        "ligand_id": str(row["ligand_id"]),
        "receptor_id": str(row["receptor_id"]),
        "state_arm": str(row["state_arm"]),
        "canonical_smiles": str(row["canonical_smiles"]),
        "expected_inchi_key": _optional_text(row.get("inchi_key", "")),
        "pose_kind": pose_kind,
        "source_pose_sha256": sha256_file(pose_path),
        "receptor_sha256": sha256_file(receptor_path),
        "pocket_cutoff_angstrom": job.cutoff,
        "preprocessor_sha256": job.preprocessor_sha256,
        "runtime_versions": job.runtime_versions,
    }


def _prepare_one(job: Job) -> dict[str, Any]:
    row = dict(job.row)
    complex_id = safe_identifier(row["complex_id"], "complex_id")
    output_path = Path(job.output_dir) / f"{complex_id}.pkl"
    cache_path = output_path.with_suffix(".cache.json")
    record = {
        "complex_id": complex_id,
        "ligand_id": str(row["ligand_id"]),
        "receptor_id": str(row["receptor_id"]),
        "state_arm": str(row["state_arm"]),
        "equiscore_input": _portable_output_path(output_path),
        "status": "pending",
        "error_type": "",
        "error_message": "",
    }
    try:
        fingerprint = _input_fingerprint(job, row)
        if job.resume and _cache_is_current(output_path, cache_path, fingerprint):
            record.update(
                {
                    "status": "ready",
                    "input_sha256": sha256_file(output_path),
                    "source_pose_sha256": fingerprint["source_pose_sha256"],
                    "receptor_sha256": fingerprint["receptor_sha256"],
                }
            )
            return record
        coordinate_molecule, _pose_path = _load_coordinate_molecule(
            row, Path(job.pose_root)
        )
        expected_key = _optional_text(row["inchi_key"])
        if not expected_key:
            raise ValueError("inchi_key is required for molecular identity validation")
        ligand = _templated_pose(
            str(row["canonical_smiles"]), coordinate_molecule, expected_key
        )
        receptor_path = _resolve(job.receptor_root, row["receptor_pdb"])
        if not receptor_path.is_file():
            raise FileNotFoundError(receptor_path)
        pocket = _extract_pocket(receptor_path, ligand, job.cutoff)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{complex_id}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            pickle.dump((ligand, pocket), handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary = Path(handle.name)
        temporary.replace(output_path)
        atomic_json(
            cache_path,
            {**fingerprint, "output_sha256": sha256_file(output_path)},
        )
        record.update(
            {
                "status": "ready",
                "input_sha256": sha256_file(output_path),
                "source_pose_sha256": fingerprint["source_pose_sha256"],
                "receptor_sha256": fingerprint["receptor_sha256"],
            }
        )
    except Exception as exc:  # noqa: BLE001 - fail closed and report this complex
        record.update(
            {
                "status": "error",
                "input_sha256": "",
                "source_pose_sha256": "",
                "receptor_sha256": "",
                "error_type": type(exc).__name__,
                "error_message": str(exc).replace("\n", " ")[:1000],
            }
        )
    return record


def _validate_manifest(frame: pd.DataFrame, path: Path) -> None:
    require_columns(frame.columns, REQUIRED_COLUMNS, path)
    if "pose_sdf" not in frame and "pose_pdbqt" not in frame:
        raise ValueError(f"{path} must include pose_sdf or pose_pdbqt")
    if frame["complex_id"].astype(str).duplicated().any():
        duplicated = (
            frame.loc[frame["complex_id"].astype(str).duplicated(), "complex_id"]
            .astype(str)
            .head()
            .tolist()
        )
        raise ValueError(f"Duplicate complex_id values: {duplicated}")
    for column in REQUIRED_COLUMNS:
        if (
            frame[column].isna().any()
            or frame[column].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"{path} contains empty {column} values")


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    versions = require_reference_runtime(config)
    diagnostic_id = (
        safe_identifier(args.diagnostic_id, "diagnostic_id")
        if args.diagnostic_id
        else None
    )
    if (args.limit is not None or args.allow_partial) and diagnostic_id is None:
        raise ValueError("Limited or partial preparation requires --diagnostic-id")
    if diagnostic_id is not None and args.limit is None and not args.allow_partial:
        raise ValueError("--diagnostic-id is only for limited or partial preparation")
    manifest_path = Path(args.manifest).expanduser().resolve()
    frame = pd.read_csv(manifest_path)
    manifest_provenance_path = manifest_path.with_suffix(".provenance.json")
    if not manifest_provenance_path.is_file():
        raise FileNotFoundError("Complex-manifest provenance is required")
    manifest_provenance = json.loads(
        manifest_provenance_path.read_text(encoding="utf-8")
    )
    config_hash = sha256_file(config_path)
    expected_entity_kind = "training" if args.dataset_id == "training" else "candidate"
    adapter_hash = adapter_source_sha256()
    expected_manifest_values = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "entity_kind": expected_entity_kind,
        "config_sha256": config_hash,
        "adapter_source_sha256": adapter_hash,
        "manifest_path": record_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "rows": len(frame),
        "receptors_per_ligand": int(config["inputs"]["expected_receptors_per_ligand"]),
        "receptor_ensemble_sha256": sha256_file(
            repo_path(config["inputs"]["receptor_ensemble"])
        ),
    }
    for key, expected_value in expected_manifest_values.items():
        if manifest_provenance.get(key) != expected_value:
            raise ValueError(f"Complex-manifest provenance mismatch for {key}")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        frame = frame.iloc[: args.limit].copy()
    _validate_manifest(frame, manifest_path)

    runtime_root = repo_path(config["runtime"]["data_dir"])
    if diagnostic_id is not None:
        runtime_root = runtime_root / "diagnostics" / diagnostic_id
    default_root = runtime_root / "pockets" / args.dataset_id / "source"
    output_dir = default_root
    prepared_input_dir = _portable_output_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        Job(
            row=row._asdict(),
            pose_root=str(Path(args.pose_root).expanduser().resolve()),
            receptor_root=str(REPO_ROOT),
            output_dir=str(output_dir),
            cutoff=float(config["preprocessing"]["pocket_cutoff_angstrom"]),
            resume=args.resume,
            preprocessor_sha256=sha256_file(Path(__file__)),
            runtime_versions=versions,
        )
        for row in frame.itertuples(index=False)
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            records = list(executor.map(_prepare_one, jobs, chunksize=8))
    else:
        records = [_prepare_one(job) for job in jobs]

    report = pd.DataFrame(records)
    report_path = output_dir.parent / "prepared_complexes.csv"
    report.to_csv(report_path, index=False)
    preprocessor_hash = sha256_file(Path(__file__))
    summary = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "dataset_id": args.dataset_id,
        "diagnostic_id": diagnostic_id,
        "config": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": config_hash,
        "adapter_source_sha256": adapter_hash,
        "source_manifest": record_path(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_manifest_provenance_sha256": sha256_file(manifest_provenance_path),
        "source_manifest_rows": manifest_provenance["rows"],
        "selection_limit": args.limit,
        "report": record_path(report_path),
        "report_sha256": sha256_file(report_path),
        "prepared_input_dir": prepared_input_dir,
        "n_requested": len(report),
        "n_ready": int((report["status"] == "ready").sum()),
        "n_error": int((report["status"] == "error").sum()),
        "pocket_cutoff_angstrom": float(
            config["preprocessing"]["pocket_cutoff_angstrom"]
        ),
        "topology_source": "canonical_smiles",
        "preprocessor_sha256": preprocessor_hash,
        "runtime_versions": versions,
        "receptor_ensemble_sha256": expected_manifest_values[
            "receptor_ensemble_sha256"
        ],
    }
    atomic_json(output_dir.parent / "preparation_summary.json", summary)
    print(json.dumps(summary, indent=2))
    if summary["n_error"] and not args.allow_partial:
        raise RuntimeError(
            f"{summary['n_error']} complexes failed; see {report_path}. "
            "No failed row is silently dropped."
        )


if __name__ == "__main__":
    main()
