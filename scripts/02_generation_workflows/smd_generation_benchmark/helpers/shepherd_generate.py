#!/usr/bin/env python3
"""Reference-profile conditional ShEPhERD generation for one ligand.

This helper imports the official ShEPhERD repository at runtime. It does not
vendor model code or weights. Raw samples are retained even when RDKit cannot
recover a chemically valid molecule.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import random
import sys
from copy import deepcopy
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--ligand", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Raw pickle output")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--steps", type=int, default=400, help="Recorded protocol value; schedule is stored in checkpoint")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-attempt-factor", type=float, default=3.0)
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()
    os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo / "model"), str(repo / "model/equiformer_v2")]

    import numpy as np
    import torch
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds

    from datasets import get_atomic_partial_charges
    from inference import inference_sample
    from lightning_module import LightningModule
    from shepherd_score_utils.conformer_generation import update_mol_coordinates
    from shepherd_score_utils.generate_point_cloud import (
        get_atomic_vdw_radii,
        get_electrostatics_given_point_charges,
        get_molecular_surface,
    )
    from shepherd_score_utils.pharm_utils.pharmacophore import get_pharmacophores

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    supplier = Chem.SDMolSupplier(str(args.ligand.resolve()), removeHs=False, sanitize=True)
    mol = next((item for item in supplier if item is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Could not read a 3D reference ligand from {args.ligand}")
    if not any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
        mol = Chem.AddHs(mol, addCoords=True)
    charges = get_atomic_partial_charges(mol)
    coordinates = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    coordinates -= coordinates.mean(axis=0)
    mol = update_mol_coordinates(mol, coordinates)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightningModule.load_from_checkpoint(str(args.checkpoint.resolve()), map_location=device)
    model.to(device)
    model.model.device = device
    model.eval()
    params = model.params

    centers = np.asarray(mol.GetConformer().GetPositions())
    surface = get_molecular_surface(
        centers, get_atomic_vdw_radii(mol), params["dataset"]["x3"]["num_points"],
        probe_radius=params["dataset"]["probe_radius"], num_samples_per_atom=20,
    )
    pharm_types, pharm_pos, pharm_direction = get_pharmacophores(
        mol, multi_vector=params["dataset"]["x4"]["multivectors"],
        check_access=params["dataset"]["x4"]["check_accessibility"],
    )
    electrostatics = get_electrostatics_given_point_charges(charges, centers, surface)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output.parent / "generated.sdf"))
    raw_samples: list[dict] = []
    valid_smiles: set[str] = set()
    invalid_rows: list[dict[str, object]] = []
    reference_atoms = mol.GetNumAtoms()
    atom_counts = list(range(max(5, reference_atoms - 12), reference_atoms + 13))
    max_raw = max(args.num_samples, math.ceil(args.num_samples * args.max_attempt_factor))

    def recover(sample: dict, sample_index: int):
        atoms = sample["x1"]["atoms"]
        positions = sample["x1"]["positions"]
        xyz = f"{len(atoms)}\n{sample_index}\n" + "".join(
            f"{Chem.Atom(int(atom)).GetSymbol()} {float(pos[0]):.6f} {float(pos[1]):.6f} {float(pos[2]):.6f}\n"
            for atom, pos in zip(atoms, positions)
        )
        base = Chem.MolFromXYZBlock(xyz)
        if base is None:
            return None, "xyz_parse_failed", ""
        last_error = "bond_inference_failed"
        for charge in (0, 1, -1, 2, -2):
            candidate = deepcopy(base)
            try:
                rdDetermineBonds.DetermineBonds(candidate, charge=charge, embedChiral=True)
                if sum(atom.GetNumRadicalElectrons() for atom in candidate.GetAtoms()):
                    raise ValueError("radical_electrons")
                Chem.SanitizeMol(candidate)
                smiles = Chem.MolToSmiles(Chem.RemoveHs(candidate), canonical=True, isomericSmiles=True)
                return candidate, "", smiles
            except Exception as exc:
                last_error = f"{type(exc).__name__}:{exc}"
        partial_smiles = ""
        try:
            partial_smiles = Chem.MolToSmiles(base, canonical=False)
        except Exception:
            pass
        return None, last_error, partial_smiles

    batch_index = 0
    with torch.no_grad():
        while len(valid_smiles) < args.num_samples and len(raw_samples) < max_raw:
            size = min(args.batch_size, max_raw - len(raw_samples))
            n_atoms = atom_counts[batch_index % len(atom_counts)]
            batch_index += 1
            batch = inference_sample(
                model, batch_size=size, N_x1=n_atoms, N_x4=len(pharm_types), unconditional=False,
                prior_noise_scale=1.0, denoising_noise_scale=1.0,
                inject_noise_at_ts=[], inject_noise_scales=[], harmonize=False,
                harmonize_ts=[], harmonize_jumps=[], inpaint_x2_pos=False,
                inpaint_x3_pos=True, inpaint_x3_x=True, inpaint_x4_pos=True,
                inpaint_x4_direction=True, inpaint_x4_type=True,
                stop_inpainting_at_time_x2=0.0, add_noise_to_inpainted_x2_pos=0.0,
                stop_inpainting_at_time_x3=0.0, add_noise_to_inpainted_x3_pos=0.0,
                add_noise_to_inpainted_x3_x=0.0, stop_inpainting_at_time_x4=0.0,
                add_noise_to_inpainted_x4_pos=0.0, add_noise_to_inpainted_x4_direction=0.0,
                add_noise_to_inpainted_x4_type=0.0, center_of_mass=np.zeros(3),
                surface=surface, electrostatics=electrostatics, pharm_types=pharm_types,
                pharm_pos=pharm_pos, pharm_direction=pharm_direction,
            )
            for sample in batch:
                sample_index = len(raw_samples) + 1
                raw_samples.append(sample)
                recovered, reason, smiles = recover(sample, sample_index)
                if recovered is None:
                    invalid_rows.append({"sample_index": sample_index, "reason": reason, "smiles_if_convertible": smiles})
                    continue
                if smiles in valid_smiles:
                    invalid_rows.append({"sample_index": sample_index, "reason": "duplicate_valid_smiles", "smiles_if_convertible": smiles})
                    continue
                valid_smiles.add(smiles)
                recovered.SetProp("sample_index", str(sample_index))
                writer.write(recovered)
                if len(valid_smiles) >= args.num_samples:
                    break
    writer.close()

    payload = {
        "reference_molblock": Chem.MolToMolBlock(mol), "reference_charges": charges,
        "surface": surface, "electrostatics": electrostatics,
        "pharm_types": pharm_types, "pharm_pos": pharm_pos,
        "pharm_direction": pharm_direction, "raw_samples": raw_samples,
        "protocol_steps": args.steps, "seed": args.seed,
    }
    with output.open("wb") as handle:
        pickle.dump(payload, handle)
    with (output.parent / "generated_smiles.tsv").open("w", newline="", encoding="utf-8") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(["rank", "smiles"])
        table.writerows(enumerate(valid_smiles, start=1))
    with (output.parent / "invalid_summary.tsv").open("w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, fieldnames=["sample_index", "reason", "smiles_if_convertible"], delimiter="\t")
        table.writeheader()
        table.writerows(invalid_rows)
    with (output.parent / "reference_profile.pkl").open("wb") as handle:
        pickle.dump({key: payload[key] for key in ("reference_molblock", "reference_charges", "surface", "electrostatics", "pharm_types", "pharm_pos", "pharm_direction")}, handle)
    print(f"raw={len(raw_samples)} valid_unique={len(valid_smiles)} invalid_or_duplicate={len(invalid_rows)}")
    if len(valid_smiles) < args.num_samples:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

