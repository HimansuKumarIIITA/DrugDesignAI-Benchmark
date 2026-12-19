"""Strictly transfer first-model coordinates via verified docking atom correspondence."""
from pathlib import Path
import math
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
import prepare_complexes as prep


def pdbqt(path):
    labels, pos, score = [], [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("REMARK VINA RESULT:"):
            score = float(line.split()[3])
        if line.startswith(("ATOM  ", "HETATM")):
            element = prep._element_from_pdbqt(line)
            if element == "H":
                continue
            labels.append((int(line[6:11]), element, line.split()[-1]))
            pos.append([float(line[i:i+8]) for i in (30,38,46)])
    if not labels or len(set(x[0] for x in labels)) != len(labels) or not np.isfinite(pos).all():
        raise ValueError(f"Invalid first-model atoms in {path}")
    return labels, np.array(pos), score


def map_first_pose(row):
    """No matching on the docked pair's distances: intramolecular contacts can look like bonds."""
    inp, out = Path(row["ligand_pdbqt"]), Path(row["pose_pdbqt"])
    labels, original, _ = pdbqt(inp)
    labels_out, docked, score = pdbqt(out)
    if labels != labels_out:
        raise ValueError("Input and docked PDBQT atom serials or types differ")
    if score is None or not math.isclose(score, float(row["vina_score"]), abs_tol=0.00051):
        raise ValueError(f"Vina score mismatch {score} vs {row['vina_score']}")
    template = Chem.MolFromSmiles(row["canonical_smiles"])
    if template is None or template.GetNumAtoms() != len(labels):
        raise ValueError("Incompatible ligand heavy atom count")
    if row.get("ligand_sdf"):
        ligand = Chem.MolFromMolFile(str(row["ligand_sdf"]), sanitize=True, removeHs=True)
        if ligand is not None:
            # E.g. imino hydrogen on S(=N)=O survives the SDF reader's first pass.
            remove = Chem.RemoveHsParameters()
            remove.removeNontetrahedralNeighbors = True
            ligand = Chem.RemoveHs(ligand, remove)
        if ligand is None or ligand.GetNumAtoms() != len(labels):
            raise ValueError("Invalid original SDF")
        # Open Babel reorders atoms but retains the original Cartesian coordinates.
        dr = np.linalg.norm(ligand.GetConformer().GetPositions()[:, None, :] - original[None, :, :], axis=2)
        idx = dr.argmin(axis=1)
        if len(set(idx)) != len(labels) or dr.min(axis=1).max() > 0.002:
            raise ValueError("SDF-PDBQT coordinates cannot establish atom correspondence")
    else:
        ligand = Chem.MolFromPDBBlock(prep._pdbqt_first_pose_as_pdb_block(inp), sanitize=False,
                                       removeHs=False, proximityBonding=True)
        ligand = Chem.RemoveHs(ligand, sanitize=False)
        Chem.SanitizeMol(ligand)
        with rdBase.BlockLogs():
            ligand = AllChem.AssignBondOrdersFromTemplate(template, ligand)
        idx = np.arange(len(labels))
    if [a.GetSymbol() for a in ligand.GetAtoms()] != [labels[k][1] for k in idx]:
        raise ValueError("Ligand input element mapping failed")
    bond_indices = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in ligand.GetBonds()]
    def bond_lengths(x):
        return np.array([np.linalg.norm(x[idx[a]] - x[idx[b]]) for a, b in bond_indices])
    delta = float(np.max(np.abs(bond_lengths(original) - bond_lengths(docked))))
    if delta > 0.01:
        raise ValueError(f"Covalent bond length drift {delta:.5f} A")
    conformer = ligand.GetConformer()
    for k, xyz in enumerate(docked[idx]):
        conformer.SetAtomPosition(k, xyz)
    # Explicitly reconstruct E/Z from geometry before the unchanged adapter's
    # chirality-aware template check; missing stereo is never silently accepted.
    Chem.AssignStereochemistryFrom3D(ligand, replaceExistingTags=True)
    result = prep._templated_pose(row["canonical_smiles"], ligand, row["inchi_key"])
    return result, delta, score
