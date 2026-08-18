#!/usr/bin/env python3
"""
build_complex_features.py
---------------------------
Build protein–ligand complex feature vectors from docking results.

This is the graph-construction layer in the docking pipeline.
For each (ligand, receptor) pair in the complex manifest, we produce a
128-dimensional feature vector that captures:

  [0:64]   Ligand Morgan fingerprint (ECFP-4, nBits=64, from SMILES)
  [64:112] Pocket–ligand contact fingerprint
              6 pocket-atom element categories × 8 distance shells → 48 bins
              Each bin = count of pocket heavy atoms in that (type, dist) cell
  [112:128] Scoring & geometric descriptors (16 scalars)
              Vina score, ligand MW/HBD/HBA/nHeavy/logP, pocket size,
              pocket volume proxy, optional state metrics, lig–box-ctr dist

The raw graph structure (node features + distance matrix) is also saved for
optional downstream GNN training.

Usage:
  python workflow/build_complex_features.py [--manifest docking/results/complex_manifest.csv]
                                            [--max-workers 8]
                                            [--limit N]
"""

import argparse
import os
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from tqdm import tqdm

ROOT          = Path(__file__).resolve().parent.parent
CFG_PATH      = ROOT / "configs" / "config.yaml"
STATE_MAP     = Path(os.environ.get("SAFC_STATE_MAP", ROOT / "configs" / "state_map.yaml"))
if not STATE_MAP.is_absolute():
    STATE_MAP = ROOT / STATE_MAP
GRAPH_DIR     = ROOT / "graphs" / "graph_inputs"
MANIFEST_DIR  = ROOT / "graphs" / "manifests"
BOX_FILE      = Path(os.environ.get("SAFC_BOX_FILE", ROOT / "docking" / "box_center.txt"))
INTERNAL_CSV  = ROOT / "data" / "processed" / "ligand_internal.csv"

with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)
with open(STATE_MAP) as f:
    SM  = yaml.safe_load(f)

PATHS = CFG.get("paths", {})
INTERNAL_CSV = ROOT / PATHS.get("ligand_internal_csv", "data/processed/ligand_internal.csv")
PRIMARY_DISTANCE = SM.get("state_metrics", {}).get("primary_distance", {})
SECONDARY_LOOP = SM.get("state_metrics", {}).get("secondary_loop", {})
POCKET_RESIDS = [int(resid) for resid in SM.get("pocket_resids", [])]
FEATURE_HETERO_RESNAMES = {str(name) for name in SM.get("feature_hetero_resnames", [])}

TRIPLE_COLUMNS = ["inchikey", "receptor", "state_arm"]
GRAPH_TRIPLE_COLUMNS = ["ligand_id", "receptor_id", "state_arm"]
BOX_COLUMNS = [
    "box_cx", "box_cy", "box_cz",
    "box_size_x", "box_size_y", "box_size_z",
]
PATH_COLUMNS = [
    "receptor_pdb", "receptor_pdbqt", "pose_pdbqt", "ligand_pdbqt",
]
REQUIRED_MANIFEST_COLUMNS = set(
    TRIPLE_COLUMNS + ["vina_score"] + BOX_COLUMNS + PATH_COLUMNS
)

# ── Element category map (for contact fingerprint) ────────────────────────────
_ELEM_CAT = {
    "C": 0, "N": 1, "O": 2, "S": 3,
}
_N_ELEM_CAT  = 6   # C, N, O, S, other-polar, other-nonpolar
_DIST_BINS   = [0, 2, 3, 4, 5, 6, 7, 8]   # 8 bins: 0-2, 2-3, …, >8
_RESIDUE_CONTACT_THRESHOLDS = (3.5, 5.0, 6.5)


def _elem_to_cat(element: str) -> int:
    """Map element symbol → 0-5 category index."""
    e = element.upper().strip()
    if e in _ELEM_CAT:
        return _ELEM_CAT[e]
    if e in ("P", "F", "CL", "BR", "I"):
        return 4   # other-polar
    return 5        # other-nonpolar


# ── Box center ────────────────────────────────────────────────────────────────

def _read_box_center() -> np.ndarray:
    if not BOX_FILE.exists():
        return np.zeros(3)
    box = {}
    with open(BOX_FILE) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=")
                box[k.strip()] = float(v.strip())
    return np.array([box.get("center_x", 0),
                     box.get("center_y", 0),
                     box.get("center_z", 0)])


BOX_CENTER = _read_box_center()


# ── Manifest integrity ─────────────────────────────────────────────────────────

def _repo_path(value: str | Path, root: Path = ROOT) -> Path:
    """Resolve runtime paths relative to the repository, never the caller CWD."""
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _nonempty_string_column(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    invalid = values.isna() | values.astype(str).str.strip().eq("")
    if invalid.any():
        rows = frame.index[invalid].tolist()[:5]
        raise ValueError(f"Complex manifest has empty {column!r} values at rows {rows}")
    return values.astype(str).str.strip()


def _graph_id(inchikey: str, receptor: str, state_arm: str) -> str:
    return f"{inchikey}__{receptor}__{state_arm}"


def validate_complex_manifest(frame: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    """Validate and normalize the authoritative docking Cartesian product.

    Relative structure paths are resolved against root before workers are
    launched. The returned frame is a copy and is safe to limit for a test run.
    """
    missing = REQUIRED_MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"Complex manifest lacks required columns: {sorted(missing)}"
        )
    if frame.empty:
        raise ValueError("Complex manifest contains no rows")

    checked = frame.copy()
    for column in TRIPLE_COLUMNS:
        checked[column] = _nonempty_string_column(checked, column)

    duplicate_mask = checked.duplicated(TRIPLE_COLUMNS, keep=False)
    if duplicate_mask.any():
        sample = checked.loc[duplicate_mask, TRIPLE_COLUMNS].head(5).to_dict("records")
        raise ValueError(f"Complex manifest has duplicate triple keys: {sample}")

    for column in ["vina_score", *BOX_COLUMNS]:
        numeric = pd.to_numeric(checked[column], errors="coerce")
        finite = np.isfinite(numeric.to_numpy(dtype=float))
        if not finite.all():
            rows = checked.index[~finite].tolist()[:5]
            raise ValueError(
                f"Complex manifest column {column!r} has non-finite values at rows {rows}"
            )
        checked[column] = numeric.astype(float)

    reference_coverage: frozenset[tuple[str, str]] | None = None
    reference_ligand: str | None = None
    coverage_errors = []
    for inchikey, ligand_rows in checked.groupby("inchikey", sort=False):
        coverage = frozenset(
            ligand_rows[["state_arm", "receptor"]].itertuples(index=False, name=None)
        )
        if not coverage:
            raise ValueError(f"Ligand {inchikey!r} has no state/receptor coverage")
        if reference_coverage is None:
            reference_coverage = coverage
            reference_ligand = str(inchikey)
        elif coverage != reference_coverage:
            coverage_errors.append(
                {
                    "inchikey": str(inchikey),
                    "missing": sorted(reference_coverage - coverage)[:3],
                    "extra": sorted(coverage - reference_coverage)[:3],
                }
            )
    if coverage_errors:
        raise ValueError(
            "Complex manifest has unequal state/receptor coverage by ligand; "
            f"reference={reference_ligand!r}, examples={coverage_errors[:3]}"
        )

    graph_ids = checked.apply(
        lambda row: _graph_id(row["inchikey"], row["receptor"], row["state_arm"]),
        axis=1,
    )
    if graph_ids.duplicated().any():
        duplicate_ids = graph_ids[graph_ids.duplicated(keep=False)].head(5).tolist()
        raise ValueError(
            "Distinct manifest triples collapse to duplicate graph_id values: "
            f"{duplicate_ids}"
        )

    for column in PATH_COLUMNS:
        values = _nonempty_string_column(checked, column)
        resolved_values = []
        missing_paths = []
        for row_index, value in values.items():
            resolved = _repo_path(value, root=root)
            if not resolved.is_file() or resolved.stat().st_size == 0:
                missing_paths.append((row_index, str(resolved)))
            resolved_values.append(str(resolved))
        if missing_paths:
            raise FileNotFoundError(
                f"Complex manifest column {column!r} references missing/empty files; "
                f"examples={missing_paths[:3]}"
            )
        checked[column] = resolved_values

    return checked


def load_smiles_map(
    path: Path,
    expected_ligands: set[str],
    root: Path = ROOT,
) -> dict[str, str]:
    """Load one valid, non-empty SMILES value for every manifest ligand."""
    source = _repo_path(path, root=root)
    if not source.is_file():
        raise FileNotFoundError(f"Ligand table not found: {source}")
    table = pd.read_csv(source)
    required = {"inchikey", "smiles_canon"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Ligand table lacks required columns: {sorted(missing)}")

    table = table.copy()
    table["inchikey"] = _nonempty_string_column(table, "inchikey")
    result: dict[str, str] = {}
    missing_smiles = []
    conflicting = []
    invalid_smiles = []
    for inchikey in sorted(expected_ligands):
        rows = table[table["inchikey"].eq(inchikey)]
        values = {
            str(value).strip()
            for value in rows["smiles_canon"]
            if pd.notna(value) and str(value).strip()
        }
        if not values:
            missing_smiles.append(inchikey)
            continue
        if len(values) != 1:
            conflicting.append((inchikey, sorted(values)[:3]))
            continue
        smiles = next(iter(values))
        if Chem.MolFromSmiles(smiles) is None:
            invalid_smiles.append(inchikey)
            continue
        result[inchikey] = smiles

    if missing_smiles or conflicting or invalid_smiles:
        raise ValueError(
            "Ligand SMILES coverage is incomplete or invalid; "
            f"missing={missing_smiles[:5]}, conflicting={conflicting[:3]}, "
            f"invalid={invalid_smiles[:5]}"
        )
    return result


def validate_graph_manifest(
    graph_manifest: pd.DataFrame,
    expected_triples: set[tuple[str, str, str]],
    root: Path = ROOT,
) -> pd.DataFrame:
    """Require graph output to match the effective input manifest exactly."""
    required = set(GRAPH_TRIPLE_COLUMNS + ["graph_id", "file_path"])
    missing = required - set(graph_manifest.columns)
    if missing:
        raise ValueError(f"Graph manifest lacks required columns: {sorted(missing)}")
    if graph_manifest.empty:
        raise ValueError("No graph rows were built")
    if graph_manifest.duplicated(GRAPH_TRIPLE_COLUMNS).any():
        raise ValueError("Graph manifest contains duplicate ligand/receptor/state triples")
    if (
        graph_manifest["graph_id"].isna().any()
        or graph_manifest["graph_id"].duplicated().any()
    ):
        raise ValueError("Graph manifest contains empty or duplicate graph_id values")

    observed = set(
        graph_manifest[GRAPH_TRIPLE_COLUMNS]
        .astype(str)
        .itertuples(index=False, name=None)
    )
    missing_triples = sorted(expected_triples - observed)
    extra_triples = sorted(observed - expected_triples)
    if missing_triples or extra_triples:
        raise ValueError(
            "Graph output does not exactly match the complex manifest; "
            f"missing={missing_triples[:5]}, extra={extra_triples[:5]}"
        )

    expected_ids = graph_manifest.apply(
        lambda row: _graph_id(
            row["ligand_id"], row["receptor_id"], row["state_arm"]
        ),
        axis=1,
    )
    if not expected_ids.equals(graph_manifest["graph_id"].astype(str)):
        raise ValueError(
            "At least one graph_id does not encode its ligand/receptor/state triple"
        )

    bad_files = []
    for row_index, value in graph_manifest["file_path"].items():
        if pd.isna(value) or not str(value).strip():
            bad_files.append((row_index, str(value)))
            continue
        resolved = _repo_path(str(value).strip(), root=root)
        if not resolved.is_file() or resolved.stat().st_size == 0:
            bad_files.append((row_index, str(resolved)))
    if bad_files:
        raise FileNotFoundError(
            "Graph manifest references missing/empty pickle files; "
            f"examples={bad_files[:3]}"
        )
    return graph_manifest



# ── PDB parsing (receptor pocket) ────────────────────────────────────────────

def _parse_receptor_atoms(pdb_path: Path) -> list[dict]:
    """Parse all heavy ATOM records from a receptor PDB.
    Returns list of {element, x, y, z, resnum}.
    """
    atoms = []
    try:
        with open(pdb_path) as f:
            for line in f:
                record = line[:6].strip()
                resname = line[17:20].strip()
                if record != "ATOM" and not (
                    record == "HETATM" and resname in FEATURE_HETERO_RESNAMES
                ):
                    continue
                atom_name = line[12:16].strip()
                if atom_name.startswith("H"):
                    continue
                element = line[76:78].strip()
                if not element:
                    element = atom_name[:1]
                try:
                    resnum = int(line[22:26])
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                atoms.append({"element": element, "x": x, "y": y, "z": z, "resnum": resnum})
    except FileNotFoundError:
        pass
    return atoms


def _pocket_atoms(receptor_atoms: list[dict], ligand_xyz: np.ndarray,
                  cutoff: float = 8.0) -> list[dict]:
    """Return receptor atoms within cutoff Å of any ligand atom."""
    if not receptor_atoms or ligand_xyz.shape[0] == 0:
        return []
    rec_xyz = np.array([[a["x"], a["y"], a["z"]] for a in receptor_atoms])
    # distance from each receptor atom to the nearest ligand atom
    diff = rec_xyz[:, None, :] - ligand_xyz[None, :, :]  # (R, L, 3)
    min_dist = np.linalg.norm(diff, axis=2).min(axis=1)   # (R,)
    return [a for a, d in zip(receptor_atoms, min_dist) if d <= cutoff]


def _state_metrics_from_pdb(pdb_path: Path) -> dict:
    """Extract optional user-defined state metrics from a PDB file."""
    ca_map: dict[int, np.ndarray] = {}
    try:
        with open(pdb_path) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                if line[12:16].strip() != "CA":
                    continue
                try:
                    resnum = int(line[22:26])
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    ca_map[resnum] = np.array([x, y, z])
                except ValueError:
                    continue
    except FileNotFoundError:
        return {"state_metric_primary": float("nan"), "state_metric_secondary": float("nan")}

    primary_metric = float("nan")
    if PRIMARY_DISTANCE.get("enabled"):
        residue_a = PRIMARY_DISTANCE.get("residue_a")
        residue_b = PRIMARY_DISTANCE.get("residue_b")
        if residue_a in ca_map and residue_b in ca_map:
            primary_metric = float(np.linalg.norm(ca_map[residue_a] - ca_map[residue_b]))

    secondary_metric = float("nan")
    if SECONDARY_LOOP.get("enabled"):
        start = SECONDARY_LOOP.get("start")
        end = SECONDARY_LOOP.get("end")
        if start is not None and end is not None:
            loop_coords = [ca_map[r] for r in range(start, end + 1) if r in ca_map]
            if len(loop_coords) >= 3:
                arr = np.array(loop_coords)
                diffs = arr[1:] - arr[:-1]
                dists = np.linalg.norm(diffs, axis=1)
                secondary_metric = float(np.std(dists))

    return {"state_metric_primary": primary_metric, "state_metric_secondary": secondary_metric}


# ── PDBQT parsing (ligand best pose) ─────────────────────────────────────────

def _parse_ligand_pose(pdbqt_path: Path) -> list[dict]:
    """Parse MODEL 1 of a Vina output PDBQT.
    Returns list of {element, x, y, z} for all non-hydrogen heavy atoms.
    """
    atoms = []
    in_model1 = False
    try:
        with open(pdbqt_path) as f:
            for line in f:
                if line.startswith("MODEL"):
                    in_model1 = True
                    continue
                if line.startswith("ENDMDL"):
                    if in_model1:
                        break
                if not in_model1:
                    continue
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                atom_name = line[12:16].strip()
                if atom_name.startswith("H"):
                    continue
                # element in cols 77-78 or first char of atom name
                element = line[76:78].strip()
                if not element:
                    element = atom_name[:1]
                if element.upper() == "H":
                    continue
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                atoms.append({"element": element, "x": x, "y": y, "z": z})
    except FileNotFoundError:
        pass
    return atoms


# ── Feature construction ──────────────────────────────────────────────────────

def _ligand_morgan_fp(smiles: str, n_bits: int = 64) -> np.ndarray:
    """Morgan (ECFP-4) fingerprint as n_bits-dimensional float array."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def _contact_fingerprint(pocket_atms: list[dict], lig_xyz: np.ndarray,
                          n_elem: int = 6, n_dist: int = 8,
                          mode: str = "centroid") -> np.ndarray:
    """
    48-dim pocket–ligand contact fingerprint.
    Bins:   elem (6) × dist_shell (8)
    Value:  count of pocket heavy atoms in each cell.
    """
    feat = np.zeros(n_elem * n_dist, dtype=np.float32)
    if not pocket_atms or lig_xyz.shape[0] == 0:
        return feat

    lig_centroid = lig_xyz.mean(axis=0)
    for a in pocket_atms:
        ec   = _elem_to_cat(a["element"])
        pos  = np.array([a["x"], a["y"], a["z"]])
        if mode == "centroid":
            dist = float(np.linalg.norm(pos - lig_centroid))
        elif mode == "nearest_atom":
            dist = float(np.linalg.norm(lig_xyz - pos[None, :], axis=1).min())
        else:
            raise ValueError(f"Unknown contact mode: {mode!r}")
        # find distance bin
        db = 7
        for k, thresh in enumerate(_DIST_BINS[1:], start=0):
            if dist < thresh:
                db = k
                break
        feat[ec * n_dist + db] += 1.0
    return feat


def _residue_contact_fingerprint(
    receptor_atoms: list[dict],
    lig_xyz: np.ndarray,
    pocket_resids: list[int],
) -> np.ndarray:
    """48-d residue-aware contact fingerprint over configured pocket residues.

    Layout:
      15 configured residues × 3 min-distance shells = 45 dims
      + 3 shell occupancy counts over all configured residues = 48 dims
    """
    feat = np.zeros(48, dtype=np.float32)
    if not receptor_atoms or lig_xyz.shape[0] == 0 or not pocket_resids:
        return feat

    residue_atoms: dict[int, list[np.ndarray]] = {}
    for atom in receptor_atoms:
        resid = atom.get("resnum")
        if resid not in pocket_resids:
            continue
        residue_atoms.setdefault(resid, []).append(
            np.array([atom["x"], atom["y"], atom["z"]], dtype=np.float32)
        )

    shell_counts = np.zeros(3, dtype=np.float32)
    for resid_idx, resid in enumerate(pocket_resids[:15]):
        coords = residue_atoms.get(resid)
        if not coords:
            continue
        atom_xyz = np.stack(coords)
        min_dist = float(np.linalg.norm(atom_xyz[:, None, :] - lig_xyz[None, :, :], axis=2).min())
        if min_dist < _RESIDUE_CONTACT_THRESHOLDS[0]:
            shell_idx = 0
        elif min_dist < _RESIDUE_CONTACT_THRESHOLDS[1]:
            shell_idx = 1
        elif min_dist < _RESIDUE_CONTACT_THRESHOLDS[2]:
            shell_idx = 2
        else:
            continue
        feat[resid_idx * 3 + shell_idx] = 1.0
        shell_counts[shell_idx] += 1.0

    feat[45:48] = shell_counts
    return feat


def _scoring_features(vina_score: float,
                       smiles: str,
                       pocket_atms: list[dict],
                       lig_xyz: np.ndarray,
                       state_metric_primary: float,
                       state_metric_secondary: float,
                       box_center: np.ndarray | None = None) -> np.ndarray:
    """16-dim scoring + geometric descriptor vector."""
    feat = np.zeros(16, dtype=np.float32)

    # [0] Vina score (kcal/mol, negative = good; we store as-is)
    feat[0] = vina_score if not np.isnan(vina_score) else 0.0

    # [1-5] RDKit ligand descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        feat[1] = float(Descriptors.MolWt(mol))
        feat[2] = float(rdMolDescriptors.CalcNumHBD(mol))
        feat[3] = float(rdMolDescriptors.CalcNumHBA(mol))
        feat[4] = float(mol.GetNumHeavyAtoms())
        feat[5] = float(Descriptors.MolLogP(mol))

    # [6] Pocket n_atoms
    feat[6] = float(len(pocket_atms))

    # [7] Pocket volume proxy: std of Cα distances from pocket centroid
    if pocket_atms:
        pc = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atms])
        feat[7] = float(np.std(np.linalg.norm(pc - pc.mean(axis=0), axis=1)))

    # [8] Ligand centroid distance from box center
    if box_center is None:
        box_center = BOX_CENTER
    if lig_xyz.shape[0] > 0:
        lig_ctr = lig_xyz.mean(axis=0)
        feat[8] = float(np.linalg.norm(lig_ctr - box_center))

    # [9] Optional primary state metric
    feat[9] = state_metric_primary if not np.isnan(state_metric_primary) else 0.0

    # [10] Optional secondary state metric
    feat[10] = state_metric_secondary if not np.isnan(state_metric_secondary) else 0.0

    # [11] n_charged pocket atoms (N or O)
    feat[11] = float(sum(1 for a in pocket_atms if a["element"].upper() in ("N", "O")))

    # [12-15] padding (zeros)
    return feat


def build_graph_features(row: pd.Series, smiles_map: dict, contact_mode: str = "nearest_atom") -> dict:
    """
    Build 128-dim feature vector + raw graph for one (ligand, receptor) complex.

    Returns a dict with:
      "features"   : np.ndarray shape (128,)
      "node_feats" : np.ndarray shape (N_atoms, 8) [element one-hot(7) + is_ligand(1)]
      "dist_mat"   : np.ndarray shape (N_atoms, N_atoms)
      "n_protein"  : int
      "n_ligand"   : int
      "label"      : int or None
      "inchikey"   : str
      "state_arm"  : str
      "receptor"   : str
      "vina_score" : float
    """
    ik = str(row["inchikey"])
    rec_pdb = Path(row["receptor_pdb"])
    pose_pdbqt = Path(row["pose_pdbqt"])
    state_arm = str(row["state_arm"])
    receptor = str(row["receptor"])
    vina_score = float(row["vina_score"])
    box_center = np.array(
        [float(row["box_cx"]), float(row["box_cy"]), float(row["box_cz"])],
        dtype=np.float32,
    )

    if not np.isfinite(vina_score) or not np.isfinite(box_center).all():
        raise ValueError(f"{ik}/{receptor}/{state_arm}: non-finite score or box center")
    smiles = smiles_map.get(ik)
    if smiles is None:
        raise ValueError(f"{ik}/{receptor}/{state_arm}: SMILES is missing")
    if not rec_pdb.is_file():
        raise FileNotFoundError(f"{ik}/{receptor}/{state_arm}: {rec_pdb}")
    if not pose_pdbqt.is_file():
        raise FileNotFoundError(f"{ik}/{receptor}/{state_arm}: {pose_pdbqt}")

    lig_atoms = _parse_ligand_pose(pose_pdbqt)
    rec_atoms = _parse_receptor_atoms(rec_pdb)
    if not lig_atoms:
        raise ValueError(
            f"{ik}/{receptor}/{state_arm}: no ligand heavy atoms parsed from {pose_pdbqt}"
        )
    if not rec_atoms:
        raise ValueError(
            f"{ik}/{receptor}/{state_arm}: no receptor heavy atoms parsed from {rec_pdb}"
        )

    lig_xyz = np.array(
        [[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=np.float32
    )
    pocket = _pocket_atoms(rec_atoms, lig_xyz, cutoff=8.0)
    if not pocket:
        raise ValueError(
            f"{ik}/{receptor}/{state_arm}: no receptor atoms within 8 A of the ligand"
        )
    kinetics = _state_metrics_from_pdb(rec_pdb)

    # ── 128-dim feature vector ──────────────────────────────────────────────
    fp_lig    = _ligand_morgan_fp(smiles, n_bits=64)        # (64,)
    if contact_mode == "residue_aware":
        fp_cont = _residue_contact_fingerprint(rec_atoms, lig_xyz, POCKET_RESIDS)
    else:
        fp_cont = _contact_fingerprint(pocket, lig_xyz, mode=contact_mode)       # (48,)
    fp_score  = _scoring_features(
        vina_score, smiles, pocket, lig_xyz,
        kinetics["state_metric_primary"], kinetics["state_metric_secondary"],
        box_center=box_center,
    )                                                        # (16,)
    features = np.concatenate([fp_lig, fp_cont, fp_score])  # (128,)
    if features.shape != (128,) or not np.isfinite(features).all():
        raise ValueError(
            f"{ik}/{receptor}/{state_arm}: invalid 128-D feature vector"
        )

    # ── Raw graph: node features + distance matrix ──────────────────────────
    _ELEM_8  = {"C": 0, "N": 1, "O": 2, "S": 3, "P": 4, "F": 5, "CL": 6}
    def _node_feat(atom: dict, is_lig: float) -> np.ndarray:
        oh  = np.zeros(7, dtype=np.float32)
        idx = _ELEM_8.get(atom["element"].upper().strip(), 7)
        if idx < 7:
            oh[idx] = 1.0
        return np.array([*oh, is_lig], dtype=np.float32)

    prot_feats = [_node_feat(a, 0.0) for a in pocket]
    lig_feats  = [_node_feat(a, 1.0) for a in lig_atoms]
    all_feats  = prot_feats + lig_feats
    n_prot, n_lig = len(prot_feats), len(lig_feats)

    if n_prot == 0 or n_lig == 0:
        raise ValueError(f"{ik}/{receptor}/{state_arm}: empty protein or ligand graph")

    node_mat = np.stack(all_feats)   # (N, 8)
    all_xyz  = (
        np.array([[a["x"], a["y"], a["z"]] for a in pocket], dtype=np.float32) if pocket
        else np.zeros((0, 3), dtype=np.float32)
    )
    all_xyz = np.vstack([all_xyz, lig_xyz]) if len(all_xyz) > 0 else lig_xyz
    # Distance matrix
    diff    = all_xyz[:, None, :] - all_xyz[None, :, :]   # (N, N, 3)
    dist_mat = np.linalg.norm(diff, axis=2).astype(np.float32)
    if (
        not np.isfinite(node_mat).all()
        or not np.isfinite(dist_mat).all()
        or dist_mat.shape != (len(all_feats), len(all_feats))
    ):
        raise ValueError(f"{ik}/{receptor}/{state_arm}: invalid graph arrays")

    return {
        "features":   features,
        "node_feats": node_mat,
        "dist_mat":   dist_mat,
        "n_protein":  n_prot,
        "n_ligand":   n_lig,
        "inchikey":   ik,
        "state_arm":  state_arm,
        "receptor":   receptor,
        "vina_score": vina_score,
        "contact_mode": contact_mode,
    }


# ── Worker function (for multiprocessing) ────────────────────────────────────

def _worker(args):
    row_dict, smiles_map, out_dir, contact_mode = args
    row = pd.Series(row_dict)
    result = build_graph_features(row, smiles_map, contact_mode=contact_mode)
    ik = result["inchikey"]
    rec = result["receptor"]
    state = result["state_arm"]
    graph_id = _graph_id(ik, rec, state)
    out_path = out_dir / f"{graph_id}.pkl"
    temporary = out_path.with_name(f".{out_path.name}.tmp-{os.getpid()}")
    try:
        with open(temporary, "wb") as handle:
            pickle.dump(result, handle)
        os.replace(temporary, out_path)
    finally:
        temporary.unlink(missing_ok=True)
    try:
        file_path = str(out_path.resolve().relative_to(ROOT))
    except ValueError:
        file_path = str(out_path.resolve())
    return {
        "graph_id": graph_id,
        "ligand_id": ik,
        "receptor_id": rec,
        "state_arm": state,
        "vina_score": result["vina_score"],
        "file_path": file_path,
        "n_protein": result["n_protein"],
        "n_ligand": result["n_ligand"],
        "contact_mode": result["contact_mode"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def _load_complex_rows(manifest_path: Path) -> pd.DataFrame:
    if manifest_path.is_file():
        return pd.read_csv(manifest_path)

    per_state = [
        ROOT / "docking" / "results" / f"complex_manifest_{state}.csv"
        for state, cfg in SM.get("states", {}).items()
        if cfg.get("enabled", False)
    ]
    missing = [path for path in per_state if not path.is_file()]
    if not per_state or missing:
        raise FileNotFoundError(
            "Authoritative complex manifest is missing and the enabled per-state "
            f"set is incomplete; manifest={manifest_path}, missing={missing}"
        )
    print(f"[features] Using per-state manifests: {[path.name for path in per_state]}")
    return pd.concat([pd.read_csv(path) for path in per_state], ignore_index=True)


def _add_split_tags(graph_manifest: pd.DataFrame, args) -> None:
    if args.skip_split_tags:
        return
    split_stems = {
        "random": args.random_split_stem,
        "scaffold": args.scaffold_split_stem,
    }
    for split_type in ["random", "scaffold"]:
        for subset in ["train", "val", "test"]:
            path = ROOT / "splits" / f"{split_stems[split_type]}_{subset}.csv"
            if not path.exists():
                continue
            split_table = pd.read_csv(path)
            if "inchikey" not in split_table.columns:
                raise ValueError(f"Split file lacks inchikey: {path}")
            split_ids = set(split_table["inchikey"].astype(str))
            column = f"split_{split_type}"
            if column not in graph_manifest.columns:
                graph_manifest[column] = "none"
            mask = graph_manifest["ligand_id"].isin(split_ids)
            graph_manifest.loc[mask, column] = subset


def _run_feature_build(args, manifest_out: Path) -> None:
    if args.max_workers < 1:
        raise ValueError("--max-workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer")

    manifest_path = _repo_path(args.manifest)
    frame = _load_complex_rows(manifest_path)
    print(f"[features] Loaded {len(frame)} complex rows from manifest")
    frame = validate_complex_manifest(frame)
    smiles_map = load_smiles_map(
        Path(args.internal_csv),
        set(frame["inchikey"]),
    )
    print(f"[features] Validated SMILES for {len(smiles_map)} ligands")

    if args.limit is not None:
        frame = frame.iloc[:args.limit].copy()
        print(f"[features] Limited to {len(frame)} rows (--limit)")
    expected_triples = set(
        frame[TRIPLE_COLUMNS].itertuples(index=False, name=None)
    )

    graph_dir = _repo_path(args.graph_dir)
    graph_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (row.to_dict(), smiles_map, graph_dir, args.contact_mode)
        for _, row in frame.iterrows()
    ]

    manifest_rows = []
    print(f"[features] Building graphs with {args.max_workers} workers …")
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(_worker, task): (
                str(task[0]["inchikey"]),
                str(task[0]["receptor"]),
                str(task[0]["state_arm"]),
            )
            for task in tasks
        }
        for future in tqdm(
            as_completed(futures), total=len(tasks), desc="Building graphs"
        ):
            triple = futures[future]
            try:
                manifest_rows.append(future.result())
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(
                    f"Graph worker failed for ligand/receptor/state {triple}"
                ) from exc

    graph_manifest = pd.DataFrame(manifest_rows)
    graph_manifest = validate_graph_manifest(
        graph_manifest,
        expected_triples,
    )
    graph_manifest = graph_manifest.sort_values(
        GRAPH_TRIPLE_COLUMNS
    ).reset_index(drop=True)
    _add_split_tags(graph_manifest, args)

    temporary = manifest_out.with_name(
        f".{manifest_out.name}.tmp-{os.getpid()}"
    )
    try:
        graph_manifest.to_csv(temporary, index=False)
        os.replace(temporary, manifest_out)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"\n[features] Done. {len(graph_manifest)} graphs → {graph_dir}")
    print(f"[features] Manifest → {manifest_out}")
    print(f"[features] Contact mode: {args.contact_mode}")
    print(f"  States : {graph_manifest['state_arm'].value_counts().to_dict()}")
    print(f"  Ligands: {graph_manifest['ligand_id'].nunique()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "docking" / "results" / "complex_manifest.csv"),
        help="Path to complex_manifest.csv from ensemble_docking.py",
    )
    parser.add_argument(
        "--graph-dir",
        default=str(GRAPH_DIR),
        help="Output directory for graph pickle files.",
    )
    parser.add_argument(
        "--manifest-out",
        default=str(MANIFEST_DIR / "graph_manifest.csv"),
        help="Output CSV path for the graph manifest.",
    )
    parser.add_argument(
        "--internal-csv",
        default=str(INTERNAL_CSV),
        help="Internal ligand metadata CSV used for SMILES lookup.",
    )
    parser.add_argument(
        "--random-split-stem",
        default="random",
        help="Stem for random split files.",
    )
    parser.add_argument(
        "--scaffold-split-stem",
        default="scaffold",
        help="Stem for scaffold split files.",
    )
    parser.add_argument(
        "--skip-split-tags",
        action="store_true",
        help="Do not annotate split_random / split_scaffold columns.",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Validate the full input, then process only its first N rows for testing.",
    )
    parser.add_argument(
        "--contact-mode",
        default="nearest_atom",
        choices=["centroid", "nearest_atom", "residue_aware"],
        help="How to build the 48-d contact fingerprint.",
    )
    args = parser.parse_args()

    manifest_out = _repo_path(args.manifest_out)
    input_manifest = _repo_path(args.manifest)
    if manifest_out == input_manifest:
        raise ValueError(
            "--manifest-out must differ from --manifest; refusing to delete input"
        )
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.unlink(missing_ok=True)
    try:
        _run_feature_build(args, manifest_out)
    except BaseException:
        manifest_out.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
