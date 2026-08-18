#!/usr/bin/env python3
"""
10_build_complex_graphs.py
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
  python scripts/10_build_complex_graphs.py [--manifest docking/results/complex_manifest.csv]
                                            [--max-workers 8]
                                            [--limit N]
"""

import argparse
import pickle
import sys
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
STATE_MAP     = ROOT / "configs" / "state_map.yaml"
GRAPH_DIR     = ROOT / "graphs" / "graph_inputs"
MANIFEST_DIR  = ROOT / "graphs" / "manifests"
BOX_FILE      = ROOT / "docking" / "box_center.txt"
INTERNAL_CSV  = ROOT / "data" / "processed" / "ligand_internal.csv"
LEGACY_INTERNAL_CSV = ROOT / "data" / "processed" / "zak_internal.csv"
EXTERNAL_CSV  = ROOT / "data" / "external" / "bindingdb_external.csv"

with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)
with open(STATE_MAP) as f:
    SM  = yaml.safe_load(f)

PATHS = CFG.get("paths", {})
INTERNAL_CSV = ROOT / PATHS.get("ligand_internal_csv", "data/processed/ligand_internal.csv")
LEGACY_INTERNAL_CSV = ROOT / PATHS.get("legacy_internal_csv", "data/processed/zak_internal.csv")
EXTERNAL_CSV = ROOT / PATHS.get("bindingdb_external_csv", "data/external/bindingdb_external.csv")
PRIMARY_DISTANCE = SM.get("state_metrics", {}).get("primary_distance", {})
SECONDARY_LOOP = SM.get("state_metrics", {}).get("secondary_loop", {})
POCKET_RESIDS = [int(resid) for resid in SM.get("pocket_resids", [])]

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


# ── PDB parsing (receptor pocket) ────────────────────────────────────────────

def _parse_receptor_atoms(pdb_path: Path) -> list[dict]:
    """Parse all heavy ATOM records from a receptor PDB.
    Returns list of {element, x, y, z, resnum}.
    """
    atoms = []
    try:
        with open(pdb_path) as f:
            for line in f:
                if not line.startswith("ATOM"):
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
        return np.zeros(n_bits, dtype=np.float32)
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


def build_graph_features(row: pd.Series, smiles_map: dict, contact_mode: str = "centroid") -> dict | None:
    """
    Build 128-dim feature vector + raw graph for one (ligand, receptor) complex.

    Returns a dict with:
      "features"   : np.ndarray shape (128,)
      "node_feats" : np.ndarray shape (N_atoms, 10)  [element_oh(7) + is_lig(1) + xyz(3-3dim=0, we drop xyz from node_feats)]
      "dist_mat"   : np.ndarray shape (N_atoms, N_atoms)
      "n_protein"  : int
      "n_ligand"   : int
      "label"      : int or None
      "inchikey"   : str
      "state_arm"  : str
      "receptor"   : str
      "vina_score" : float
    """
    ik        = row["inchikey"]
    rec_pdb   = Path(row.get("receptor_pdb", ""))
    pose_pdbqt = Path(row.get("pose_pdbqt", ""))
    state_arm = row.get("state_arm", "unknown")
    receptor  = row.get("receptor", "")
    vina_score = float(row.get("vina_score", 0.0))

    # Defensive: row.get(col, default) returns NaN (not default) when the column
    # exists but the value is NaN (e.g. mixed-schema manifest merges). Use
    # explicit isna() so missing/NaN box coords fall back to BOX_CENTER instead
    # of producing a NaN distance feature (which becomes a label-leak after
    # downstream NaN→0 imputation).
    def _coord_or_default(key: str, default_val: float) -> float:
        val = row.get(key, default_val)
        try:
            if pd.isna(val):
                return float(default_val)
        except (TypeError, ValueError):
            pass
        return float(val)

    box_center = np.array([
        _coord_or_default("box_cx", BOX_CENTER[0] if len(BOX_CENTER) > 0 else 0.0),
        _coord_or_default("box_cy", BOX_CENTER[1] if len(BOX_CENTER) > 1 else 0.0),
        _coord_or_default("box_cz", BOX_CENTER[2] if len(BOX_CENTER) > 2 else 0.0),
    ], dtype=np.float32)

    smiles = smiles_map.get(ik)
    if smiles is None:
        return None

    # Check required files exist
    if not rec_pdb.exists():
        return None
    if not pose_pdbqt.exists():
        return None

    # Parse structures
    lig_atoms  = _parse_ligand_pose(pose_pdbqt)
    rec_atoms  = _parse_receptor_atoms(rec_pdb)
    if not lig_atoms:
        return None

    lig_xyz   = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=np.float32)
    pocket    = _pocket_atoms(rec_atoms, lig_xyz, cutoff=8.0)
    kinetics  = _state_metrics_from_pdb(rec_pdb)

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

    if not all_feats:
        return None

    node_mat = np.stack(all_feats)   # (N, 8)
    all_xyz  = (
        np.array([[a["x"], a["y"], a["z"]] for a in pocket], dtype=np.float32) if pocket
        else np.zeros((0, 3), dtype=np.float32)
    )
    all_xyz = np.vstack([all_xyz, lig_xyz]) if len(all_xyz) > 0 else lig_xyz
    # Distance matrix
    diff    = all_xyz[:, None, :] - all_xyz[None, :, :]   # (N, N, 3)
    dist_mat = np.linalg.norm(diff, axis=2).astype(np.float32)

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
    if result is None:
        return None
    ik       = result["inchikey"]
    rec      = result["receptor"]
    state    = result["state_arm"]
    out_path = out_dir / f"{ik}__{rec}__{state}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    try:
        file_path = str(out_path.resolve().relative_to(ROOT))
    except ValueError:
        file_path = str(out_path.resolve())
    return {
        "graph_id":    f"{ik}__{rec}__{state}",
        "ligand_id":   ik,
        "receptor_id": rec,
        "state_arm":   state,
        "vina_score":  result["vina_score"],
        "file_path":   file_path,
        "n_protein":   result["n_protein"],
        "n_ligand":    result["n_ligand"],
        "contact_mode": result["contact_mode"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",    default=str(ROOT / "docking" / "results" / "complex_manifest.csv"),
                        help="Path to complex_manifest.csv from 09c")
    parser.add_argument("--graph-dir", default=str(GRAPH_DIR),
                        help="Output directory for graph pickle files.")
    parser.add_argument("--manifest-out", default=str(MANIFEST_DIR / "graph_manifest.csv"),
                        help="Output CSV path for the graph manifest.")
    parser.add_argument("--internal-csv", default=str(INTERNAL_CSV),
                        help="Internal ligand metadata CSV used for SMILES lookup.")
    parser.add_argument("--external-csv", default=str(EXTERNAL_CSV),
                        help="External ligand metadata CSV used for SMILES lookup.")
    parser.add_argument("--random-split-stem", default="random",
                        help="Stem for random split files in splits/, e.g. 'random' or 'cluster_endpoints_random'.")
    parser.add_argument("--scaffold-split-stem", default="scaffold",
                        help="Stem for scaffold split files in splits/, e.g. 'scaffold' or 'cluster_endpoints_scaffold'.")
    parser.add_argument("--skip-split-tags", action="store_true",
                        help="Do not annotate split_random / split_scaffold columns from splits/.")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--limit",       type=int, default=None,
                        help="Process only first N rows (for testing)")
    parser.add_argument("--contact-mode", default="centroid",
                        choices=["centroid", "nearest_atom", "residue_aware"],
                        help="How to convert receptor-pocket geometry into the 48-d contact fingerprint.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        # Try state-specific manifests
        per_state = [ROOT / "docking" / "results" / f"complex_manifest_{s}.csv"
                 for s, cfg in SM.get("states", {}).items() if cfg.get("enabled", False)]
        available = [p for p in per_state if p.exists()]
        if not available:
            sys.exit(f"ERROR: No complex manifest found. Run 09c_snap_docking.py first.\n"
                     f"  Tried: {manifest_path}\n"
                     f"  Also tried: {per_state}\n"
                     f"  TIP: run  python scripts/09c_snap_docking.py --build-manifest-only --snap-set both")
        print(f"[10] Using per-state manifests: {[p.name for p in available]}")
        df = pd.concat([pd.read_csv(p) for p in available], ignore_index=True)
    else:
        df = pd.read_csv(manifest_path)

    print(f"[10] Loaded {len(df)} complex rows from manifest")

    # Drop rows without scored docking
    df = df.dropna(subset=["vina_score"])
    print(f"[10] {len(df)} rows with valid vina_score")

    if args.limit:
        df = df.iloc[:args.limit]
        print(f"[10] Limited to {len(df)} rows (--limit)")

    # Load SMILES lookup from internal + external tables
    smiles_frames = []
    internal_csv = Path(args.internal_csv)
    external_csv = Path(args.external_csv)
    if not internal_csv.exists() and internal_csv == INTERNAL_CSV and LEGACY_INTERNAL_CSV.exists():
        internal_csv = LEGACY_INTERNAL_CSV
    if internal_csv.exists():
        smiles_frames.append(pd.read_csv(internal_csv)[["inchikey", "smiles_canon"]])
    if external_csv.exists():
        smiles_frames.append(pd.read_csv(external_csv)[["inchikey", "smiles_canon"]])
    if not smiles_frames:
        sys.exit(f"ERROR: no ligand tables found. Tried {internal_csv} and {external_csv}.")
    smiles_df = pd.concat(smiles_frames, ignore_index=True).drop_duplicates("inchikey", keep="first")
    smiles_map = dict(zip(smiles_df["inchikey"], smiles_df["smiles_canon"]))
    print(f"[10] SMILES map: {len(smiles_map)} ligands")

    # Setup output dirs
    graph_dir = Path(args.graph_dir).resolve()
    manifest_out = Path(args.manifest_out).resolve()
    graph_dir.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    # Process
    tasks = [
        (row.to_dict(), smiles_map, graph_dir, args.contact_mode)
        for _, row in df.iterrows()
    ]

    manifest_rows = []
    print(f"[10] Building graphs with {args.max_workers} workers …")
    with ProcessPoolExecutor(max_workers=args.max_workers) as exe:
        futs = {exe.submit(_worker, t): t for t in tasks}
        for fut in tqdm(as_completed(futs), total=len(tasks), desc="Building graphs"):
            res = fut.result()
            if res is not None:
                manifest_rows.append(res)

    if not manifest_rows:
        print("[10] WARNING: No graphs built. Check manifest paths.", file=sys.stderr)
        return

    graph_manifest = pd.DataFrame(manifest_rows)

    # Add split tags from splits/ directory
    if not args.skip_split_tags:
        split_stems = {
            "random": args.random_split_stem,
            "scaffold": args.scaffold_split_stem,
        }
        for split_type in ["random", "scaffold"]:
            for subset in ["train", "val", "test"]:
                p = ROOT / "splits" / f"{split_stems[split_type]}_{subset}.csv"
                if p.exists():
                    split_iks = set(pd.read_csv(p)["inchikey"].astype(str))
                    col = f"split_{split_type}"
                    if col not in graph_manifest.columns:
                        graph_manifest[col] = "none"
                    mask = graph_manifest["ligand_id"].isin(split_iks)
                    graph_manifest.loc[mask, col] = subset

    graph_manifest.to_csv(manifest_out, index=False)
    print(f"\n[10] Done. {len(graph_manifest)} graphs → {graph_dir}")
    print(f"[10] Manifest → {manifest_out}")
    print(f"[10] Contact mode: {args.contact_mode}")
    print(f"  States : {graph_manifest['state_arm'].value_counts().to_dict()}")
    print(f"  Ligands: {graph_manifest['ligand_id'].nunique()}")


if __name__ == "__main__":
    main()
