#!/usr/bin/env python3
"""
select_representative_states.py
------------------------------------
Representative-state selection from candidate MD snapshots.

This version is target-agnostic. It supports:

    1. Reading candidate-snapshot metadata from sampling manifests when available.
    2. Computing optional, user-defined state metrics from configs/state_map.yaml.
    3. Applying optional state-aware gating before diversity selection.
    4. Building a pairwise Cα RMSD matrix on a configured selection region.
    5. Applying greedy max-min diversity selection with RMSD de-duplication.

Output:
  graphs/manifests/selected_receptors.csv
  (no files are copied; downstream scripts read receptor paths from the manifest)

Usage:
    python workflow/select_representative_states.py [--mode quick|full] [--dry-run]
            [--states state_a,state_b]
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import ConvexHull
from Bio import PDB

ROOT         = Path(__file__).resolve().parent.parent
CFG_PATH     = ROOT / "configs" / "config.yaml"
_state_map_override = os.environ.get("SAFC_STATE_MAP")
STATE_MAP    = Path(_state_map_override) if _state_map_override else ROOT / "configs" / "state_map.yaml"
if not STATE_MAP.is_absolute():
    STATE_MAP = ROOT / STATE_MAP
MANIFEST_DIR = ROOT / "graphs" / "manifests"

with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)
with open(STATE_MAP) as f:
    SM = yaml.safe_load(f)

SELECTION_REGION = set(SM.get("selection_region_resids") or SM.get("pocket_resids") or [])
POCKET_RES = set(SM.get("pocket_resids") or [])
PRIMARY_DISTANCE = SM.get("state_metrics", {}).get("primary_distance", {})
SECONDARY_LOOP = SM.get("state_metrics", {}).get("secondary_loop", {})
SS = SM["state_selection"]
REPLICA = int(os.environ.get("SAFC_REPLICA", "1"))


# ── PDB parsing helpers ───────────────────────────────────────────────────────

_parser = PDB.PDBParser(QUIET=True)


def _configured_path(value: str) -> Path:
    """Resolve a repository-relative path with an optional {replica} token."""
    path = Path(str(value).format(replica=REPLICA))
    return path if path.is_absolute() else ROOT / path


def _load_ca(pdb_path: Path, chain_id: str | None = None) -> dict[int, np.ndarray]:
    """Return {resnum: Cα_xyz}, rejecting ambiguous multimer residue numbers."""
    struct = _parser.get_structure("s", str(pdb_path))
    model  = struct[0]
    ca_map: dict[int, np.ndarray] = {}
    for chain in model:
        if chain_id is not None and chain.id != chain_id:
            continue
        for res in chain:
            if "CA" in res:
                resnum = res.get_id()[1]
                if resnum in ca_map:
                    raise ValueError(
                        f"{pdb_path}: residue {resnum} occurs in multiple chains; "
                        "set selection_chain for this state in configs/state_map.yaml"
                    )
                ca_map[resnum] = res["CA"].get_vector().get_array()
    if chain_id is not None and not ca_map:
        raise ValueError(
            f"{pdb_path}: no C-alpha atoms found for selection_chain={chain_id!r}"
        )
    return ca_map


def _atom_coordinates(
    pdb_path: Path, selector: dict, include_hydrogen: bool = False
) -> np.ndarray:
    """Load atom coordinates matching a declarative gate selector."""
    records = {
        str(item).upper() for item in selector.get("records", ["ATOM", "HETATM"])
    }
    resnames = {str(item) for item in selector.get("resnames", [])}
    exclude_resnames = {str(item) for item in selector.get("exclude_resnames", [])}
    chains = {str(item) for item in selector.get("chains", [])}
    coords: list[list[float]] = []
    with pdb_path.open() as handle:
        for line in handle:
            if line[:6].strip().upper() not in records:
                continue
            resname = line[17:20].strip()
            if resnames and resname not in resnames:
                continue
            if resname in exclude_resnames:
                continue
            if chains and line[21].strip() not in chains:
                continue
            atom_name = line[12:16].strip()
            element = line[76:78].strip() or atom_name[:1]
            if not include_hydrogen and element.upper().startswith("H"):
                continue
            try:
                coords.append(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]
                )
            except ValueError:
                continue
    return np.asarray(coords, dtype=float).reshape((-1, 3))


def compute_gate_metric(pdb_path: Path, compute_cfg: dict) -> float:
    """Compute a configured gate metric without target-specific assumptions."""
    kind = compute_cfg.get("kind")
    if kind not in {"nearest_heavy_atom_distance", "nearest_atom_distance"}:
        raise ValueError(
            f"Unsupported gate.compute.kind={kind!r}; supported: "
            "nearest_heavy_atom_distance, nearest_atom_distance"
        )
    include_hydrogen = kind == "nearest_atom_distance"
    group_a = _atom_coordinates(
        pdb_path, compute_cfg.get("group_a", {}), include_hydrogen
    )
    group_b = _atom_coordinates(
        pdb_path, compute_cfg.get("group_b", {}), include_hydrogen
    )
    if len(group_a) == 0 or len(group_b) == 0:
        raise ValueError(
            f"{pdb_path}: gate atom selection is empty "
            f"(group_a={len(group_a)}, group_b={len(group_b)})"
        )
    nearest = float("inf")
    for start in range(0, len(group_b), 512):
        block = group_b[start:start + 512]
        distances = np.linalg.norm(
            group_a[:, None, :] - block[None, :, :], axis=2
        )
        nearest = min(nearest, float(distances.min()))
    return nearest


# ── Generic state metrics ────────────────────────────────────────────────────

def primary_state_distance(ca_map: dict) -> float:
    """Optional user-defined distance metric between two residue Cα atoms."""
    if not PRIMARY_DISTANCE.get("enabled"):
        return float("nan")
    residue_a = PRIMARY_DISTANCE.get("residue_a")
    residue_b = PRIMARY_DISTANCE.get("residue_b")
    if residue_a not in ca_map or residue_b not in ca_map:
        return float("nan")
    return float(np.linalg.norm(ca_map[residue_a] - ca_map[residue_b]))


def secondary_loop_spread(ca_map: dict) -> float:
    """Optional user-defined loop spread metric from a contiguous residue range."""
    if not SECONDARY_LOOP.get("enabled"):
        return float("nan")
    start = SECONDARY_LOOP.get("start")
    end = SECONDARY_LOOP.get("end")
    if start is None or end is None:
        return float("nan")
    coords = [ca_map[r] for r in range(start, end + 1) if r in ca_map]
    if len(coords) < 3:
        return float("nan")
    coords = np.array(coords)
    diffs = coords[1:] - coords[:-1]
    dists = np.linalg.norm(diffs, axis=1)
    return float(np.std(dists))


def pocket_volume(ca_map: dict) -> float:
    """ConvexHull volume of pocket-residue Cα atoms [Å³]."""
    region = POCKET_RES or SELECTION_REGION
    coords = [ca_map[r] for r in region if r in ca_map] if region else list(ca_map.values())
    if len(coords) < 4:
        return float("nan")
    try:
        hull = ConvexHull(np.array(coords))
        return float(hull.volume)
    except Exception:
        return float("nan")


def load_candidate_manifest(state_key: str, state_cfg: dict) -> pd.DataFrame:
    manifest_rel = state_cfg.get("candidate_manifest")
    if not manifest_rel:
        return pd.DataFrame()

    manifest_path = _configured_path(manifest_rel)
    if not manifest_path.exists():
        print(f"[WARN] {state_key}: candidate manifest not found → {manifest_path}",
              file=sys.stderr)
        return pd.DataFrame()

    manifest = pd.read_csv(manifest_path)
    manifest = manifest.copy()
    if "snap_id" in manifest.columns and "snapshot_id" not in manifest.columns:
        manifest = manifest.rename(columns={"snap_id": "snapshot_id"})

    if "snapshot_id" not in manifest.columns:
        print(f"[WARN] {state_key}: candidate manifest lacks snapshot_id column → {manifest_path}",
              file=sys.stderr)
        return pd.DataFrame()

    if "candidate_rank" not in manifest.columns:
        manifest["candidate_rank"] = np.arange(1, len(manifest) + 1)

    manifest["state_arm"] = state_key
    return manifest


def passes_state_gate(state_key: str, state_cfg: dict, metric_value: float) -> bool:
    gate = state_cfg.get("gate", {}) or {}
    lower = gate.get("min")
    upper = gate.get("max")
    if lower is None and upper is None:
        return True
    if math.isnan(metric_value):
        return False
    if lower is not None and metric_value < float(lower):
        return False
    if upper is not None and metric_value > float(upper):
        return False
    return True


# ── RMSD matrix ───────────────────────────────────────────────────────────────

def pocket_ca_rmsd_matrix(
    pdb_list: list[Path], chain_ids: list[str | None] | None = None
) -> np.ndarray:
    """
    NxN pairwise RMSD matrix using the configured selection-region Cα atoms.
    Uses lazy loading to keep memory reasonable.
    """
    n = len(pdb_list)
    ca_arrays = []
    shared_resids = None

    if chain_ids is None:
        chain_ids = [None] * len(pdb_list)
    for p, chain_id in zip(pdb_list, chain_ids):
        ca = _load_ca(p, chain_id=chain_id)
        if SELECTION_REGION:
            missing = sorted(SELECTION_REGION - set(ca))
            if missing:
                raise ValueError(
                    f"{p}: missing configured selection-region C-alpha residues "
                    f"{missing}"
                )
        present = (SELECTION_REGION & set(ca.keys())) if SELECTION_REGION else set(ca.keys())
        ca_arrays.append((ca, present))
        if shared_resids is None:
            shared_resids = present
        else:
            shared_resids &= present

    shared = sorted(shared_resids)
    if not shared:
        raise ValueError(
            "No shared configured selection-region residues were found across candidates"
        )

    # Collect coordinate matrices [n × len(shared) × 3]
    coord_mat = np.array([[ca[r] for r in shared] for ca, _ in ca_arrays])  # (n, k, 3)

    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            diff = coord_mat[i] - coord_mat[j]
            rmsd = math.sqrt((diff ** 2).sum() / len(shared))
            mat[i, j] = rmsd
            mat[j, i] = rmsd
    return mat


# ── Greedy max-min diversity selection ────────────────────────────────────────

def greedy_diverse_select(rmsd_mat: np.ndarray, max_k: int,
                          min_rmsd: float) -> tuple[list[int], np.ndarray]:
    """
    Greedy maximum-minimum-distance selection:
      1. Seed with the snapshot closest to the centroid (min mean dist).
      2. Iteratively add the snapshot that maximises the minimum RMSD
         to the already-selected set.
    Stops when no candidate is at least `min_rmsd` Å away from the selected set.
    Returns selected indices plus each point's min RMSD to the selected set.
    """
    n = rmsd_mat.shape[0]
    if n == 0:
        return [], np.array([])
    max_k = min(max_k, n)

    # Replace NaN with 0 so NaN entries never "win" the max-min criterion
    safe = np.nan_to_num(rmsd_mat, nan=0.0)

    seed = int(np.argmin(np.nanmean(rmsd_mat, axis=1)))
    selected = [seed]
    min_dists = safe[seed].copy()            # shortest dist from each point to selected set
    min_dists[seed] = float("inf")

    while len(selected) < max_k:
        candidates = [i for i in range(n) if i not in selected]
        if not candidates:
            break
        # pick the candidate whose min-dist to the selected set is largest
        best = max(candidates, key=lambda c: min_dists[c])
        if min_dists[best] < min_rmsd:
            break
        selected.append(best)
        # update min_dists
        new_dists = safe[best]
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[selected] = float("inf")

    return selected, min_dists


def _resolve_state_keys(states_arg: str | None) -> list[str]:
    if states_arg:
        requested = [s.strip() for s in states_arg.split(",") if s.strip()]
        unknown = [s for s in requested if s not in SM["states"]]
        if unknown:
            raise SystemExit(f"Unknown state arm(s): {', '.join(unknown)}")
        return requested
    return [k for k, cfg in SM["states"].items() if cfg.get("enabled", False)]


# ── Main per-state processing ─────────────────────────────────────────────────

def collect_state_candidates(state_key: str, state_cfg: dict) -> pd.DataFrame:
    snap_dir = _configured_path(state_cfg["snap_dir"])
    if not snap_dir.exists():
        print(f"[SKIP] {state_key}: snap_dir not found → {snap_dir}", file=sys.stderr)
        return pd.DataFrame()

    pdbs = sorted(snap_dir.glob("snap_*.pdb"))
    if not pdbs:
        print(f"[SKIP] {state_key}: no snap_*.pdb files in {snap_dir}", file=sys.stderr)
        return pd.DataFrame()

    print(f"[{state_key}] {len(pdbs)} candidate snapshots discovered")

    candidate_manifest = load_candidate_manifest(state_key, state_cfg)
    pdb_ids = {pdb.stem for pdb in pdbs}
    if not candidate_manifest.empty:
        if candidate_manifest["snapshot_id"].duplicated().any():
            duplicates = candidate_manifest.loc[
                candidate_manifest["snapshot_id"].duplicated(), "snapshot_id"
            ].astype(str).tolist()
            raise ValueError(
                f"{state_key}: duplicate snapshot_id values in candidate manifest: "
                f"{duplicates[:5]}"
            )
        manifest_ids = set(candidate_manifest["snapshot_id"].astype(str))
        if pdb_ids != manifest_ids:
            missing_pdb = sorted(manifest_ids - pdb_ids)
            stale_pdb = sorted(pdb_ids - manifest_ids)
            raise ValueError(
                f"{state_key}: snapshot PDBs and candidate manifest differ; "
                f"missing_pdb={missing_pdb[:5]}, untracked_pdb={stale_pdb[:5]}"
            )
    rows = []
    selection_chain = state_cfg.get("selection_chain")
    for pdb in pdbs:
        ca = _load_ca(pdb, chain_id=selection_chain)
        rows.append({
            "snapshot_id": pdb.stem,
            "state_arm":   state_key,
            "pdb_path":    str(pdb.relative_to(ROOT)),
            "state_metric_primary": primary_state_distance(ca),
            "state_metric_secondary": secondary_loop_spread(ca),
            "selection_volume":   pocket_volume(ca),
            "_selection_chain": selection_chain,
        })
    df = pd.DataFrame(rows)
    if not candidate_manifest.empty:
        df = df.merge(candidate_manifest, on=["snapshot_id", "state_arm"], how="left")

    gate = state_cfg.get("gate", {}) or {}
    gate_metric = gate.get("metric")
    gate_enabled = gate.get("min") is not None or gate.get("max") is not None
    if gate_enabled and not gate_metric:
        raise ValueError(
            f"{state_key}: a bounded gate requires an explicit metric name"
        )
    if gate_enabled and gate_metric in df.columns:
        gate_values = pd.to_numeric(df[gate_metric], errors="coerce")
    elif gate_enabled and gate.get("compute"):
        gate_values = pd.Series(
            [
                compute_gate_metric(ROOT / path, gate["compute"])
                for path in df["pdb_path"]
            ],
            index=df.index,
            name=gate_metric,
        )
        df[gate_metric] = gate_values
    elif gate_enabled:
        raise ValueError(
            f"{state_key}: configured gate metric {gate_metric!r} is absent "
            "from the candidate manifest and no gate.compute rule was provided"
        )
    else:
        gate_values = pd.Series(np.zeros(len(df)), index=df.index)
    if gate_enabled and gate_values.isna().any():
        bad = df.loc[gate_values.isna(), "snapshot_id"].astype(str).tolist()
        raise ValueError(
            f"{state_key}: gate metric {gate_metric!r} is missing for "
            f"snapshots {bad[:5]}"
        )
    df["passed_state_gate"] = gate_values.apply(
        lambda val: passes_state_gate(state_key, state_cfg, val)
    )
    n_gate = int(df["passed_state_gate"].sum())
    if not df["state_metric_primary"].isna().all():
        print(f"  primary metric mean={df.state_metric_primary.mean():.2f} A, "
              f"std={df.state_metric_primary.std():.2f}")
    print(f"  State gate kept {n_gate}/{len(df)} candidates")

    return df


def select_representatives(df: pd.DataFrame, max_k: int, label: str) -> pd.DataFrame:
    if df.empty:
        return df

    gated = df[df["passed_state_gate"]].copy()
    if gated.empty:
        raise ValueError(
            f"No candidates passed the configured state gate for {label}"
        )

    gated_pdbs = [ROOT / pdb_path for pdb_path in gated["pdb_path"].tolist()]
    gated_chains = [
        value if pd.notna(value) else None
        for value in gated["_selection_chain"]
    ]
    print(f"[{label}] Building {len(gated_pdbs)}x{len(gated_pdbs)} selection-region RMSD matrix ...")
    rmsd_mat = pocket_ca_rmsd_matrix(gated_pdbs, gated_chains)

    selected_idx, min_dists = greedy_diverse_select(
        rmsd_mat, max_k, SS["rmsd_dedup_angstrom"]
    )

    df["selected"]          = False
    df["selection_rank"]    = -1
    df["min_rmsd_to_selected"] = float("nan")

    gated_idx = gated.index.to_list()
    if len(min_dists) == len(gated_idx):
        for row_idx, min_dist in zip(gated_idx, min_dists):
            if np.isfinite(min_dist):
                df.at[row_idx, "min_rmsd_to_selected"] = float(min_dist)

    selected_row_indices = [gated_idx[idx] for idx in selected_idx]
    for rank, row_idx in enumerate(selected_row_indices, start=1):
        df.at[row_idx, "selected"] = True
        df.at[row_idx, "selection_rank"] = rank
        df.at[row_idx, "min_rmsd_to_selected"] = float("nan")

    n_sel = df["selected"].sum()
    print(
        f"[{label}] Selected {n_sel} representative states "
        f"(RMSD dedup >= {SS['rmsd_dedup_angstrom']:.2f} A)"
    )

    sel_df = df[df["selected"]]
    if not sel_df.empty and not sel_df["state_metric_primary"].isna().all():
        print(
            f"[{label}] Primary metric range: {sel_df.state_metric_primary.min():.1f}-"
            f"{sel_df.state_metric_primary.max():.1f} A"
        )

    return df


def process_state(state_key: str, state_cfg: dict, max_k: int) -> pd.DataFrame:
    df = collect_state_candidates(state_key, state_cfg)
    if df.empty:
        return df
    return select_representatives(df, max_k, state_key)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Select representative conformational states from MD snapshots")
    parser.add_argument("--mode",    choices=["quick", "full"], default="quick")
    parser.add_argument("--states", default=None,
                        help="Comma-separated state arms to process. Defaults to enabled states in state_map.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute metrics but do not write output files")
    parser.add_argument(
        "--output-manifest",
        default="graphs/manifests/selected_receptors.csv",
        help="Repository-relative selected-receptor manifest path",
    )
    args = parser.parse_args()

    pooled = bool(SS.get("pooled_across_states", False))
    if pooled and not bool(SS.get("common_frame_aligned", False)):
        raise ValueError(
            "pooled_across_states requires common_frame_aligned: true; "
            "cross-state RMSD is otherwise coordinate-frame dependent"
        )
    max_k = (SS["max_total_quick"] if pooled and args.mode == "quick"
             else SS["max_total_full"] if pooled
             else SS["max_per_state_quick"] if args.mode == "quick"
             else SS["max_per_state_full"])

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "graphs" / "graph_inputs").mkdir(parents=True, exist_ok=True)
    (ROOT / "graphs" / "raw_complexes").mkdir(parents=True, exist_ok=True)

    all_frames = []
    state_keys = _resolve_state_keys(args.states)
    print(f"[select] Processing state arms: {', '.join(state_keys)}")
    if pooled:
        print(f"[select] Selection mode: pooled across states (target <= {max_k})")
        for state_key in state_keys:
            state_cfg = SM["states"][state_key]
            df = collect_state_candidates(state_key, state_cfg)
            if not df.empty:
                all_frames.append(df)
    else:
        print(f"[select] Selection mode: per-state (target <= {max_k} each)")
        for state_key in state_keys:
            state_cfg = SM["states"][state_key]
            df = process_state(state_key, state_cfg, max_k)
            if not df.empty:
                all_frames.append(df)

    if not all_frames:
        print("[ERROR] No snapshots processed. Check state_map.yaml and snap_dirs.",
              file=sys.stderr)
        sys.exit(1)

    combined = pd.concat(all_frames, ignore_index=True)
    if pooled:
        combined = select_representatives(combined, max_k, "pooled")
    combined = combined.sort_values(["state_arm", "selected", "selection_rank", "snapshot_id"],
                                    ascending=[True, False, True, True])
    out_path = _configured_path(args.output_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        combined.to_csv(out_path, index=False)
        print(f"\n[done] Manifest → {out_path}")
        print(f"  Total snapshots : {len(combined)}")
        print(f"  Total selected  : {combined['selected'].sum()}")
        print(f"  Selected by state: {combined[combined['selected']]['state_arm'].value_counts().to_dict()}")
    else:
        print("\n[dry-run] No files written.")
        print(combined[combined["selected"]][
            ["state_arm", "snapshot_id", "state_metric_primary", "selection_volume", "selection_rank"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()
