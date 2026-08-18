#!/usr/bin/env python3
"""
ensemble_docking.py
Run ensemble docking against prepared representative MD receptors.

Steps:
    1. Read graphs/manifests/prepared_receptors.csv from prepare_receptors.py.
    2. Convert selected receptor PDBs → PDBQT (obabel, rigid receptor).
    3. Compute a configured per-receptor docking-box center.
    4. Run AutoDock Vina for every (selected receptor, ligand) pair.
    5. Collect best scores + complex manifest for graph construction.

Usage:
    python workflow/ensemble_docking.py --states state_a,state_b --ncpu 1
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm

from vina_backend import (
    CFG,
    build_single_ligand_command,
    docking_backend,
    parse_score_from_output_text,
    parse_score_from_pose_file,
    resolve_vina_executable,
    vina_gpu_options,
    vina_runtime_cwd,
)

ROOT     = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "config.yaml"
STATE_MAP = Path(os.environ.get("SAFC_STATE_MAP", ROOT / "configs" / "state_map.yaml"))
if not STATE_MAP.is_absolute():
    STATE_MAP = ROOT / STATE_MAP
SELECTED_MANIFEST = Path(
    os.environ.get(
        "SAFC_PREPARED_RECEPTORS",
        ROOT / "graphs" / "manifests" / "prepared_receptors.csv",
    )
)
if not SELECTED_MANIFEST.is_absolute():
    SELECTED_MANIFEST = ROOT / SELECTED_MANIFEST

import yaml
with open(STATE_MAP) as f:
    SM = yaml.safe_load(f)

STATE_CFGS = SM["states"]
PATHS = CFG.get("paths", {})

EXHAUSTIVENESS = CFG["docking"]["exhaustiveness"]
NUM_MODES      = CFG["docking"]["num_modes"]
LIG_DIR        = ROOT / PATHS.get("ligand_pdbqt_dir", "docking/ligands")
RESULT_DIR     = ROOT / "docking" / "results"
LOG_DIR        = ROOT / "logs" / "vina_snap"
POCKET_RESIDS = SM.get("pocket_resids", [])
REPLICA = int(os.environ.get("SAFC_REPLICA", "1"))


# ── helpers ──────────────────────────────────────────────────────────────────

def parse_box(box_file: Path) -> dict:
    box = {}
    with open(box_file) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", maxsplit=1)
                key = k.strip()
                if key in box:
                    raise ValueError(f"{box_file}: duplicate box key {key!r}")
                value = float(v.strip())
                if not math.isfinite(value):
                    raise ValueError(f"{box_file}: non-finite box value for {key!r}")
                box[key] = value
    return box


def configured_path(value: str | Path) -> Path:
    path = Path(str(value).format(replica=REPLICA))
    return path if path.is_absolute() else ROOT / path


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def resolve_executable(env_name: str, configured: str, default_name: str) -> str:
    for candidate in [os.environ.get(env_name), configured, default_name]:
        if not candidate:
            continue
        import shutil
        resolved = shutil.which(candidate) if Path(candidate).name == candidate else candidate
        if resolved and Path(resolved).exists():
            return str(resolved)
    raise FileNotFoundError(f"Executable not found for {env_name or default_name}")


def compute_pocket_center(pdb_path: Path, pocket_resids: list[int]) -> tuple[float, float, float]:
    """Compute the centroid of all heavy atoms in the given pocket residues."""
    if not pocket_resids:
        raise RuntimeError("No pocket residues configured in configs/state_map.yaml")
    resid_set = set(pocket_resids)
    xs, ys, zs = [], [], []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name.startswith("H"):  # skip hydrogens
                continue
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            if resid not in resid_set:
                continue
            xs.append(float(line[30:38]))
            ys.append(float(line[38:46]))
            zs.append(float(line[46:54]))
    if not xs:
        raise RuntimeError(f"No pocket atoms found in {pdb_path}")
    return sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)


def _iter_snapshot_heavy_atoms(pdb_path: Path):
    """Yield heavy ATOM records with a 1-based protomer segment index.

    Gromacs/trjconv snapshots can lose chain IDs. For concatenated dimers,
    residue numbers reset when the next protomer starts; use that reset as a
    segment boundary so pocket centers do not mix homologous residues.
    """
    segment_index = 1
    previous_resid: int | None = None
    pending_segment_break = False
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("TER"):
                pending_segment_break = True
                continue
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name.startswith("H"):
                continue
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            if pending_segment_break or (previous_resid is not None and resid < previous_resid):
                segment_index += 1
                pending_segment_break = False
            previous_resid = resid
            yield {
                "segment_index": segment_index,
                "chain_id": line[21].strip(),
                "resid": resid,
                "atom_name": atom_name,
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
            }


@lru_cache(maxsize=16)
def _load_template_atom_keys(template_pdb: str, template_chain: str | None = "A") -> set[tuple[int, str]]:
    """Load heavy-atom keys (resid, atom_name) from a template pocket PDB."""
    keys: set[tuple[int, str]] = set()
    with open(template_pdb) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name.startswith("H"):
                continue
            chain_id = line[21].strip()
            if template_chain and chain_id != template_chain:
                continue
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            keys.add((resid, atom_name))
    if not keys:
        raise RuntimeError(f"No template heavy atoms loaded from {template_pdb}")
    return keys


def compute_pocket_center_from_template(
    pdb_path: Path,
    template_pdb: Path,
    template_chain: str | None = "A",
    snapshot_chain: str | None = None,
    snapshot_protomer_index: int | None = None,
    min_match_atoms: int = 20,
) -> tuple[float, float, float]:
    """Compute centroid from one snapshot protomer matching template atoms."""
    if snapshot_protomer_index is not None and snapshot_protomer_index < 1:
        raise RuntimeError(f"Invalid pocket protomer index: {snapshot_protomer_index}")
    keys = _load_template_atom_keys(str(template_pdb), template_chain)
    xs, ys, zs = [], [], []
    for atom in _iter_snapshot_heavy_atoms(pdb_path):
        if snapshot_chain and atom["chain_id"] != snapshot_chain:
            continue
        if snapshot_protomer_index is not None and atom["segment_index"] != snapshot_protomer_index:
            continue
        if (atom["resid"], atom["atom_name"]) not in keys:
            continue
        xs.append(atom["x"])
        ys.append(atom["y"])
        zs.append(atom["z"])

    if snapshot_chain is None and snapshot_protomer_index is None and len(xs) > len(keys) * 1.25:
        raise RuntimeError(
            f"Template matched {len(xs)} atoms but template has {len(keys)} keys in {pdb_path.name}; "
            "snapshot likely contains multiple protomers. Configure pocket_snapshot_protomer_index."
        )
    if len(xs) < min_match_atoms:
        raise RuntimeError(
            f"Template-matched atoms too few in {pdb_path}: {len(xs)} < {min_match_atoms}"
        )
    return sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)


def compute_center_for_state(state_key: str, pdb_path: Path) -> tuple[float, float, float]:
    """State-aware center strategy: template-atom mapping first, residue centroid fallback."""
    state_cfg = STATE_CFGS.get(state_key, {})
    template_rel = state_cfg.get("pocket_template_pdb")
    if template_rel:
        template_chain = state_cfg.get("pocket_template_chain", "A")
        snapshot_chain = state_cfg.get("pocket_snapshot_chain")
        snapshot_protomer_index = state_cfg.get("pocket_snapshot_protomer_index")
        template_path = ROOT / template_rel
        if template_path.exists():
            try:
                return compute_pocket_center_from_template(
                    pdb_path,
                    template_path,
                    template_chain,
                    snapshot_chain=snapshot_chain,
                    snapshot_protomer_index=snapshot_protomer_index,
                )
            except RuntimeError as e:
                if state_cfg.get("pocket_template_required") or snapshot_protomer_index is not None:
                    raise
                print(f"  [WARN] {e}; fallback to residue centroid for {pdb_path.name}", file=sys.stderr)
        else:
            if state_cfg.get("pocket_template_required"):
                raise RuntimeError(f"Required pocket template not found: {template_path}")
            print(f"  [WARN] pocket template not found: {template_path}; fallback to residue centroid", file=sys.stderr)
    return compute_pocket_center(pdb_path, POCKET_RESIDS)


def _resolve_state_keys(states_arg: str | None, snap_set: str) -> list[str]:
    if states_arg:
        state_keys = [s.strip() for s in states_arg.split(",") if s.strip()]
    elif snap_set and snap_set != "both":
        state_keys = [snap_set]
    else:
        state_keys = [k for k, cfg in STATE_CFGS.items() if cfg.get("enabled", False)]

    unknown = [s for s in state_keys if s not in STATE_CFGS]
    if unknown:
        raise SystemExit(f"Unknown state arm(s): {', '.join(unknown)}")
    return state_keys


def _state_dirs(state_key: str) -> tuple[Path, Path]:
    cfg = STATE_CFGS[state_key]
    snap_dir = configured_path(cfg["snap_dir"])
    snap_pdbqt_dir = configured_path(
        cfg.get("snap_pdbqt_dir", "docking/receptors_prepared_pdbqt")
    )
    return snap_dir, snap_pdbqt_dir


def load_selected_receptors(state_keys: list[str]) -> dict[str, list[dict]]:
    if not SELECTED_MANIFEST.exists():
        raise SystemExit(
            f"ERROR: {SELECTED_MANIFEST} not found. Run prepare_receptors.py first."
        )

    df = pd.read_csv(SELECTED_MANIFEST)
    required = {"snapshot_id", "state_arm", "pdb_path"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(
            f"ERROR: selected manifest missing required columns: {', '.join(sorted(missing))}"
        )

    if "selected" in df.columns:
        df = df[df["selected"] == True]

    df = df[df["state_arm"].isin(state_keys)].copy()
    if df.empty:
        raise SystemExit(
            f"ERROR: No selected receptors found for state arm(s): {', '.join(state_keys)}"
        )

    selected: dict[str, list[dict]] = {}
    for state_key in state_keys:
        sub = df[df["state_arm"] == state_key].copy()
        if sub.empty:
            raise SystemExit(
                f"ERROR: Prepared receptor manifest has no rows for {state_key}"
            )
        rows = []
        _, pdbqt_dir = _state_dirs(state_key)
        for _, row in sub.sort_values(["selection_rank", "snapshot_id"], na_position="last").iterrows():
            pdb_path = Path(row["pdb_path"])
            if not pdb_path.is_absolute():
                pdb_path = ROOT / pdb_path
            receptor_id = str(row.get("receptor_id", row["snapshot_id"]))
            rows.append({
                "snapshot_id": row["snapshot_id"],
                "receptor_id": receptor_id,
                "state_arm": state_key,
                "pdb_path": pdb_path,
                "pdbqt_path": pdbqt_dir / f"{receptor_id}.pdbqt",
            })
        selected[state_key] = rows
    return selected


# ── step 1: PDB → PDBQT ─────────────────────────────────────────────────────

def _pdb_heavy_residue_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_name = line[12:16].strip()
        element = line[76:78].strip() or atom_name[:1]
        if not element.upper().startswith("H"):
            counts[line[17:20].strip()] += 1
    return counts


def _pdbqt_heavy_residue_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_type = line.split()[-1].upper()
        if not atom_type.startswith("H"):
            counts[line[17:20].strip()] += 1
    return counts


def _validate_rigid_receptor(pdb_path: Path, pdbqt_path: Path) -> None:
    source_counts = _pdb_heavy_residue_counts(pdb_path)
    output_counts = _pdbqt_heavy_residue_counts(pdbqt_path)
    if not source_counts or source_counts != output_counts:
        raise RuntimeError(
            f"Heavy-atom/residue mismatch for {pdb_path.name}: "
            f"PDB={dict(source_counts)}, PDBQT={dict(output_counts)}"
        )
    text = pdbqt_path.read_text()
    if any(token in text for token in ("ROOT", "BRANCH", "TORSDOF")):
        raise RuntimeError(f"Receptor PDBQT is not rigid: {pdbqt_path}")


def convert_snap_to_pdbqt(state_key: str, selected_rows: list[dict]) -> list[tuple[Path, Path]]:
    """Convert selected receptor PDBs → PDBQT.
    Returns list of (pdb_path, pdbqt_path) tuples.
    """
    obabel = resolve_executable("WORKFLOW_OBABEL", CFG.get("executables", {}).get("obabel", "obabel"), "obabel")
    src_dir, out_dir = _state_dirs(state_key)
    out_dir.mkdir(parents=True, exist_ok=True)

    result_pairs = []
    for row in tqdm(selected_rows, desc=f"Converting {state_key} PDB→PDBQT"):
        pdb = row["pdb_path"]
        out = row["pdbqt_path"]
        if not pdb.exists():
            raise FileNotFoundError(f"Missing receptor PDB for {state_key}: {pdb}")
        res = subprocess.run(
            [obabel, str(pdb), "-O", str(out), "-xr"],
            capture_output=True, text=True
        )
        if res.returncode != 0 or not out.exists() or out.stat().st_size <= 100:
            raise RuntimeError(
                f"Open Babel conversion failed for {pdb}: {res.stderr.strip()}"
            )
        _validate_rigid_receptor(pdb, out)
        result_pairs.append((pdb, out))

    if len(result_pairs) != len(selected_rows):
        raise RuntimeError(
            f"{state_key}: prepared {len(result_pairs)}/{len(selected_rows)} receptors"
        )
    print(f"  [{state_key}] {len(result_pairs)} validated rigid PDBQTs from {src_dir}")
    return result_pairs


# ── step 2: run single docking ───────────────────────────────────────────────

@lru_cache(maxsize=8192)
def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _docking_signature(
    ligand: Path,
    receptor: Path,
    center: tuple[float, float, float],
    box_sizes: tuple[float, float, float],
    exhaustiveness: int,
    seed: int,
) -> str:
    executable = Path(resolve_vina_executable()).resolve()
    payload = {
        "schema": 2,
        "ligand_sha256": _sha256_file(str(ligand.resolve())),
        "receptor_sha256": _sha256_file(str(receptor.resolve())),
        "center": [round(float(value), 6) for value in center],
        "box_sizes": [round(float(value), 6) for value in box_sizes],
        "backend": docking_backend(),
        "executable_sha256": _sha256_file(str(executable)),
        "exhaustiveness": int(exhaustiveness),
        "num_modes": int(NUM_MODES),
        "seed": int(seed),
    }
    if docking_backend() == "vina_gpu":
        payload["vina_gpu"] = vina_gpu_options()
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_single(args):
    vina = resolve_vina_executable()
    (
        lig_pdbqt, rec_pdbqt, cx, cy, cz, box_sizes, pose_dir, log_dir,
        rec_pdb, state_arm, exh, tout, seed, input_signature,
    ) = args
    box_sx, box_sy, box_sz = box_sizes
    ik       = lig_pdbqt.stem
    rec_name = rec_pdbqt.stem
    out_file = pose_dir / f"{ik}__{rec_name}.pdbqt"
    log_file = log_dir / f"{ik}__{rec_name}.log"
    provenance_file = log_dir / f"{ik}__{rec_name}.provenance.json"

    score = None
    if provenance_file.exists() and out_file.exists():
        try:
            provenance = json.loads(provenance_file.read_text())
        except (json.JSONDecodeError, OSError):
            provenance = {}
        if provenance.get("input_signature") == input_signature:
            if log_file.exists():
                score = parse_score_from_output_text(log_file.read_text())
            if score is None:
                score = parse_score_from_pose_file(out_file)

    reused = score is not None
    if not reused:
        for stale in (out_file, log_file, provenance_file):
            stale.unlink(missing_ok=True)
        cmd = build_single_ligand_command(
            vina, lig_pdbqt, rec_pdbqt, out_file, log_file,
            cx, cy, cz, box_sx, box_sy, box_sz,
            exh, NUM_MODES, seed,
        )
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=tout,
                cwd=vina_runtime_cwd(vina),
            )
            stdout = result.stdout + result.stderr
            if not log_file.exists():
                log_file.write_text(stdout)
            if result.returncode == 0:
                score = parse_score_from_output_text(stdout)
                if score is None:
                    score = parse_score_from_pose_file(out_file)
            else:
                score = None
            if score is not None and out_file.exists():
                provenance_file.write_text(
                    json.dumps(
                        {
                            "input_signature": input_signature,
                            "backend": docking_backend(),
                            "seed": int(seed),
                            "exhaustiveness": int(exh),
                            "num_modes": int(NUM_MODES),
                        },
                        indent=2,
                    )
                )
        except Exception:
            score = None

    return {"inchikey": ik, "receptor": rec_name, "vina_score": score,
            "box_cx": cx, "box_cy": cy, "box_cz": cz,
            "box_size_x": box_sx, "box_size_y": box_sy, "box_size_z": box_sz,
            "input_signature": input_signature, "cache_reused": reused,
            "state_arm": state_arm,
            "receptor_pdb": portable_path(rec_pdb),
            "receptor_pdbqt": portable_path(rec_pdbqt),
            "pose_pdbqt": portable_path(out_file),
            "ligand_pdbqt": portable_path(lig_pdbqt)}


def _write_state_outputs(state_key: str, df_scored: pd.DataFrame):
    out_csv = RESULT_DIR / f"vina_scores_snap_{state_key}.csv"
    df_scored.to_csv(out_csv, index=False)
    print(f"[{state_key}] Saved {len(df_scored)} scored pairs → {out_csv}")

    pivot = (df_scored.groupby("inchikey")["vina_score"]
             .agg(["min", "mean", "std"])
             .rename(columns={"min": "vina_min", "mean": "vina_mean", "std": "vina_std"})
             .reset_index())
    summary_csv = RESULT_DIR / f"vina_summary_snap_{state_key}.csv"
    pivot.to_csv(summary_csv, index=False)
    print(f"[{state_key}] Summary ({len(pivot)} ligands) → {summary_csv}")
    if not pivot.empty:
        print(pivot.sort_values("vina_min").head(10).to_string(index=False))

    manifest_cols = [
        "inchikey", "receptor", "state_arm", "vina_score",
        "box_cx", "box_cy", "box_cz",
        "box_size_x", "box_size_y", "box_size_z",
        "receptor_pdb", "receptor_pdbqt", "pose_pdbqt", "ligand_pdbqt",
        "input_signature",
    ]
    manifest_df = df_scored[[c for c in manifest_cols if c in df_scored.columns]].copy()
    manifest_path = RESULT_DIR / f"complex_manifest_{state_key}.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"[{state_key}] Complex manifest ({len(manifest_df)} rows) → {manifest_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def run_docking(
    state_key: str,
    snap_pairs: list[tuple],
    ligands: list[Path],
    ncpu: int,
    limit_ligands: int | None,
    job_timeout: int,
    allow_incomplete: bool = False,
    exhaustiveness: int | None = None,
):
    """snap_pairs: list of (pdb_path, pdbqt_path)"""
    if limit_ligands:
        ligands = ligands[:limit_ligands]

    docking_cfg = CFG.get("docking", {})
    default_box_size = float(docking_cfg["box_size_angstrom"])
    if default_box_size <= 0:
        raise ValueError("docking.box_size_angstrom must be positive")
    box_sizes = (default_box_size, default_box_size, default_box_size)
    state_box_cfg = STATE_CFGS[state_key].get("docking_box", {}) or {}
    box_mode = state_box_cfg.get(
        "mode", docking_cfg.get("box_mode", "per_receptor")
    )
    if box_mode not in {"per_receptor", "fixed"}:
        raise ValueError(
            f"{state_key}: docking box mode must be per_receptor or fixed"
        )
    current_exhaustiveness = (
        EXHAUSTIVENESS if exhaustiveness is None else int(exhaustiveness)
    )
    seed = int(CFG.get("docking", {}).get("seed", 42))
    pose_dir = RESULT_DIR / f"poses_snap_{state_key}"
    log_dir  = LOG_DIR / state_key
    pose_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"  [{state_key}] Resolving {box_mode} docking boxes for "
        f"{len(snap_pairs)} snapshots …"
    )
    snap_boxes = {}
    if box_mode == "fixed":
        fixed_value = state_box_cfg.get(
            "file", docking_cfg.get("fixed_box_file")
        )
        if not fixed_value:
            raise ValueError(
                f"{state_key}: fixed box mode requires fixed_box_file"
            )
        fixed_path = configured_path(fixed_value)
        if not fixed_path.is_file():
            raise FileNotFoundError(fixed_path)
        fixed = parse_box(fixed_path)
        required = {"center_x", "center_y", "center_z"}
        if not required.issubset(fixed):
            raise ValueError(
                f"{fixed_path} lacks fixed box keys {sorted(required - set(fixed))}"
            )
        center = (fixed["center_x"], fixed["center_y"], fixed["center_z"])
        if not all(math.isfinite(value) for value in center):
            raise ValueError(f"{fixed_path}: docking box center must be finite")
        size_keys = ("size_x", "size_y", "size_z")
        present_size_keys = [key for key in size_keys if key in fixed]
        if present_size_keys and len(present_size_keys) != 3:
            raise ValueError(
                f"{fixed_path} must provide all of {size_keys} or none of them"
            )
        if present_size_keys:
            box_sizes = tuple(float(fixed[key]) for key in size_keys)
        if any(value <= 0 for value in box_sizes):
            raise ValueError(f"{fixed_path}: docking box sizes must be positive")
        snap_boxes = {pdbqt_path: center for _, pdbqt_path in snap_pairs}
    else:
        for pdb_path, pdbqt_path in snap_pairs:
            try:
                cx, cy, cz = compute_center_for_state(state_key, pdb_path)
                snap_boxes[pdbqt_path] = (cx, cy, cz)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{state_key}: failed to determine docking box for {pdb_path}"
                ) from exc
    if len(snap_boxes) != len(snap_pairs):
        raise RuntimeError(
            f"{state_key}: boxes available for {len(snap_boxes)}/{len(snap_pairs)} receptors"
        )

    # Build mapping pdbqt → pdb for manifest
    pdbqt_to_pdb = {pdbqt: pdb for pdb, pdbqt in snap_pairs}

    tasks = []
    for lig in ligands:
        for _, rec_qt in snap_pairs:
            center = snap_boxes[rec_qt]
            signature = _docking_signature(
                lig,
                rec_qt,
                center,
                box_sizes,
                current_exhaustiveness,
                seed,
            )
            tasks.append(
                (
                    lig, rec_qt, *center, box_sizes, pose_dir, log_dir,
                    pdbqt_to_pdb[rec_qt], state_key, current_exhaustiveness,
                    job_timeout, seed, signature,
                )
            )

    print(
        f"[{state_key}] Receptors={len(snap_pairs)}, Ligands={len(ligands)}, "
        f"Pairs={len(tasks)}, CPUs={ncpu}"
    )

    results = []
    if ncpu == 1:
        for task in tqdm(tasks, desc=f"Docking {state_key}"):
            results.append(run_single(task))
    else:
        with Pool(ncpu) as pool:
            for r in tqdm(pool.imap_unordered(run_single, tasks),
                          total=len(tasks), desc=f"Docking {state_key}"):
                results.append(r)

    df_new = pd.DataFrame(results)
    if df_new.duplicated(["inchikey", "receptor"]).any():
        raise RuntimeError(f"{state_key}: duplicate docking result keys")
    out_csv = RESULT_DIR / f"vina_scores_snap_{state_key}.csv"
    numeric_scores = pd.to_numeric(df_new["vina_score"], errors="coerce")
    df_scored = df_new[numeric_scores.map(math.isfinite)].copy()
    df_scored.to_csv(out_csv, index=False)
    expected = {
        (lig.stem, receptor_pdbqt.stem)
        for lig in ligands
        for _, receptor_pdbqt in snap_pairs
    }
    observed = set(
        df_scored[["inchikey", "receptor"]].astype(str).itertuples(
            index=False, name=None
        )
    )
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        stale_manifest = RESULT_DIR / f"complex_manifest_{state_key}.csv"
        stale_manifest.unlink(missing_ok=True)
        message = (
            f"{state_key}: docking is incomplete; expected={len(expected)}, "
            f"scored={len(observed)}, missing={len(missing)}, extra={len(extra)}; "
            f"first_missing={missing[:3]}"
        )
        if allow_incomplete:
            print(f"[WARN] {message}", file=sys.stderr)
            return df_scored
        raise RuntimeError(message)
    for column in ["receptor_pdb", "receptor_pdbqt", "pose_pdbqt", "ligand_pdbqt"]:
        missing_paths = [
            value for value in df_scored[column]
            if not configured_path(value).is_file()
            or configured_path(value).stat().st_size == 0
        ]
        if missing_paths:
            raise RuntimeError(
                f"{state_key}: manifest column {column} references missing/empty files: "
                f"{missing_paths[:3]}"
            )
    _write_state_outputs(state_key, df_scored)
    return df_scored


def _read_ligand_ids(source_csv: Path) -> set[str]:
    if not source_csv.exists():
        raise SystemExit(f"ERROR: ligand CSV not found: {source_csv}")
    table = pd.read_csv(source_csv)
    if "inchikey" not in table.columns:
        raise SystemExit(f"ERROR: {source_csv} lacks inchikey")
    if table.empty:
        raise SystemExit(f"ERROR: ligand CSV is empty: {source_csv}")
    identifiers = table["inchikey"].astype("string")
    if identifiers.isna().any() or identifiers.str.strip().eq("").any():
        raise SystemExit(f"ERROR: {source_csv} contains missing/blank inchikey values")
    identifiers = identifiers.str.strip()
    if identifiers.duplicated().any():
        duplicates = sorted(
            identifiers[identifiers.duplicated(keep=False)].unique()
        )
        raise SystemExit(
            f"ERROR: {source_csv} contains duplicate inchikey values: "
            f"{duplicates[:5]}"
        )
    return set(identifiers.astype(str))


def _load_ligand_subset(ligand_set: str,
                        ligand_csv: str | None = None,
                        ligand_list: str | None = None) -> list[Path]:
    ligands = sorted(LIG_DIR.glob("*.pdbqt"))
    ligand_map = {path.stem: path for path in ligands}
    if len(ligand_map) != len(ligands):
        raise SystemExit("ERROR: duplicate ligand PDBQT stems")
    if ligand_csv:
        source_csv = configured_path(ligand_csv)
        allowed = _read_ligand_ids(source_csv)
        missing = sorted(allowed - set(ligand_map))
        if missing:
            raise SystemExit(
                f"ERROR: {len(missing)} ligand PDBQTs are missing; first={missing[:5]}"
            )
        return [ligand_map[key] for key in sorted(allowed)]

    if ligand_list:
        source_list = configured_path(ligand_list)
        if not source_list.exists():
            raise SystemExit(f"ERROR: ligand list not found: {source_list}")
        requested = [
            line.strip() for line in source_list.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not requested:
            raise SystemExit(f"ERROR: ligand list is empty: {source_list}")
        if len(requested) != len(set(requested)):
            raise SystemExit(f"ERROR: duplicate ligand IDs in {source_list}")
        allowed = set(requested)
        missing = sorted(allowed - set(ligand_map))
        if missing:
            raise SystemExit(
                f"ERROR: {len(missing)} ligand PDBQTs are missing; first={missing[:5]}"
            )
        return [ligand_map[key] for key in sorted(allowed)]

    if ligand_set == "all":
        return ligands

    paths_cfg = CFG.get("paths", {})
    csv_map = {
        "internal": ROOT / paths_cfg.get("ligand_internal_csv", "data/processed/ligand_internal.csv"),
    }
    source_csv = csv_map[ligand_set]
    if not source_csv.exists():
        raise SystemExit(f"ERROR: ligand set source not found: {source_csv}")
    allowed = _read_ligand_ids(source_csv)
    missing = sorted(allowed - set(ligand_map))
    if missing:
        raise SystemExit(
            f"ERROR: {len(missing)} ligand PDBQTs are missing; first={missing[:5]}"
        )
    return [ligand_map[key] for key in sorted(allowed)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap-set", default="both",
                        help="Legacy alias for selecting one state arm or 'both'. Prefer --states.")
    parser.add_argument("--states", default=None,
                        help="Comma-separated state arms to process. Defaults to enabled states in state_map.yaml")
    parser.add_argument("--ncpu", type=int, default=max(1, cpu_count() // 2))
    parser.add_argument("--limit-ligands", type=int, default=None,
                        help="Limit number of ligands (for quick testing)")
    parser.add_argument("--ligand-set", choices=["internal", "all"],
                        default="internal",
                        help="Which ligand cohort to dock. Use all only to dock every PDBQT present in the ligand directory.")
    parser.add_argument("--ligand-csv", default=None,
                        help="Optional custom CSV whose inchikey column defines which ligand PDBQTs to dock.")
    parser.add_argument("--ligand-list", default=None,
                        help="Optional text file containing one inchikey per line to dock.")
    parser.add_argument("--limit-receptors", type=int, default=None,
                        help="Limit number of receptors per set")
    parser.add_argument("--exhaustiveness", type=int, default=None,
                        help="Override Vina exhaustiveness (default: from config)")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Per-job timeout (s) for the main docking pass (default: 300)")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Keep partial score CSVs for diagnostics without publishing a complex manifest.",
    )
    args = parser.parse_args()

    state_keys = _resolve_state_keys(args.states, args.snap_set)
    print(f"[dock] State arms: {', '.join(state_keys)}")

    if args.exhaustiveness is not None:
        global EXHAUSTIVENESS
        EXHAUSTIVENESS = args.exhaustiveness

    selected = load_selected_receptors(state_keys)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "complex_manifest.csv").unlink(missing_ok=True)

    if not LIG_DIR.exists() or not list(LIG_DIR.glob("*.pdbqt")):
        sys.exit(
            f"ERROR: No ligand PDBQT files in {LIG_DIR}. "
            "Ligand preparation is intentionally outside this repository; see INPUTS.md."
        )

    ligands = _load_ligand_subset(args.ligand_set, args.ligand_csv, args.ligand_list)
    print(f"[dock] Found {len(ligands)} ligands")

    for state_key in state_keys:
        print(f"\n=== Converting snapshots: {state_key} ===")
        snap_pairs = convert_snap_to_pdbqt(state_key, selected.get(state_key, []))
        if args.limit_receptors:
            snap_pairs = snap_pairs[:args.limit_receptors]
        run_docking(
            state_key,
            snap_pairs,
            ligands,
            args.ncpu,
            args.limit_ligands,
            args.timeout,
            allow_incomplete=args.allow_incomplete,
        )

    if len(state_keys) == 1:
        state_manifest = RESULT_DIR / f"complex_manifest_{state_keys[0]}.csv"
        if state_manifest.exists():
            pd.read_csv(state_manifest).to_csv(
                RESULT_DIR / "complex_manifest.csv", index=False
            )
            print(
                f"\n[manifest] Authoritative complex manifest → "
                f"{RESULT_DIR / 'complex_manifest.csv'}"
            )
        elif not args.allow_incomplete:
            raise RuntimeError(f"Missing state complex manifest: {state_manifest}")

    if len(state_keys) > 1:
        csvs = [RESULT_DIR / f"vina_scores_snap_{s}.csv" for s in state_keys]
        if all(c.exists() for c in csvs):
            combined = pd.concat([pd.read_csv(c).assign(state_arm=s)
                                   for c, s in zip(csvs, state_keys)])
            combined.to_csv(RESULT_DIR / "vina_scores_snap_combined.csv", index=False)
            print("\n=== Combined best scores (top 10) ===")
            top = (combined.groupby("inchikey")["vina_score"].min()
                   .sort_values().head(10).reset_index())
            top.columns = ["inchikey", "best_vina_score"]
            print(top.to_string(index=False))

        manifests = [RESULT_DIR / f"complex_manifest_{s}.csv" for s in state_keys]
        if all(path.exists() for path in manifests):
            combined_manifest = pd.concat(
                [pd.read_csv(path) for path in manifests], ignore_index=True
            )
            if combined_manifest.duplicated(
                ["inchikey", "receptor", "state_arm"]
            ).any():
                raise RuntimeError("Combined complex manifest contains duplicate keys")
            receptor_sets = [
                frozenset(
                    zip(frame["state_arm"].astype(str), frame["receptor"].astype(str))
                )
                for _, frame in combined_manifest.groupby("inchikey")
            ]
            if len(set(receptor_sets)) != 1:
                raise RuntimeError(
                    "Combined complex manifest has unequal receptor coverage by ligand"
                )
            combined_manifest.to_csv(RESULT_DIR / "complex_manifest.csv", index=False)
            print(f"\n[manifest] Combined complex manifest → {RESULT_DIR / 'complex_manifest.csv'}"
                  f" ({len(combined_manifest)} rows)")
        elif not args.allow_incomplete:
            missing = [str(path) for path in manifests if not path.exists()]
            raise RuntimeError(f"Missing state complex manifests: {missing}")


if __name__ == "__main__":
    main()
