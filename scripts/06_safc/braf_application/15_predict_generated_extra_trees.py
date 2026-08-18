#!/usr/bin/env python3
"""Predict generated molecules with the resampled ExtraTrees ensemble.

The pipeline is deliberately resumable.  It prepares one PDBQT per molecule,
docks every molecule against the 50 selected receptor snapshots, reconstructs
the exact 128-dimensional training features, averages them over snapshots, and
then averages predictions from the 5-fold x 15-repeat ExtraTrees ensemble.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = REPO_ROOT / "data/06_safc/braf_application/generated_candidates/input_manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "result/06_safc/braf_safc_scores/runtime"
DEFAULT_MODELS = REPO_ROOT / "data/06_safc/model_development/model_artifacts/extra_trees/checkpoints"
DEFAULT_PUBLISHED_MANIFEST = (
    REPO_ROOT / "data/06_safc/braf_application/generated_candidates/molecule_manifest.csv"
)
DEFAULT_PUBLISHED_FEATURES = (
    REPO_ROOT / "data/06_safc/braf_application/candidate_features/aggregated_mean.npz"
)
SELECTED_RECEPTORS = REPO_ROOT / "data/06_safc/braf_application/receptor_ensemble/receptor_selection_manifest.csv"
STATE_MAP = REPO_ROOT / "config/06_safc/state_map.yaml"
GRAPH_SCRIPT = Path(__file__).with_name("10_build_complex_graphs.py")
OBABEL = Path(os.environ.get("SAFC_OBABEL", "obabel"))
VINA_RESULT_RE = re.compile(r"^REMARK VINA RESULT:\s+([-+0-9.eE]+)")


def _atomic_replace(tmp_path: Path, final_path: Path) -> None:
    tmp_path.replace(final_path)


def _load_input(input_path: Path, limit: int | None = None) -> pd.DataFrame:
    if input_path.is_dir():
        candidates = sorted(input_path.glob("All_12_Tools*_QED_SA_Vina.csv"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one combined 12-tool CSV in {input_path}, found {len(candidates)}")
        input_path = candidates[0]
    frame = pd.read_csv(input_path)
    required = {"tool", "identifier", "smiles"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Input is missing columns: {sorted(missing)}")
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    frame = frame.reset_index(drop=True)

    canonical, inchikeys, errors = [], [], []
    for row_number, smiles in enumerate(frame["smiles"].astype(str), start=1):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            errors.append(row_number)
            canonical.append("")
            inchikeys.append("")
            continue
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        canonical.append(canonical_smiles)
        inchikeys.append(Chem.MolToInchiKey(mol))
    if errors:
        raise RuntimeError(f"RDKit could not parse input rows: {errors[:20]}")

    generated_uids = [
        f"mol_{i + 1:06d}_{hashlib.sha1(s.encode('utf-8')).hexdigest()[:10]}"
        for i, s in enumerate(canonical)
    ]
    if "source_row" not in frame.columns:
        frame.insert(0, "source_row", np.arange(len(frame), dtype=int))
    if "molecule_uid" in frame.columns:
        if frame["molecule_uid"].astype(str).tolist() != generated_uids:
            raise RuntimeError("Existing molecule_uid values do not match canonical SMILES and row order")
    else:
        frame.insert(1, "molecule_uid", generated_uids)
    frame["canonical_smiles"] = canonical
    frame["inchi_key"] = inchikeys
    return frame


def _resolve_prediction_inputs(
    output_dir: Path,
    molecule_manifest: Path | None,
    aggregate_features: Path | None,
) -> tuple[Path, Path]:
    runtime_manifest = output_dir / "molecule_manifest.csv"
    runtime_features = output_dir / "features" / "aggregated_mean.npz"
    manifest_path = molecule_manifest or (
        runtime_manifest if runtime_manifest.is_file() else DEFAULT_PUBLISHED_MANIFEST
    )
    aggregate_path = aggregate_features or (
        runtime_features if runtime_features.is_file() else DEFAULT_PUBLISHED_FEATURES
    )
    return manifest_path, aggregate_path


def _load_prediction_manifest(path: Path, limit: int | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction manifest not found: {path}")
    frame = pd.read_csv(path)
    required = {"source_row", "molecule_uid", "tool", "identifier"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Prediction manifest is missing columns: {sorted(missing)}")
    if frame["molecule_uid"].astype(str).duplicated().any():
        raise RuntimeError(f"Prediction manifest contains duplicate molecule_uid values: {path}")
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    return frame.reset_index(drop=True)


def _load_receptors(limit: int | None = None) -> list[dict]:
    selected = pd.read_csv(SELECTED_RECEPTORS)
    selected_flag = selected["selected"].astype(str).str.lower().isin({"true", "1", "yes"})
    selected = selected[selected_flag].copy()
    if limit is not None:
        selected = selected.iloc[:limit].copy()
    with open(STATE_MAP) as handle:
        pocket_resids = set(map(int, yaml.safe_load(handle).get("pocket_resids", [])))

    receptors: list[dict] = []
    for row in selected.itertuples(index=False):
        pdb_value = getattr(row, "repository_pdb_path", "") or row.pdb_path
        pdbqt_value = getattr(row, "repository_pdbqt_path", "")
        pdb_path = Path(pdb_value)
        if not pdb_path.is_absolute():
            pdb_path = REPO_ROOT / pdb_path
        pdbqt_path = Path(pdbqt_value) if pdbqt_value else pdb_path.with_suffix(".pdbqt")
        if not pdbqt_path.is_absolute():
            pdbqt_path = REPO_ROOT / pdbqt_path
        if not pdb_path.exists() or not pdbqt_path.exists():
            raise FileNotFoundError(f"Missing receptor files for {pdb_path}")

        xyz = []
        with open(pdb_path) as handle:
            for line in handle:
                if not line.startswith("ATOM") or line[12:16].strip().startswith("H"):
                    continue
                try:
                    residue = int(line[22:26])
                    coords = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                except ValueError:
                    continue
                if residue in pocket_resids:
                    xyz.append(coords)
        if not xyz:
            raise RuntimeError(f"No configured pocket atoms found in {pdb_path}")
        center = np.asarray(xyz, dtype=float).mean(axis=0)
        receptor_id = str(row.snapshot_id)
        state_arm = str(row.state_arm)
        receptors.append({
            "receptor_key": f"{state_arm}__{receptor_id}",
            "receptor_id": receptor_id,
            "state_arm": state_arm,
            "pdb_path": str(pdb_path.resolve()),
            "pdbqt_path": str(pdbqt_path.resolve()),
            "box_cx": float(center[0]),
            "box_cy": float(center[1]),
            "box_cz": float(center[2]),
        })
    if not receptors:
        raise RuntimeError("No selected receptor snapshots were found")
    return receptors


def _valid_ligand(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    text = path.read_text(errors="ignore")
    if "ROOT" not in text or ("ATOM" not in text and "HETATM" not in text):
        return False
    xyz = []
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            return False
    if not xyz:
        return False
    coordinates = np.asarray(xyz, dtype=float)
    return len(coordinates) == 1 or float(np.ptp(coordinates, axis=0).max()) > 0.1


def _rdkit_3d_fallback(smiles: str, sdf_path: Path) -> None:
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("RDKit could not parse SMILES")
    molecule = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(hashlib.sha1(smiles.encode()).hexdigest()[:7], 16)
    params.maxIterations = 1000
    status = AllChem.EmbedMolecule(molecule, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(molecule, params)
    if status != 0:
        raise RuntimeError("RDKit ETKDG could not generate a 3D conformer")
    try:
        if AllChem.MMFFHasAllMoleculeParams(molecule):
            AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(molecule, maxIters=500)
    except Exception:
        pass
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(molecule)
    writer.close()


def _prepare_one(task: tuple[str, str, str]) -> dict:
    uid, smiles, output_name = task
    output_path = Path(output_name)
    if _valid_ligand(output_path):
        return {"molecule_uid": uid, "ligand_status": "ok", "ligand_error": "", "ligand_cached": True}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.pdbqt")
    sdf_path = output_path.with_suffix(".tmp.sdf")
    try:
        result = subprocess.run(
            [str(OBABEL), f"-:{smiles}", "--gen3d", "-O", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if result.returncode != 0 or not _valid_ligand(tmp_path):
            tmp_path.unlink(missing_ok=True)
            _rdkit_3d_fallback(smiles, sdf_path)
            result = subprocess.run(
                [str(OBABEL), str(sdf_path), "-O", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        if result.returncode != 0 or not _valid_ligand(tmp_path):
            detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
            return {"molecule_uid": uid, "ligand_status": "failed", "ligand_error": detail[-1000:], "ligand_cached": False}
        _atomic_replace(tmp_path, output_path)
        return {"molecule_uid": uid, "ligand_status": "ok", "ligand_error": "", "ligand_cached": False}
    except Exception as exc:
        return {"molecule_uid": uid, "ligand_status": "failed", "ligand_error": repr(exc), "ligand_cached": False}
    finally:
        tmp_path.unlink(missing_ok=True)
        sdf_path.unlink(missing_ok=True)


def prepare_ligands(molecules: pd.DataFrame, output_dir: Path, workers: int) -> pd.DataFrame:
    ligand_dir = output_dir / "ligands"
    tasks = [
        (row.molecule_uid, row.canonical_smiles, str(ligand_dir / f"{row.molecule_uid}.pdbqt"))
        for row in molecules.itertuples(index=False)
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_prepare_one, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Preparing ligands"):
            rows.append(future.result())
    status = pd.DataFrame(rows)
    merged = molecules.merge(status, on="molecule_uid", how="left", validate="one_to_one")
    merged.to_csv(output_dir / "molecule_manifest.csv", index=False)
    return merged


def _parse_vina_score(path: Path) -> float | None:
    try:
        with open(path) as handle:
            for line in handle:
                match = VINA_RESULT_RE.match(line)
                if match:
                    return float(match.group(1))
    except (OSError, ValueError):
        pass
    return None


def _dock_shard(task: dict) -> dict:
    from vina import Vina

    receptor = task["receptor"]
    molecules = task["molecules"]
    shard_log = Path(task["shard_log"])
    lock_path = shard_log.with_suffix(shard_log.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = open(lock_path, "w")
    fcntl.flock(lock_handle, fcntl.LOCK_EX)
    pose_dir = Path(task["pose_dir"])
    pose_dir.mkdir(parents=True, exist_ok=True)
    shard_log.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if shard_log.exists():
        with open(shard_log) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    existing[row["molecule_uid"]] = row
                except (json.JSONDecodeError, KeyError):
                    continue

    seed_text = f"{receptor['receptor_key']}:{task['shard']}"
    seed = int(hashlib.sha1(seed_text.encode()).hexdigest()[:7], 16)
    vina = Vina(sf_name="vina", cpu=1, seed=seed, verbosity=0)
    vina.set_receptor(receptor["pdbqt_path"])
    center = [receptor["box_cx"], receptor["box_cy"], receptor["box_cz"]]
    vina.compute_vina_maps(center=center, box_size=[task["box_size"]] * 3)

    completed = failed = cached = 0
    with open(shard_log, "a", buffering=1) as log_handle:
        for molecule in molecules:
            uid = molecule["molecule_uid"]
            pose_path = pose_dir / f"{uid}__{receptor['receptor_id']}.pdbqt"
            score = _parse_vina_score(pose_path)
            if score is not None:
                cached += 1
                continue
            if existing.get(uid, {}).get("status") == "failed" and not task["retry_failed"]:
                failed += 1
                continue
            if existing.get(uid, {}).get("status") == "started":
                row = {
                    "molecule_uid": uid,
                    "receptor_key": receptor["receptor_key"],
                    "status": "failed",
                    "vina_score": None,
                    "elapsed_seconds": None,
                    "error": "Vina process terminated during the previous attempt",
                }
                log_handle.write(json.dumps(row, sort_keys=True) + "\n")
                failed += 1
                continue

            started = time.time()
            row = {
                "molecule_uid": uid,
                "receptor_key": receptor["receptor_key"],
                "status": "failed",
                "vina_score": None,
                "elapsed_seconds": None,
                "error": "",
            }
            log_handle.write(json.dumps({
                "molecule_uid": uid,
                "receptor_key": receptor["receptor_key"],
                "status": "started",
            }, sort_keys=True) + "\n")
            tmp_path = pose_path.with_suffix(".tmp.pdbqt")
            try:
                vina.set_ligand_from_file(molecule["ligand_path"])
                vina.dock(exhaustiveness=task["exhaustiveness"], n_poses=task["num_modes"])
                vina.write_poses(str(tmp_path), n_poses=task["num_modes"], overwrite=True)
                score = _parse_vina_score(tmp_path)
                if score is None:
                    raise RuntimeError("Vina pose did not contain a parseable score")
                _atomic_replace(tmp_path, pose_path)
                row.update(status="ok", vina_score=score)
                completed += 1
            except Exception as exc:
                row["error"] = repr(exc)
                failed += 1
            finally:
                tmp_path.unlink(missing_ok=True)
                row["elapsed_seconds"] = round(time.time() - started, 3)
                log_handle.write(json.dumps(row, sort_keys=True) + "\n")
    return {
        "receptor_key": receptor["receptor_key"],
        "shard": task["shard"],
        "completed": completed,
        "cached": cached,
        "failed": failed,
    }


def _run_dock_process(task_path: Path, max_attempts: int = 20) -> dict:
    driver_log = task_path.with_suffix(".driver.log")
    env = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    attempts = []
    for attempt in range(1, max_attempts + 1):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--dock-task-json", str(task_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        attempts.append(
            f"attempt={attempt} returncode={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}\n"
        )
        driver_log.write_text("\n".join(attempts))
        if result.returncode != 0:
            continue
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        try:
            summary = json.loads(lines[-1])
        except (IndexError, json.JSONDecodeError):
            continue
        summary["attempts"] = attempt
        return summary
    task = json.loads(task_path.read_text())
    return {
        "receptor_key": task["receptor"]["receptor_key"],
        "shard": task["shard"],
        "completed": 0,
        "cached": 0,
        "failed": len(task["molecules"]),
        "attempts": max_attempts,
        "driver_failed": True,
    }


def dock_all(
    molecules: pd.DataFrame,
    receptors: list[dict],
    output_dir: Path,
    workers: int,
    shards_per_receptor: int,
    exhaustiveness: int,
    num_modes: int,
    box_size: float,
    retry_failed: bool,
) -> None:
    usable = molecules[molecules["ligand_status"] == "ok"].copy()
    ligand_dir = output_dir / "ligands"
    molecule_rows = [
        {"molecule_uid": row.molecule_uid, "ligand_path": str(ligand_dir / f"{row.molecule_uid}.pdbqt")}
        for row in usable.itertuples(index=False)
    ]
    tasks = []
    for receptor in receptors:
        for shard in range(shards_per_receptor):
            subset = molecule_rows[shard::shards_per_receptor]
            if not subset:
                continue
            tasks.append({
                "receptor": receptor,
                "molecules": subset,
                "shard": shard,
                "shard_log": str(output_dir / "docking" / "shards" / f"{receptor['receptor_key']}__{shard:02d}.jsonl"),
                "pose_dir": str(output_dir / "docking" / "poses" / receptor["state_arm"]),
                "exhaustiveness": exhaustiveness,
                "num_modes": num_modes,
                "box_size": box_size,
                "retry_failed": retry_failed,
            })
    print(
        f"[dock] {len(usable)} ligands x {len(receptors)} receptors = "
        f"{len(usable) * len(receptors):,} poses; {len(tasks)} resumable shards"
    )
    task_dir = output_dir / "docking" / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    task_paths = []
    for task in tasks:
        task_path = task_dir / f"{task['receptor']['receptor_key']}__{task['shard']:02d}.json"
        task_path.write_text(json.dumps(task, sort_keys=True))
        task_paths.append(task_path)

    summaries = []
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = [pool.submit(_run_dock_process, task_path) for task_path in task_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Docking shards"):
            summary = future.result()
            summaries.append(summary)
            print(
                f"[dock] {summary['receptor_key']} shard {summary['shard']}: "
                f"new={summary['completed']} cached={summary['cached']} failed={summary['failed']} "
                f"attempts={summary['attempts']}",
                flush=True,
            )
    pd.DataFrame(summaries).to_csv(output_dir / "docking" / "shard_summary.csv", index=False)


def _load_graph_module():
    spec = importlib.util.spec_from_file_location("safc_graph10", GRAPH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _feature_receptor(task: dict) -> dict:
    graph10 = _load_graph_module()
    receptor = task["receptor"]
    feature_path = Path(task["feature_path"])
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    if feature_path.exists() and not task["rebuild"]:
        cached = np.load(feature_path, allow_pickle=False)
        return {"receptor_key": receptor["receptor_key"], "built": len(cached["uids"]), "cached": True}

    receptor_atoms = graph10._parse_receptor_atoms(Path(receptor["pdb_path"]))
    kinetics = graph10._state_metrics_from_pdb(Path(receptor["pdb_path"]))
    center = np.array([receptor["box_cx"], receptor["box_cy"], receptor["box_cz"]], dtype=np.float32)
    uids, vectors, scores = [], [], []
    pose_dir = Path(task["pose_dir"])
    for molecule in task["molecules"]:
        uid = molecule["molecule_uid"]
        pose_path = pose_dir / f"{uid}__{receptor['receptor_id']}.pdbqt"
        score = _parse_vina_score(pose_path)
        if score is None:
            continue
        ligand_atoms = graph10._parse_ligand_pose(pose_path)
        if not ligand_atoms:
            continue
        ligand_xyz = np.array(
            [[atom["x"], atom["y"], atom["z"]] for atom in ligand_atoms], dtype=np.float32
        )
        pocket = graph10._pocket_atoms(receptor_atoms, ligand_xyz, cutoff=8.0)
        ligand_fp = graph10._ligand_morgan_fp(molecule["canonical_smiles"], n_bits=64)
        contact_fp = graph10._contact_fingerprint(pocket, ligand_xyz, mode="centroid")
        scoring = graph10._scoring_features(
            score,
            molecule["canonical_smiles"],
            pocket,
            ligand_xyz,
            kinetics["state_metric_primary"],
            kinetics["state_metric_secondary"],
            box_center=center,
        )
        vector = np.concatenate([ligand_fp, contact_fp, scoring]).astype(np.float32)
        if vector.shape != (128,) or not np.isfinite(vector).all():
            continue
        uids.append(uid)
        vectors.append(vector)
        scores.append(score)

    matrix = np.stack(vectors) if vectors else np.empty((0, 128), dtype=np.float32)
    tmp_path = feature_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        uids=np.asarray(uids, dtype="U64"),
        features=matrix,
        vina_scores=np.asarray(scores, dtype=np.float32),
        state_arm=np.asarray(receptor["state_arm"]),
        receptor_id=np.asarray(receptor["receptor_id"]),
    )
    _atomic_replace(tmp_path, feature_path)
    return {"receptor_key": receptor["receptor_key"], "built": len(uids), "cached": False}


def build_features(
    molecules: pd.DataFrame,
    receptors: list[dict],
    output_dir: Path,
    workers: int,
    rebuild: bool,
) -> Path:
    molecule_rows = molecules[["molecule_uid", "canonical_smiles"]].to_dict("records")
    tasks = []
    for receptor in receptors:
        tasks.append({
            "receptor": receptor,
            "molecules": molecule_rows,
            "pose_dir": str(output_dir / "docking" / "poses" / receptor["state_arm"]),
            "feature_path": str(output_dir / "features" / "by_receptor" / f"{receptor['receptor_key']}.npz"),
            "rebuild": rebuild,
        })
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = [pool.submit(_feature_receptor, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building features"):
            result = future.result()
            print(f"[features] {result['receptor_key']}: n={result['built']} cached={result['cached']}", flush=True)

    uid_to_index = {uid: index for index, uid in enumerate(molecules["molecule_uid"])}
    sums = np.zeros((len(molecules), 128), dtype=np.float64)
    counts = np.zeros(len(molecules), dtype=np.int16)
    vina_sums = np.zeros(len(molecules), dtype=np.float64)
    state_counts = {state: np.zeros(len(molecules), dtype=np.int16) for state in sorted({r["state_arm"] for r in receptors})}
    for receptor in receptors:
        path = output_dir / "features" / "by_receptor" / f"{receptor['receptor_key']}.npz"
        data = np.load(path, allow_pickle=False)
        for uid, vector, vina_score in zip(data["uids"], data["features"], data["vina_scores"]):
            index = uid_to_index[str(uid)]
            sums[index] += vector
            counts[index] += 1
            vina_sums[index] += float(vina_score)
            state_counts[receptor["state_arm"]][index] += 1
    features = np.zeros_like(sums, dtype=np.float32)
    valid = counts > 0
    features[valid] = (sums[valid] / counts[valid, None]).astype(np.float32)
    vina_means = np.full(len(molecules), np.nan, dtype=np.float32)
    vina_means[valid] = (vina_sums[valid] / counts[valid]).astype(np.float32)

    aggregate_path = output_dir / "features" / "aggregated_mean.npz"
    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        aggregate_path,
        uids=molecules["molecule_uid"].to_numpy(dtype="U64"),
        features=features,
        counts=counts,
        vina_means=vina_means,
        expected_conformations=np.asarray(len(receptors), dtype=np.int16),
        **{f"count_{state}": values for state, values in state_counts.items()},
    )
    coverage = molecules[["source_row", "molecule_uid", "tool", "identifier"]].copy()
    coverage["safc_n_conformations"] = counts
    coverage["safc_mean_vina"] = vina_means
    for state, values in state_counts.items():
        coverage[f"safc_n_{state}"] = values
    coverage.to_csv(output_dir / "features" / "coverage.csv", index=False)
    return aggregate_path


def predict(molecules: pd.DataFrame, aggregate_path: Path, model_dir: Path, output_dir: Path) -> Path:
    data = np.load(aggregate_path, allow_pickle=False)
    if not np.array_equal(data["uids"].astype(str), molecules["molecule_uid"].to_numpy(dtype=str)):
        raise RuntimeError("Aggregated feature order does not match the molecule manifest")
    features = np.nan_to_num(data["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    counts = data["counts"].astype(int)
    expected_conformations = int(data["expected_conformations"])
    checkpoints = sorted(model_dir.glob("fold*_repeat*.joblib"))
    if len(checkpoints) != 75:
        raise RuntimeError(f"Expected 75 ExtraTrees checkpoints in {model_dir}, found {len(checkpoints)}")

    member_scores = []
    for checkpoint in tqdm(checkpoints, desc="ExtraTrees ensemble"):
        estimator = joblib.load(checkpoint)
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        member_scores.append(np.asarray(estimator.predict_proba(features)[:, 1], dtype=np.float64))
    score_matrix = np.stack(member_scores, axis=1)
    score_mean = score_matrix.mean(axis=1)
    score_std = score_matrix.std(axis=1)
    score_mean[counts == 0] = np.nan
    score_std[counts == 0] = np.nan

    result = molecules.copy()
    result["safc_mean_vina_score"] = data["vina_means"].astype(np.float32)
    result["safc_extra_trees_score"] = score_mean
    result["safc_extra_trees_std"] = score_std
    result["safc_global_rank"] = result["safc_extra_trees_score"].rank(
        method="first", ascending=False, na_option="bottom"
    ).astype("Int64")
    result["safc_tool_rank"] = result.groupby("tool", sort=False)["safc_extra_trees_score"].rank(
        method="first", ascending=False, na_option="bottom"
    ).astype("Int64")
    result["safc_predicted_active"] = np.where(np.isnan(score_mean), pd.NA, score_mean >= 0.5)
    result["safc_n_conformations"] = counts
    result["safc_expected_conformations"] = expected_conformations
    result["safc_status"] = np.select(
        [counts == 0, counts == result["safc_expected_conformations"]],
        ["failed", "ok"],
        default="partial",
    )

    result_dir = output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    combined_path = result_dir / "All_12_Tools_ADB_3skc_BR2_A_801_QED_SA_Vina_SAFC_ExtraTrees.csv"
    result.drop(columns=["source_row"]).to_csv(combined_path, index=False)
    result.sort_values("safc_global_rank").drop(columns=["source_row"]).to_csv(
        result_dir / "ranked_all_molecules.csv", index=False
    )
    for tool, group in result.groupby("tool", sort=False):
        safe_tool = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tool))
        group.drop(columns=["source_row", "tool"]).to_csv(
            result_dir / f"{safe_tool}_ADB_3skc_BR2_A_801_QED_SA_Vina_SAFC_ExtraTrees.csv",
            index=False,
        )
    detail = pd.DataFrame(score_matrix, columns=[checkpoint.stem for checkpoint in checkpoints])
    detail.insert(0, "molecule_uid", molecules["molecule_uid"].to_numpy())
    detail.to_csv(result_dir / "extra_trees_ensemble_member_scores.csv", index=False)

    summary = result.groupby("tool", sort=False).agg(
        n_molecules=("molecule_uid", "size"),
        n_scored=("safc_extra_trees_score", "count"),
        mean_score=("safc_extra_trees_score", "mean"),
        median_score=("safc_extra_trees_score", "median"),
        predicted_active=("safc_predicted_active", lambda values: int(pd.Series(values).fillna(False).sum())),
        mean_conformations=("safc_n_conformations", "mean"),
    ).reset_index()
    summary.to_csv(result_dir / "tool_prediction_summary.csv", index=False)
    return combined_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--molecule-manifest",
        type=Path,
        help="Prepared molecule manifest for --phase predict (defaults to runtime, then published data)",
    )
    parser.add_argument(
        "--aggregate-features",
        type=Path,
        help="Aggregated feature NPZ for --phase predict (defaults to runtime, then published data)",
    )
    parser.add_argument("--phase", choices=["all", "prepare", "dock", "features", "predict"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Limit molecules for a smoke test")
    parser.add_argument("--receptor-limit", type=int, default=None, help="Limit receptors for a smoke test")
    parser.add_argument("--prepare-workers", type=int, default=48)
    parser.add_argument("--dock-workers", type=int, default=min(200, os.cpu_count() or 1))
    parser.add_argument("--feature-workers", type=int, default=50)
    parser.add_argument("--shards-per-receptor", type=int, default=4)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=3)
    parser.add_argument("--box-size", type=float, default=22.0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--dock-task-json", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dock_task_json is not None:
        task = json.loads(args.dock_task_json.read_text())
        print(json.dumps(_dock_shard(task), sort_keys=True))
        return
    if min(args.prepare_workers, args.dock_workers, args.feature_workers, args.shards_per_receptor) < 1:
        parser.error("worker and shard counts must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "predict":
        manifest_path, aggregate_path = _resolve_prediction_inputs(
            args.output_dir, args.molecule_manifest, args.aggregate_features
        )
        molecules = _load_prediction_manifest(manifest_path, args.limit)
        print(f"[input] {len(molecules)} molecules from {molecules['tool'].nunique()} tools")
        print(f"[replay] Manifest: {manifest_path}")
        print(f"[replay] Features: {aggregate_path}")
        if not aggregate_path.is_file():
            raise FileNotFoundError(f"Aggregated features not found: {aggregate_path}")
        combined_path = predict(molecules, aggregate_path, args.model_dir, args.output_dir)
        print(f"[done] Predictions: {combined_path}")
        return

    molecules = _load_input(args.input, args.limit)
    receptors = _load_receptors(args.receptor_limit)
    molecules.to_csv(args.output_dir / "input_manifest.csv", index=False)
    pd.DataFrame(receptors).to_csv(args.output_dir / "selected_receptors_with_boxes.csv", index=False)
    print(f"[input] {len(molecules)} molecules from {molecules['tool'].nunique()} tools")
    print(f"[input] {len(receptors)} selected receptor snapshots")

    if args.phase in {"all", "prepare"}:
        molecules = prepare_ligands(molecules, args.output_dir, args.prepare_workers)
        failed = int((molecules["ligand_status"] != "ok").sum())
        print(f"[prepare] ok={len(molecules) - failed} failed={failed}")
        if args.phase == "prepare":
            return
    else:
        manifest_path = args.output_dir / "molecule_manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Run --phase prepare first: {manifest_path}")
        molecules = pd.read_csv(manifest_path)

    if args.phase in {"all", "dock"}:
        dock_all(
            molecules, receptors, args.output_dir, args.dock_workers,
            args.shards_per_receptor, args.exhaustiveness, args.num_modes,
            args.box_size, args.retry_failed,
        )
        if args.phase == "dock":
            return

    aggregate_path = args.output_dir / "features" / "aggregated_mean.npz"
    if args.phase in {"all", "features"}:
        aggregate_path = build_features(
            molecules, receptors, args.output_dir, args.feature_workers, args.rebuild_features
        )
        if args.phase == "features":
            return
    if not aggregate_path.exists():
        raise FileNotFoundError(f"Run --phase features first: {aggregate_path}")

    combined_path = predict(molecules, aggregate_path, args.model_dir, args.output_dir)
    print(f"[done] Predictions: {combined_path}")


if __name__ == "__main__":
    main()
