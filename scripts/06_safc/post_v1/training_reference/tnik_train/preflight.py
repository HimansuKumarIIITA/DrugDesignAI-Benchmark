"""Read-only validation: TNIK frozen split, redocking and LeadOpt shards."""
import os
import sys
from pathlib import Path
from collections import Counter
import json

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
SAFC = RUN.parents[1]
ORIG = SAFC / "tnik"
DOCK = RUN / "tnik"
SPLIT = RUN / "tnik_panel/results"
ENC = RUN / "encoder"
NPZS = ENC / "encoded/tnik"
ORIGINAL = ORIG / "docking/results/complex_manifest.csv"
LABELS = ORIG / "data/processed/chembl/chembl_internal_augmented_bindingdb_negatives_old57_docked418.csv"
FINAL = DOCK / "complex_manifest.csv"
SUMMARY_SHA = "1a448eed7fbdd78c8e883b0d4033dc0866ede3327acea296c7702d7511a1fd80"
sys.path.insert(0, str(ENC))
sys.path.insert(0, str(SPLIT.parent))
import encode
import freeze_panel as panel
from train_transfer_head import scaffold_folds
from rdkit import DataStructs
import numpy as np

sha = encode.sha
read = encode.read
check = panel.check


def load(path):
    return json.loads(path.read_text())


def checked_provenance():
    cfg, _, _, prov = encode.checked_source()
    expected = {
        "adapter_source_sha256": "3e5b4b2f962e3c1679c8a64339d4552182fb0dca0d60d72affd1c049712b1b88",
        "config_sha256": "2cbd63159a7ac6f65ed5fb5a62136d8982dc50560ae4d125ad920f77a847a62f",
        "checkpoint_sha256": "c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba",
        "checkpoint_profile": "leadopt", "device": "cpu", "frozen_backbone": True,
        "backend_id": "equiscore_tl_v1", "embedding_dimension": 128,
    }
    for key, value in expected.items():
        check(prov[key] == value, "Unexpected adapter contract " + key)
    check(cfg["aggregation"]["method"] == "mean_all_conformations", "aggregation")
    return cfg["transfer_head"], prov


def checked_split():
    sfile = SPLIT / "summary.json"
    check(sha(sfile) == SUMMARY_SHA, "Changed TNIK split summary")
    summary = load(sfile)
    check(sha(Path(panel.__file__)) == summary["script_sha256"], "Changed split procedure")
    for root, table in ((ORIG, "input_sha256"), (SPLIT, "output_sha256")):
        for path, digest in summary[table].items():
            check(sha(root / path) == digest, "Changed split file " + path)
    docked = panel.index(read(LABELS))
    dev = read(SPLIT / "development.csv")
    held = read(SPLIT / "holdout.csv")
    audit = panel.index(read(SPLIT / "audit.csv"))
    check((len(dev), len(held), len(docked)) == (348, 37, 418), "Cohort counts")
    check(set(audit) == set(docked) and
          set(panel.index(dev)) == {k for k, row in audit.items() if row["development_primary"] == "1"}
          and set(panel.index(held)) == {k for k, row in audit.items() if row["heldout"] == "1"},
          "Cohort membership changed")
    check(all(docked[r["inchikey"]]["label"] == r["label"] for r in dev), "Development label")
    for r in held:
        check(r["assay_chembl_id"] == panel.ASSAY and
              panel.evidence("=", r["ic50_nM"]) == r["label"], "Holdout assay/label")
    for row in dev + held:
        original = panel.describe(docked[row["inchikey"]])
        check(all(original[k] == row[k] for k in original), "Identity mismatch " + row["inchikey"])
    for col in ("inchikey", "connectivity", "scaffold"):
        check({r[col] for r in dev}.isdisjoint(r[col] for r in held), "Leakage " + col)
    held_fp = [panel.fp(r) for r in held]
    for row in dev:
        a = audit[row["inchikey"]]
        check(a["label_supported"] == "1" and a["doc_connectivity"] == a["bdb_blocked"] == "0"
              and max(DataStructs.BulkTanimotoSimilarity(panel.fp(row), held_fp)) < .80,
              "Assay exclusion failure " + row["inchikey"])
    ids = np.array([r["inchikey"] for r in dev])
    smiles = np.array([r["smiles_canon"] for r in dev])
    y = np.array([int(r["label"]) for r in dev])
    assignments = read(SPLIT / "folds.csv")
    check(len(assignments) == len(dev) * 5, "Fold count")
    splits = []
    for rep in range(5):
        groups = scaffold_folds(ids, smiles, y, 5, 42 + rep)
        for fold, val in enumerate(groups):
            train = np.concatenate([g for i, g in enumerate(groups) if i != fold])
            seed = 42 + 1000 * rep + fold
            frozen = [r for r in assignments if int(r["repeat"]) == rep and int(r["fold"]) == fold]
            check([r["inchikey"] for r in frozen] == ids[val].tolist() and
                  all(int(r["model_seed"]) == seed and r["label"] == dev[i]["label"]
                      for r, i in zip(frozen, val)), "Reference fold mismatch")
            for field in ("scaffold", "connectivity"):
                check({dev[i][field] for i in train}.isdisjoint(dev[i][field] for i in val),
                      "Cross-fold leakage")
            check(set(y[train]) == set(y[val]) == {0, 1}, "One-class fold")
            splits.append((rep, fold, seed, train, val))
    return dev, held, splits


def checked_manifest():
    check(sha(DOCK / "inputs.json") ==
          "caa0cf6b73d2e1462fe07684b1c398ebaf463d4fe1b8bbe82fd0da452d783314",
          "Redocking source pin changed")
    pins = load(DOCK / "inputs.json")
    tasks = {r["index"]: r for r in pins["tasks"]}
    check(len(tasks) == 640 and sha(ORIGINAL) == pins["sha256"][str(ORIGINAL)], "Redocking plan")
    recs = ORIG / "graphs/manifests/selected_receptors.csv"
    check(sha(recs) == pins["sha256"][str(recs)], "Receptor selection")
    selected = {(r["state_arm"], r["snapshot_id"]) for r in read(recs) if r["selected"] == "True"}
    check(Counter(s for s, rec in selected) == {"5D7A": 14, "6RA7": 13, "7XZR": 13}, "States")
    original, revised = read(ORIGINAL), read(FINAL)
    check(len(revised) == len(original) == 16720, "Incomplete manifest")
    validated = set()
    for i, (old, row) in enumerate(zip(original, revised)):
        key = row["state_arm"], row["receptor"]
        name = f"{row['inchikey']}__{key[1]}"
        check(key in selected and row["docking_backend"] == "gpu", "State or backend")
        for col in ("ligand_pdbqt", "receptor_pdb", "receptor_pdbqt"):
            path = row[col]
            if path not in validated:
                check(sha(path) == pins["sha256"][path], "Changed input " + col)
                validated.add(path)
        expected = dict(old, docking_backend="gpu")
        if i in tasks:
            path = DOCK / "replacements" / key[0] / (name + ".pdbqt")
            done = load(path.with_suffix(".json"))
            check(done["pose_sha256"] == sha(path) and
                  done["log_sha256"] == sha(path.with_suffix(".log")) and
                  done["cmd"][-2:] == ["--seed", str(tasks[i]["seed"])] and
                  float(row["vina_score"]) == float(done["score"]), "Replacement " + name)
            expected.update(pose_pdbqt=str(path), vina_score=row["vina_score"])
        check(row == expected, "Unexpected manifest change: " + name)
    check(len({r["pose_pdbqt"] for r in revised}) == 16720, "Duplicate pose")
    return selected


def checked_batch(job, target, prov):
    key, base, rows, sources = job
    data = (target / key).with_suffix(".npz")
    side = data.with_suffix(".json")
    meta = load(side)
    n = len(rows)
    check(base == SAFC, "Unexpected data directory")
    contract = dict(prov, input_sha256=encode.digest(rows, base), sources=sources,
                    n_requested=n, shard=str(key), target=target.name, n_embedded=n,
                    n_failed=0, failures=[], output_sha256=sha(data))
    for field, value in contract.items():
        check(meta[field] == value, f"{key}: mismatch {field}")
    with np.load(data, allow_pickle=False) as z:
        values = z["embeddings"]
        check(values.shape == (n, 128) and values.dtype == np.float32
              and np.isfinite(values).all(), f"Invalid embeddings {key}")
        for dest, source in (("inchi_keys", "inchi_key"), ("complex_ids", "complex_id"),
                             ("ligand_ids", "ligand_id"), ("receptor_ids", "receptor_id"),
                             ("state_arms", "state_arm"), ("subsets", "subset"),
                             ("pose_sha256", "pose_pdbqt_sha256"),
                             ("receptor_sha256", "receptor_pdb_sha256"),
                             ("ligand_pdbqt_sha256", "ligand_pdbqt_sha256")):
            check(z[dest].tolist() == [r[source] for r in rows], f"{key}: identity {dest}")
        check(np.allclose(z["vina_scores"], [float(r["vina_score"]) for r in rows],
                          rtol=0, atol=.00051), f"Pose energy mismatch {key}")
        for field in ("covalent_max_delta_angstrom", "ifp_interaction_counts",
                      "ifp_unique_atom_pair_counts", "minimum_ligand_pocket_distances",
                      "geometric_cross_edge_counts", "ligand_atoms", "pocket_atoms"):
            a = z[field]
            check(a.shape == (n,) and np.isfinite(a).all() and np.all(a >= 0), f"QC {key}: {field}")
        check(np.all(z["covalent_max_delta_angstrom"] <= .01) and
              np.all(z["ligand_atoms"] > 0) and np.all(z["pocket_atoms"] > 0),
              f"Invalid geometry {key}")
        check((z["ifp_interaction_counts"] == 0).sum() == meta["zero_ifp"]
              and (z["geometric_cross_edge_counts"] == 0).sum() == meta["zero_contacts"],
              f"QC counts {key}")
    record = dict(shard=str(key), metadata_sha256=sha(side), **{k: meta[k] for k in (
        "input_sha256", "output_sha256", "n_embedded", "zero_ifp", "zero_contacts")})
    return values, record


def fetch(prov, rows):
    summary = NPZS / "run_summary.json"
    check(summary.is_file() and FINAL.is_file(), "Not ready: redocking and/or encoding incomplete")
    expected = dict(mode="tnik", seen_shards=720, n_embedded=16720, n_failed=0, n_expected=16720)
    check(load(summary) == expected, "Incomplete TNIK LeadOpt run")
    manifest_sha, run_sha = sha(FINAL), sha(summary)
    selected = checked_manifest()
    jobs = list(encode.tnik(FINAL))
    paths = {(NPZS / j[0]).with_suffix(".npz") for j in jobs}
    check(len(paths) == 720 and paths == set(NPZS.rglob("*.npz")), "Shard coverage")
    complexes, receipts = {}, []
    for job in jobs:
        values, receipt = checked_batch(job, NPZS, prov)
        receipts.append(receipt)
        for r, value in zip(job[2], values):
            key = r["inchikey"], r["state_arm"], r["receptor"]
            check(key not in complexes, f"Duplicate {key}")
            complexes[key] = value
    check(set(complexes) == {(k, s, r) for k in panel.index(read(LABELS)) for s, r in selected},
          "Incomplete ligand-by-state grid")
    check(sha(FINAL) == manifest_sha and sha(summary) == run_sha, "Inputs changed during validation")
    matrix = np.stack([np.stack([complexes[row["inchikey"], s, r] for s, r in sorted(selected)])
                       for row in rows])
    return matrix, receipts, dict(manifest_sha256=manifest_sha, run_summary_sha256=run_sha)
