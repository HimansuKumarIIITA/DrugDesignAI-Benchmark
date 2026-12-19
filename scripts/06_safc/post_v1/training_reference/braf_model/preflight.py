"""Fail-closed preflight for the BRAF revision; read only."""
from pathlib import Path
import os
import sys
import csv
import json
import re
from collections import Counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
BRAF = RUN / "braf"
REF = BRAF / "ligand_reference"
LOCAL = {
    "training": RUN / "braf_audit/results/local_train.npz",
    "candidates": RUN / "braf_retry/results/local_candidates_all.npz",
}
PINS = {
    "braf/inputs/train.csv": "b8ec3bc68eddaa0cf33fed74e3970ea0e8eb7e0c7e7d5d36e758373087fdcb82",
    "braf/inputs/candidates.csv": "aa9c7a3cccb2f8bbb6e107ebe48731c01221b8305a2efff6390c41fd307eace9",
    "braf/plan.csv": "9b07d4b29e6d5a7e396c030ec79451ac1cc4e22e18c3d8087dbcbfd07874b300",
    "braf/boxes.csv": "107351b606234f84ca5a79e9d555aa9f5e18526c883ad96d06e5ff8e34137b75",
    "braf/unresolved.csv": "ad560232d475a6dd6269ed80f82f47cc5add686415f1641929cf9c521bdac3b7",
    "braf_reserve/ligands.csv": "0486446b5a021488433c3be846e0c7d4598208c6a8936a2cd53e9162854397ae",
    "braf/ligand_reference/summary.json": "93dfa0c9584fbd5e332d388e9e66da6d59b6fa2de9823385f11c27b096335d48",
    "braf_audit/results/summary.json": "6905a02fa580d73146f4f23895813939e72ed354e489663574e4f7abe6b0d769",
    "braf_retry/results/summary.json": "d4846014f5f01547182b4c1fb57d6594ee0c96e50acd041488d6b3e1210acf7e",
}
SPECIAL_H = "mol_001030_fb8d0e0c5d"
sys.path.insert(0, str(RUN / "encoder"))
import encode
from train_transfer_head import scaffold_folds, _scaffold
from rdkit import Chem
import numpy as np

sha = encode.sha
read = encode.read
QC = ("ligand_atoms", "pocket_atoms", "ifp_interaction_counts", "ifp_unique_atom_pair_counts",
      "geometric_cross_edge_counts", "minimum_ligand_pocket_distances", "covalent_max_delta_angstrom")
PAIR = (*QC, "embeddings", "pose_sha256", "vina_scores")


def check(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def fixed_inputs():
    for f, digest in PINS.items():
        check(sha(RUN / f) == digest, "Changed reference " + f)
    cfg, _, _, prov = encode.checked_source()
    prior = json.loads((RUN / "braf_audit/results/summary.json").read_text())
    check(prior["encoder"] == prov and prov["checkpoint_profile"] == "leadopt" and
          prov["backend_id"] == "equiscore_tl_v1" and prov["device"] == "cpu", "Encoder contract")
    receipt = json.loads((RUN / "braf_retry/results/summary.json").read_text())
    check(sha(LOCAL["training"]) == receipt["local_training_sha256"] and
          sha(LOCAL["candidates"]) == receipt["outputs"]["local_candidates_all.npz"], "Original local NPZ")
    baseline = json.loads((REF / "summary.json").read_text())
    check(baseline["source_sha256"] == PINS["braf/inputs/train.csv"], "Baseline data")
    for f, digest in baseline["output_sha256"].items():
        check(sha(REF / f) == digest, "Baseline " + f)
    train = read(BRAF / "inputs/train.csv")
    cand = read(BRAF / "inputs/candidates.csv")
    check(len(train) == len({r["inchikey"] for r in train}) == 2570, "Reference training IDs")
    check(len(cand) == len({r["molecule_uid"] for r in cand}) == 1117 and
          len({r["inchi_key"] for r in cand}) == 1113, "Reference candidate IDs")
    check(not {r["inchikey"][:14] for r in train} & {r["inchi_key"][:14] for r in cand},
          "Cross-cohort connectivity overlap")
    boxes = sorted(read(BRAF / "boxes.csv"), key=lambda x: x["receptor_key"])
    check(len(boxes) == len({r["receptor_key"] for r in boxes}) == 50, "Receptor selection")
    return cfg, prov, train, cand, boxes


def frozen_splits(train):
    ids = np.array([r["inchikey"] for r in train])
    smiles = np.array([r["smiles_canon"] for r in train])
    y = np.array([int(r["label"]) for r in train])
    scaffolds = np.array([_scaffold(s, k) for s, k in zip(smiles, ids)])
    connectivity = np.array([k[:14] for k in ids])
    check(Counter(y) == {1: 2272, 0: 298} and len(set(scaffolds)) == 943, "BRAF cohort changed")
    rows = read(REF / "folds.csv")
    check(len(rows) == 12850, "Frozen fold table length")
    splits = []
    for rep in range(5):
        folds = scaffold_folds(ids, smiles, y, 5, 42 + rep)
        for fold, va in enumerate(folds):
            tr = np.concatenate([g for i, g in enumerate(folds) if i != fold])
            seed = 42 + 1000 * rep + fold
            expected = [r for r in rows if int(r["repeat"]) == rep and int(r["fold"]) == fold]
            check([r["inchikey"] for r in expected] == ids[va].tolist(), "Frozen OOF identity mismatch")
            check(all(r["scaffold"] == scaffolds[i] and int(r["model_seed"]) == seed and
                      int(r["label"]) == y[i] for r, i in zip(expected, va)), "Frozen OOF metadata")
            for group in (scaffolds, connectivity):
                check(set(group[tr]).isdisjoint(group[va]), "Cross-fold leakage")
            check(set(y[tr]) == set(y[va]) == {0, 1}, "One-class fold")
            splits.append((rep, fold, seed, tr, va))
    with np.load(REF / "predictions.npz", allow_pickle=False) as z:
        check(all(np.array_equal(z[k], x) for k, x in
                  (("inchikey", ids), ("labels", y), ("scaffold", scaffolds))), "OOF reference metadata")
        scores = z["oof"]
    check(scores.shape == (2570, 5, 2) and np.isfinite(scores).all(), "OOF reference scores")
    return ids, y, scaffolds, splits, scores

def order_for(observed, expected, name):
    check(len(set(observed)) == len(observed) == len(expected) and set(observed) == set(expected),
          "Wrong identity set, incomplete or duplicate: " + name)
    index = {k: i for i, k in enumerate(observed)}
    return np.array([index[k] for k in expected])


def read_arrays(path, boxes, expected_ids):
    with np.load(path, allow_pickle=False) as z:
        check(len(set(z.files)) == len(z.files), "Duplicate NPZ key")
        observed = z["ligand_ids"]
        check(observed.ndim == 1 and observed.dtype.kind == "U", "Ligand ID field")
        li = order_for(observed.tolist(), expected_ids, "ligands")
        ri = order_for(z["receptor_keys"].tolist(), [r["receptor_key"] for r in boxes], "receptors")
        for key, col in [("receptor_ids", "receptor_id"), ("state_arms", "state_arm")]:
            check(z[key][ri].tolist() == [r[col] for r in boxes], key)
        fields = ("inchi_keys", "canonical_smiles", "strata", "opt_status", "retry_mask", "explicit_h_mask")
        data = {k: z[k][li] for k in fields if k in z}
        check("opt_status" in data and data["opt_status"].dtype.kind == "U", "Missing or invalid opt_status")
        n = len(li)
        for key in data:
            check(data[key].shape == (n,), key)
        for key in PAIR:
            arr = z[key]
            expected = (n, 50, 128) if key == "embeddings" else (n, 50)
            check(arr.shape == expected, "Wrong shape " + key)
            if key == "pose_sha256":
                check(arr.dtype.kind == "U" and all(re.fullmatch("[0-9a-f]{64}", x) for x in arr.ravel()), key)
            else:
                check(np.isfinite(arr).all(), "Nonfinite " + key)
                if key == "embeddings":
                    check(arr.dtype == np.float32, "Non-float32 embeddings")
                if key in QC:
                    check(arr.min() >= 0, "Negative " + key)
            data[key] = arr[li[:, None], ri]
    check(data["ligand_atoms"].min() > 0 and data["pocket_atoms"].min() > 0 and
          data["covalent_max_delta_angstrom"].max() <= 0.01, "Invalid geometry")
    return data


def checked_matrix(path, subset, rows, boxes):
    candidate = subset == "candidates"
    ids = [r["molecule_uid" if candidate else "inchikey"] for r in rows]
    data = read_arrays(path, boxes, ids)
    for k, col in [("inchi_keys", "inchi_key" if candidate else "inchikey"),
                   ("canonical_smiles", "canonical_smiles" if candidate else "smiles_canon"),
                   ("strata", "tool" if candidate else "label")]:
        check(data[k].tolist() == [r[col] for r in rows], subset + " " + k)
    for sm, key in zip(data["canonical_smiles"], data["inchi_keys"]):
        mol = Chem.MolFromSmiles(str(sm))
        check(mol is not None and Chem.MolToInchiKey(mol) == key, "Changed chemistry: " + key)
    retries = {r["ligand_id"] for r in read(BRAF / "unresolved.csv")}
    for field, active in (("retry_mask", retries), ("explicit_h_mask", {SPECIAL_H})):
        if candidate or field in data:
            mask = data[field]
            check(mask.dtype == np.bool_ and mask.tolist() == [i in active for i in ids], field)
    local = {r["ligand_id"] for r in read(BRAF / "plan.csv") if r["site"] == "local" and r["subset"] == subset}
    li = np.array([i for i, k in enumerate(ids) if k in local])
    original = read_arrays(LOCAL[subset], boxes, [ids[i] for i in li])
    expected_status = dict(zip((ids[i] for i in li), original["opt_status"].tolist()))
    reserve = {r["ligand_id"]: r["opt_status"] for r in read(RUN / "braf_reserve/ligands.csv")
               if r["subset"] == subset}
    check(set(reserve) == set(ids) - local, "Reserve partition mismatch")
    expected_status.update(reserve)
    check(data["opt_status"].tolist() == [expected_status[i] for i in ids], subset + " opt_status")
    for key in PAIR:
        check(np.array_equal(data[key][li], original[key]), "Local audited rows changed: " + key)
    data["ids"] = np.array(ids)
    return data


def qc_summary(data):
    return dict(shape=data["embeddings"].shape,
                nonnegative_vina=int(np.sum(data["vina_scores"] >= 0)),
                zero_contacts=int(np.sum(data["geometric_cross_edge_counts"] == 0)),
                zero_ifp=int(np.sum(data["ifp_interaction_counts"] == 0)),
                max_bond_drift_angstrom=float(data["covalent_max_delta_angstrom"].max()))
