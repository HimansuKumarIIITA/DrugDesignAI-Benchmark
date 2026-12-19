#!/usr/bin/env python3
"""Freeze TNIK retrospective holdout and development folds before fitting."""
import argparse
import csv
import hashlib
import json
import math
import platform
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
ASSAY = "CHEMBL6130659"
RENT = "ZVDNXHUSIKGTSF-UHFFFAOYSA-N"
DOCS = {"CHEMBL5729482", "CHEMBL5729484", "CHEMBL6127114"}
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
LIG = "chembl_internal_augmented_bindingdb_negatives_old57_docked"
TYPES = {"IC50", "Ki", "Kd"}
SEEDS = range(42, 47)


def check(test, detail):
    if not test:
        raise ValueError(detail)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows):
    group = {r["inchikey"]: r for r in rows}
    check(len(rows) == len(group), "duplicate full keys")
    return group


@lru_cache(None)
def standardize(smiles):
    # CX extensions without valid RDKit syntax are stripped for cross-library
    # exclusion only. No means of recovering missing stereo is assumed.
    mol = Chem.MolFromSmiles(smiles)
    recovered = mol is None
    if recovered and " |" in smiles:
        mol = Chem.MolFromSmiles(smiles.split(" |")[0])
    check(mol is not None, "invalid structure: " + smiles)
    parent = std.Uncharger().uncharge(std.FragmentParent(mol))
    Chem.SanitizeMol(parent)
    return Chem.MolToInchiKey(parent), Chem.MolToSmiles(parent), recovered


def describe(row):
    k, smi, recovered = standardize(row["smiles_canon"])
    check(k == row["inchikey"] and not recovered, f"Unexpected standardized structure {k}")
    mol = Chem.MolFromSmiles(smi)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    check(scaffold, f"Empty scaffold {k}")
    return dict(inchikey=k, smiles_canon=row["smiles_canon"], parent_smiles=smi,
                connectivity=k[:14], scaffold=scaffold)


def fp(row):
    return FP.GetFingerprint(Chem.MolFromSmiles(row["parent_smiles"]))


def evidence(rel, value):
    v = float(value)
    check(v > 0 and math.isfinite(v) and rel in {"=", "<", ">", "<=", ">="},
          f"invalid measurement {rel}{value}")
    if v <= 100 and rel in {"=", "<", "<="}:
        return "1"
    if v >= 10000 and rel in {"=", ">", ">="}:
        return "0"
    return "middle" if rel == "=" else "ambiguous_bound"


def joined(values):
    return "|".join(sorted(set(values) - {""}))


def assign_folds(rows):
    # Match equiscore_tl_v1 scaffold grouping, shuffle and greedy objective.
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["scaffold"]].append(i)
    total = sum(int(r["label"]) for r in rows)
    target = np.array([len(rows), total, len(rows) - total], dtype=float) / 5
    assignments, counts = [], []
    for repeat, seed in enumerate(SEEDS):
        items = list(groups.values())
        np.random.default_rng(seed).shuffle(items)
        load = np.zeros((5, 3), dtype=float)
        folds = [[] for _ in range(5)]
        for indices in sorted(items, key=len, reverse=True):
            pos = sum(int(rows[i]["label"]) for i in indices)
            added = np.array([len(indices), pos, len(indices) - pos], dtype=float)
            cost = np.square((load + added) / np.maximum(target, 1)).sum(axis=1)
            fold = int(np.argmin(cost))
            folds[fold].extend(indices)
            load[fold] += added
        check(sorted(i for indices in folds for i in indices) == list(range(len(rows))),
              "Incomplete fold partition")
        for fold, indices in enumerate(folds):
            subset = [rows[i] for i in sorted(indices)]
            other = [rows[i] for i in sorted(set(range(len(rows))) - set(indices))]
            for group in ("connectivity", "scaffold"):
                check({r[group] for r in subset}.isdisjoint(r[group] for r in other),
                      f"cross-fold overlap: {group}")
            check({r["label"] for r in subset} == {"0", "1"}, "one-class fold")
            counts.append(dict(repeat=repeat, fold=fold, n=len(indices),
                               positive=int(load[fold, 1]), negative=int(load[fold, 2])))
            for r in subset:
                assignments.append(dict(repeat=repeat, fold=fold, split_seed=seed,
                                        model_seed=42 + repeat * 1000 + fold,
                                        inchikey=r["inchikey"], ligand_id=r["inchikey"],
                                        scaffold=r["scaffold"], label=r["label"]))
    return assignments, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tnik", type=Path, default=HERE.parents[2] / "tnik")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    root, out = args.tnik, args.output
    check(not out.exists(), "Choose a new output directory to avoid overwriting splits")
    chemistry = root / "data/processed/chembl"
    files = dict(docked=chemistry / f"{LIG}418.csv",
                 historical=chemistry / f"{LIG}417_no_rentosertib.csv",
                 obs=chemistry / "chembl_observations.csv",
                 raw_union=root / "data/raw/chembl/activities_CHEMBL4527.csv",
                 bindingdb=root / "logs/bindingdb_raw.json",
                 coverage=root / "graphs/manifests/graph_manifest_balanced40_augmented_old57_docked418.csv")
    base = index(read(files["docked"]))
    old = index(read(files["historical"]))
    check(len(base) == 418 and base == {**old, RENT: base[RENT]} and RENT not in old,
          "417/418 inconsistency")
    obs = read(files["obs"])
    raw = {r["activity_id"]: r for r in read(files["raw_union"])}
    check(len(obs) == len(raw) == len({r["activity_id"] for r in obs}), "ChEMBL coverage")
    db = json.loads(files["bindingdb"].read_text())["getLindsByUniprotsResponse"]["affinities"]
    table = defaultdict(list)
    for r in obs:
        check(all(r[k] == v for k, v in raw[r["activity_id"]].items()), "ChEMBL mismatch")
        check(r["standard_type"] in TYPES and r["standard_units"] == "nM" and
              r["target_chembl_id"] == "CHEMBL4527" and float(r["confidence_score"]) >= 8,
              "ChEMBL contract")
        k, _, fallback = standardize(r["canonical_smiles"])
        check(k == r["inchikey"] and not fallback, f"ChEMBL key mismatch {k}")
        table[k].append(dict(inchikey=k, source="chembl", activity_or_monomer=r["activity_id"],
                             assay=r["assay_chembl_id"], document=r["document_chembl_id"],
                             pmid="", doi="", type=r["standard_type"], cx_recovered=False,
                             relation=r["standard_relation"], nM=r["standard_value"],
                             support=evidence(r["standard_relation"], r["standard_value"])))
    for r in db:
        check(r["query"] == "TRAF2 and NCK-interacting protein kinase" and
              r["affinity_type"] in TYPES and r.get("affinity_units", "nM") == "nM",
              "BindingDB contract")
        k, _, fallback = standardize(r["smile"])
        match = re.fullmatch(r"([<>=]*)([0-9.]+)", r["affinity"].strip())
        check(match, "unrecognized BindingDB affinity")
        rel, val = match[1] or "=", match[2]
        table[k].append(dict(inchikey=k, source="bindingdb", activity_or_monomer=r["monomerid"],
                             assay="", document="", pmid=r["pmid"], doi=r["doi"],
                             type=r["affinity_type"], cx_recovered=fallback,
                             relation=rel, nM=val, support=evidence(rel, val)))

    panel_all = []
    for r in sorted(obs, key=lambda r: r["molecule_chembl_id"]):
        if r["assay_chembl_id"] != ASSAY:
            continue
        check(r["standard_relation"] == "=" and r["standard_type"] == "IC50" and
              r["document_chembl_id"] == "CHEMBL6127114", "assay contract")
        k = r["inchikey"]
        label = evidence("=", r["standard_value"])
        panel_all.append(dict(**describe(r), molecule_chembl_id=r["molecule_chembl_id"],
                              assay_chembl_id=ASSAY, document_chembl_id=r["document_chembl_id"],
                              activity_id=r["activity_id"], ic50_nM=r["standard_value"],
                              pIC50=9 - math.log10(float(r["standard_value"])),
                              label=label if label in {"0", "1"} else "",
                              source="chembl", in_legacy417=int(k in old), docked=int(k in base),
                              is_rentosertib=int(k == RENT)))
    panel = [r for r in panel_all if r["label"]]
    held = index(panel)
    check(len(index(panel_all)) == 46 and len({r["connectivity"] for r in panel_all}) == 46
          and len(held) == 37 and set(held) <= base.keys() and held[RENT]["ic50_nM"] == "7.8"
          and {r["molecule_chembl_id"] for r in panel if r["label"] == "0"} ==
          {"CHEMBL6147677", "CHEMBL6160699", "CHEMBL6164853"}, "panel mismatch")
    check({r["document"] for r in table[RENT] if r["document"]} == DOCS, "document list")
    blocked_keys = {r["inchikey"] for r in obs if r["document_chembl_id"] in DOCS}
    blocked_conn = {k[:14] for k in blocked_keys}
    check(set(held) <= blocked_keys, "assay outside blocked references")
    # Block cross-library sources linked by a structure in any of these documents.
    # This conservative bridge can exclude sources beyond the three articles.
    bridge = [r for k in blocked_keys for r in table[k] if r["source"] == "bindingdb"]
    pmids = {r["pmid"] for r in bridge if r["pmid"]}
    dois = {r["doi"] for r in bridge if r["doi"]}
    db_conn = {k[:14] for k, records in table.items() if any(
        r["pmid"] in pmids or r["doi"] in dois for r in records)}
    check("" not in pmids | dois, "blank identifier")
    blocked_scaffolds = {r["scaffold"] for r in panel}
    panel_fp = [fp(r) for r in panel]
    rent_fp = fp(held[RENT])
    covered = defaultdict(set)
    for r in read(files["coverage"]):
        covered[r["ligand_id"]].add((r["state_arm"], r["receptor_id"]))
    check(set(covered) == set(base) and len(covered[RENT]) == 40 and
          all(v == covered[RENT] for v in covered.values()), "legacy receptor coverage")
    def overlap(row, threshold):
        return (row["same_scaffold"] or row["similarity"] >= threshold)

    audit = []
    for k, r in sorted(base.items()):
        chem = describe(r)
        fingerprint = fp(chem)
        scores = DataStructs.BulkTanimotoSimilarity(fingerprint, panel_fp)
        match = panel[int(np.argmax(scores))]
        same = chem["scaffold"] in blocked_scaffolds
        records = table[k]
        check(any(t["source"] == ("chembl" if r["source"] == "chembl" else "bindingdb")
                  for t in records), "untraceable label " + k)
        support = {t["support"] for t in records}
        consistent = support == {r["label"]} and not any(t["cx_recovered"] for t in records)
        reasons = []
        if k in held:
            reasons.append("holdout")
        if k[:14] in blocked_conn:
            reasons.append("chembl_document")
        if k[:14] in db_conn:
            reasons.append("bindingdb_bridge")
        if same:
            reasons.append("same_scaffold")
        if not consistent:
            reasons.append("label_not_unanimous")
        row = dict(**chem, molecule_chembl_id=r["molecule_chembl_id"], label=r["label"],
                   source=r["source"], legacy_pActivity=r["pActivity"],
                   documents=joined(t["document"] for t in records),
                   pmids=joined(t["pmid"] for t in records), dois=joined(t["doi"] for t in records),
                   support=joined(support), n_records=len(records), label_supported=int(consistent),
                   heldout=int(k in held), in_legacy417=int(k in old),
                   doc_full_key=int(k in blocked_keys), doc_connectivity=int(k[:14] in blocked_conn),
                   bdb_blocked=int(k[:14] in db_conn), same_scaffold=int(same),
                   nearest_panel_inchikey=match["inchikey"], similarity=max(scores),
                   same_scaffold_rent=int(chem["scaffold"] == held[RENT]["scaffold"]),
                   similarity_rent=DataStructs.TanimotoSimilarity(fingerprint, rent_fp))
        for tag, threshold in (("primary", 0.80), ("sensitivity", 0.70)):
            flags = reasons + (["high_similarity"] if max(scores) >= threshold else [])
            row[f"exclusions_{tag}"] = "|".join(flags)
            row[f"development_{tag}"] = int(not flags)
        audit.append(row)

    summary = dict(assay=ASSAY, rentosertib=RENT, documents=sorted(DOCS),
                   bindingdb_pmids=sorted(pmids), bindingdb_dois=sorted(dois),
                   measurements_chembl=len(obs), measurements_bindingdb=len(db),
                   bindingdb_cx_recovered=sum(t["cx_recovered"] for rows in table.values() for t in rows),
                   original=len(base), original_connectivities=len({k[:14] for k in base}),
                   legacy_train=len(old), primary_panel_n=len(panel),
                   primary_panel_positive=sum(r["label"] == "1" for r in panel),
                   primary_panel_negative=sum(r["label"] == "0" for r in panel),
                   legacy_panel_overlap=len(set(old) & set(held)),
                   middle_n=len(panel_all) - len(panel),
                   original_covered_panel_all=sum(r["docked"] for r in panel_all),
                   original_covered_panel_binary=sum(r["docked"] for r in panel),
                   legacy_nearest_rent=max(r["similarity_rent"] for r in audit if r["in_legacy417"]),
                   legacy_sim_080_rent=sum(r["similarity_rent"] >= .80 for r in audit if r["in_legacy417"]),
                   legacy_scaffold_rent=sum(r["same_scaffold_rent"] for r in audit if r["in_legacy417"]),
                   python=platform.python_version(), numpy=np.__version__, rdkit=rdBase.rdkitVersion,
                   script_sha256=digest(Path(__file__)),
                   input_sha256={str(f.relative_to(root)): digest(f) for f in files.values()})
    outputs = {"holdout.csv": panel, "assay_all.csv": panel_all, "audit.csv": audit,
               "evidence.csv": [t for k in sorted(table) for t in table[k]]}
    for tag, threshold, suffix in (("primary", .80, ""), ("sensitivity", .70, "_sensitivity")):
        after_docs = [r for r in audit if not r["doc_connectivity"]]
        after_bridge = [r for r in after_docs if not r["bdb_blocked"]]
        after_scaffold = [r for r in after_bridge if not r["same_scaffold"]]
        after_similarity = [r for r in after_scaffold if r["similarity"] < threshold]
        eligible = [r for r in after_similarity if r["label_supported"]]
        check(eligible == [r for r in audit if r["development_" + tag]], "split mismatch")
        check(all(r["connectivity"] not in blocked_conn | db_conn and not overlap(r, threshold)
                  for r in eligible), "source, scaffold or similarity leakage")
        dev = [{field: r[field] for field in ("inchikey", "smiles_canon", "parent_smiles",
                                             "molecule_chembl_id", "connectivity", "scaffold",
                                             "label", "source")} for r in eligible]
        folds, fold_counts = assign_folds(dev)
        outputs[f"development{suffix}.csv"] = dev
        outputs[f"folds{suffix}.csv"] = folds
        outputs[f"fold_counts{suffix}.csv"] = fold_counts
        summary[tag] = dict(exclusion_threshold=threshold,
                            legacy_doc_only=sum(not r["doc_full_key"] for r in audit),
                            legacy_doc_scaffold_similarity=sum(not r["doc_full_key"] and
                                not overlap(r, threshold) for r in audit),
                            remaining_document_connectivity=len(after_docs),
                            remaining_bindingdb_source=len(after_bridge),
                            remaining_scaffold=len(after_scaffold),
                            remaining_similarity=len(after_similarity),
                            remaining_unanimous_label=len(eligible),
                            unique_scaffolds=len({r["scaffold"] for r in dev}),
                            unique_connectivity=len({r["connectivity"] for r in dev}),
                            labels=Counter(r["label"] for r in eligible),
                            source_labels=Counter(r["source"] + "_" + r["label"] for r in eligible),
                            max_similarity_to_rentosertib=max(r["similarity_rent"] for r in eligible),
                            max_similarity_to_panel=max(r["similarity"] for r in eligible))
    check(set(index(outputs["development_sensitivity.csv"])) <= set(index(outputs["development.csv"])),
          "sensitivity is not nested")
    out.mkdir(parents=True)
    for filename, rows in outputs.items():
        write(out / filename, rows)
    summary["output_sha256"] = {name: digest(out / name) for name in outputs}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
