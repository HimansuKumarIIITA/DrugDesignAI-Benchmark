"""Independent, read-only reconstruction of ablation summaries from exported assignments."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"


def rows(path):
    with path.open(newline="") as h:
        return list(csv.DictReader(h))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    summary = json.loads((OUT / "summary.json").read_text())
    check(summary["status"] == "verified", "Unverified")
    for directory, hashes in [(ROOT, "source_sha256"), (OUT, "output_sha256")]:
        for k, expected in summary[hashes].items():
            check(hashlib.sha256((directory / k).read_bytes()).hexdigest() == expected, k)
    frozen = rows(ROOT / "braf/ligand_reference/folds.csv")
    records = rows(OUT / "repeats.csv")
    check(len(records) == len(frozen) == 12850, "Repeat coverage")
    data = rows(OUT / "oof.csv")
    reference = rows(ROOT / "braf_model/results/oof_predictions.csv")
    check(len(data) == len(reference) == 2570, "OOF coverage")
    methods = list(summary["metrics"])
    check(len(methods) == 6 and set(data[0]) == {"ligand_id", *methods}, "Method list")
    index = {r["ligand_id"]: i for i, r in enumerate(reference)}
    repeat = np.full((len(data), 5, len(methods)), np.nan)
    for row, fold in zip(records, frozen):
        check(row["ligand_id"] == fold["inchikey"], "Identity mismatch")
        check(all(row[k] == fold[k] for k in ("repeat", "fold", "model_seed", "label", "scaffold")), "Assignment")
        uid, j = index[row["ligand_id"]], int(row["repeat"])
        check(np.isnan(repeat[uid, j]).all(), "Duplicate")
        repeat[uid, j] = [float(row[k]) for k in methods]
    check(np.isfinite(repeat).all(), "Missing")
    scores = repeat.mean(1).astype("float32")
    for i, (out, ref) in enumerate(zip(data, reference)):
        check(out["ligand_id"] == ref["ligand_id"], "Alignment")
        check(float(out["full_50"]) == float(ref["oof_probability"]), "Reference")
        check(np.array_equal([float(out[k]) for k in methods], scores[i]), "Averaging")
    y = [int(r["label"]) for r in reference]
    for j, method in enumerate(methods):
        p = scores[:, j]
        tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0, 1]).ravel()
        result = dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                      balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2, tn=tn, fp=fp, fn=fn, tp=tp)
        check(all(summary["metrics"][method][k] == v for k, v in result.items()), method)
    frames = rows(OUT / "frames.csv")
    for r in range(5):
        for method, n in [("full_50", 50), ("state_3skc", 10), ("single_3skc", 1), ("mixed_10", 10)]:
            fr = [x for x in frames if int(x["repeat"]) == r and x["method"] == method]
            check(len(fr) == len(set(x["receptor_key"] for x in fr)) == n, method)
            counts = [sum(x["template"] == state for x in fr) for state in ("3SKC", "2FB8", "1UWH")]
            check(counts == {"full_50": [10, 18, 22], "state_3skc": [10, 0, 0],
                             "single_3skc": [1, 0, 0], "mixed_10": [4, 3, 3]}[method], "State count")
    print("Verified: source/output hashes, 12,850 exact fold assignments, 6 methods, 2,570 pooled OOF rows, frames and metrics.")


if __name__ == "__main__":
    verify()
