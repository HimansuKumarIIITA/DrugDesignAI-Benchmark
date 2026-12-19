"""Read-only cross-check of the five fixed panels against the original diagonal assignments."""
import json
import hashlib
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from verify import ROOT, HERE, OUT, rows, verify, check

FIXED = HERE / "fixed"


def score(y, p):
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                balanced_accuracy=balanced_accuracy_score(y, p >= 0.5))


def validate():
    verify()
    summary = json.loads((FIXED / "summary.json").read_text())
    check(summary["status"] == "verified", "No completion marker")
    for base, key in [(ROOT, "source_sha256"), (FIXED, "output_sha256")]:
        for name, digest in summary[key].items():
            check(hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name)
    panels = rows(FIXED / "frames.csv")
    original = [r for r in rows(OUT / "frames.csv") if r["method"] == "mixed_10"]
    check(len(panels) == len(original) == 50, "Panel length")
    for a, b in zip(panels, original):
        check(a["draw"] == b["repeat"] and all(a[k] == b[k] for k in a if k != "draw"), "Panel")
    standard = rows(OUT / "repeats.csv")
    draws = rows(FIXED / "repeats.csv")
    full = rows(FIXED / "oof.csv")
    idx = {r["ligand_id"]: j for j, r in enumerate(full)}
    check(len(idx) == len(full) == 2570 and len(draws) == len(standard) == 12850, "Shape")
    mat = np.full((2570, 5, 6), np.nan)
    y = np.full(2570, -1)
    fields = ["state_3skc"] + ["draw_" + str(x) for x in range(5)]
    for a, b in zip(draws, standard):
        check(all(a[k] == b[k] for k in ("ligand_id", "label", "repeat", "fold",
                                        "model_seed", "scaffold", "state_3skc")), "Alignment")
        check(a["draw_" + a["repeat"]] == b["mixed_10"], "Diagonal")
        i, j = idx[a["ligand_id"]], int(a["repeat"])
        mat[i, j] = [float(a[k]) for k in fields]
        y[i] = int(a["label"])
    check(np.isfinite(mat).all() and y.sum() == 2272, "Coverage")
    mean = mat.mean(axis=1).astype(np.float32)
    check(np.array_equal(mean, [[float(r[k]) for k in fields] for r in full]), "Pooled outputs")
    for file, key, n in [("contrasts.csv", "metric_summary_across_fixed_ensembles", 5),
                         ("paired_repeats.csv", "metric_summary_across_draw_repeat_pairs", 25)]:
        records = rows(FIXED / file)
        check(len(records) == len({(r["draw"], r.get("repeat")) for r in records}) == n, "Multiplicity")
        for r in records:
            p = mean if n == 5 else mat[:, int(r["repeat"])]
            base = score(y, p[:, 0])
            comp = score(y, p[:, 1 + int(r["draw"])])
            for k in base:
                check(base[k] == float(r["state_" + k]) and comp[k] == float(r["mixed_" + k]) and
                      comp[k] - base[k] == float(r["delta_" + k]), "Difference")
        for k, val in summary[key].items():
            check(np.mean([float(r[k]) for r in records]) == val, "Summary mean")
    print("Verified: 5 panels, 64,250 OOF scores, 12,850 matching diagonal scores, pooled predictions, "
          "5 draw contrasts, 25 per-repeat contrasts, summary statistics.")


if __name__ == "__main__":
    validate()
