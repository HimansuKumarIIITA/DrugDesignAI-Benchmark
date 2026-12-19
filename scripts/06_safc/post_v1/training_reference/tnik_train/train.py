#!/usr/bin/env python3
"""CPU-only TNIK LeadOpt transfer head and same-fold ECFP4+LR comparator."""
import argparse
import os
import json
from pathlib import Path
import shutil
import tempfile
import warnings

import preflight as qa
from preflight import check, panel, sha
from head_model import TransferHead, apply_minmax, fit_fold_minmax, seed_everything
import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import torch
from torch.utils.data import DataLoader, TensorDataset

METHODS = ("equiscore_tl", "ecfp4_lr")
LR_ARGS = dict(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, tol=1e-6)


def fit_pair(matrix, ligand_ids, fp, labels, train, evaluation, seed, head, artifact):
    """Training rows index the development prefix; evaluation rows can include holdout."""
    seed_everything(seed)
    values = matrix.reshape(-1, 128)
    minimum, scale, mask = fit_fold_minmax(values, np.repeat(ligand_ids, matrix.shape[1]),
                                           ligand_ids[train])
    check(mask.sum() == len(train) * matrix.shape[1], "Scaler membership")
    check(not mask.reshape(matrix.shape[:2])[evaluation].any(), "Scaler leakage")
    X = apply_minmax(matrix.mean(axis=1), minimum, scale)
    loader = DataLoader(TensorDataset(torch.from_numpy(X[train]),
                                      torch.from_numpy(labels[train].astype(np.float32))),
                        batch_size=head["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = TransferHead(128)
    optimizer = torch.optim.Adam(model.parameters(), lr=head["learning_rate"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(head["epochs"]):
        losses = []
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            check(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    model.eval()
    with torch.inference_mode():
        output = torch.sigmoid(model(torch.from_numpy(X[evaluation]))).numpy()
    lr = LogisticRegression(**LR_ARGS, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr.fit(fp[train], labels[train])
    check(lr.classes_.tolist() == [0, 1], "LR classes")
    pred = np.column_stack([output, lr.predict_proba(fp[evaluation])[:, 1]])
    check(np.isfinite(pred).all() and np.all((0 <= pred) & (pred <= 1)), "Invalid probabilities")
    if artifact is not None:
        torch.save(model.state_dict(), artifact.with_suffix(".pt"))
        np.savez_compressed(artifact.with_suffix(".npz"), minimum=minimum, scale=scale,
                            training_ligands=ligand_ids[train],
                            lr_coef=lr.coef_, lr_intercept=lr.intercept_)
    return pred, float(np.mean(losses))


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0, 1]).ravel().tolist()
    return dict(n=len(y), positives=tp+fn, negatives=tn+fp,
                roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)),
                balanced_accuracy=.5 * (tp / (tp+fn) + tn / (tn+fp)),
                sensitivity=tp / (tp+fn), specificity=tn / (tn+fp),
                tn=tn, fp=fp, fn=fn, tp=tp)


def aggregate(rows, scores, subset, out):
    expected = 5 if subset == "oof" else 25
    check(scores.shape == (len(rows), expected, 2) and np.isfinite(scores).all(), subset + " coverage")
    summary = {}
    records = [dict(inchikey=r["inchikey"], molecule_chembl_id=r["molecule_chembl_id"],
                    scaffold=r["scaffold"], label=r["label"], members=expected,
                    assay_ic50_nM=r.get("ic50_nM", ""), is_rentosertib=r.get("is_rentosertib", ""))
               for r in rows]
    labels = [int(r["label"]) for r in rows]
    for col, name in enumerate(METHODS):
        mean = scores[:, :, col].mean(axis=1)
        sd = scores[:, :, col].std(axis=1, ddof=0)
        ranks = rankdata(-mean, method="average")
        summary[name] = metrics(labels, mean)
        for j, record in enumerate(records):
            record[name + "_probability"] = mean[j]
            record[name + "_member_sd"] = sd[j]
            record[name + "_rank"] = ranks[j]
            record[name + "_predicted_label"] = int(mean[j] >= .5)
            if record["is_rentosertib"] == "1":
                summary[name].update(rentosertib_rank=float(ranks[j]),
                                     rentosertib_probability=float(mean[j]))
    panel.write(out / (subset + "_predictions.csv"), records)
    return summary


def train(dev, held, splits, matrix, config, out):
    all_rows = dev + held
    ids = np.array([r["inchikey"] for r in all_rows])
    labels = np.array([int(r["label"]) for r in dev])
    fp = np.array([list(panel.fp(r)) for r in all_rows], dtype=float)
    test = np.arange(len(dev), len(all_rows))
    oof = np.full((len(dev), 5, 2), np.nan)
    panel_scores = np.full((len(held), 25, 2), np.nan)
    members, fold_stats = [], []
    (out / "models").mkdir()
    for rep, fold, seed, tr, va in splits:
        evaluation = np.concatenate([va, test])
        artifact = out / "models" / f"repeat_{rep}_fold_{fold}"
        scores, loss = fit_pair(matrix, ids, fp, labels, tr, evaluation, seed, config, artifact)
        check(np.isnan(oof[va, rep]).all() and np.isnan(panel_scores[:, 5*rep+fold]).all(),
              "Duplicate assignment")
        oof[va, rep] = scores[:len(va)]
        panel_scores[:, 5*rep+fold] = scores[len(va):]
        for row, values in zip(evaluation, scores):
            members.append(dict(repeat=rep, fold=fold, model_seed=seed,
                                subset="oof" if row < len(dev) else "holdout", inchikey=ids[row],
                                **dict(zip(METHODS, values))))
        for i, method in enumerate(METHODS):
            fold_stats.append(dict(repeat=rep, fold=fold, model_seed=seed, method=method, n_train=len(tr),
                                   last_epoch_train_loss=loss if i == 0 else "",
                                   **metrics(labels[va], scores[:len(va), i])))
        print(f"CPU repeat={rep} fold={fold} seed={seed} succeeded", flush=True)
    panel.write(out / "members.csv", members)
    panel.write(out / "fold_metrics.csv", fold_stats)
    return dict(oof=aggregate(dev, oof, "oof", out),
                holdout=aggregate(held, panel_scores, "holdout", out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("split-check", "check", "fit"))
    ap.add_argument("--output", type=Path, default=qa.HERE / "results")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    head, prov = qa.checked_provenance()
    dev, held, splits = qa.checked_split()
    print("PASS: official CPU runtime, LeadOpt, split and all 25 reference folds", flush=True)
    if args.action == "split-check":
        return
    matrix, receipts, fingerprint = qa.fetch(prov, dev + held)
    check(matrix.shape == (385, 40, 128), "Model input shape")
    print("PASS: 16,720/16,720 verified; model subset 348 development + 37 holdout", flush=True)
    if args.action == "check":
        return
    out = args.output.resolve()
    check(out.parent == qa.HERE and not out.exists(), "Choose a fresh output directory in tnik_train")
    check(shutil.disk_usage(out.parent).free > 3 * 1024**3, "Insufficient space")
    work = Path(tempfile.mkdtemp(prefix=".train-", dir=qa.HERE))
    print("Staging", work, flush=True)
    results = train(dev, held, splits, matrix, head, work)
    panel.write(work / "embedding_receipts.csv", receipts)
    run = dict(status="complete", target="TNIK", cpu_threads=1, transfer_head=head,
               aggregation="all 40 receptor vectors, arithmetic mean, train-fold complex MinMax",
               ligand_reference=dict(**LR_ARGS, bits=2048, morgan_radius=2, includeChirality=True),
               positive_label=1, encoder=prov, input_hashes=fingerprint, split_summary_sha256=qa.SUMMARY_SHA,
               n_features_checked=16720, n_dev=348, n_holdout=37, prediction_counts=dict(oof=5, holdout=25),
               zero_ifp=sum(r["zero_ifp"] for r in receipts),
               zero_contacts=sum(r["zero_contacts"] for r in receipts), metrics=results,
               scripts={p.name: sha(p) for p in [Path(__file__), Path(qa.__file__)]},
               output_sha256={str(p.relative_to(work)): sha(p) for p in sorted(work.rglob("*")) if p.is_file()})
    (work / "summary.json").write_text(json.dumps(run, indent=2, sort_keys=True, allow_nan=False) + "\n")
    check(not out.exists(), "Output created concurrently")
    work.rename(out)
    print("Published", out, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
