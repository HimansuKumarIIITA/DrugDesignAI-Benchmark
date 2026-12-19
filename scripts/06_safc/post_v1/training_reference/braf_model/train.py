"""Full BRAF 5x5 transfer heads. Inputs must first pass the upstream shard audit."""
import argparse
import csv
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

import preflight as qa
from preflight import HERE, check, sha, np
from head_model import TransferHead, apply_minmax, fit_fold_minmax, safe_load_state_dict, seed_everything
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import torch
from torch.utils.data import DataLoader, TensorDataset


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranking(y, scores):
    return dict(roc_auc=float(roc_auc_score(y, scores)), average_precision=float(average_precision_score(y, scores)))


def metrics(y, scores):
    tn, fp, fn, tp = confusion_matrix(y, scores >= 0.5, labels=[0, 1]).ravel().tolist()
    return dict(**ranking(y, scores), tn=tn, fp=fp, fn=fn, tp=tp,
                balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp))


@torch.inference_mode()
def predict(model, means, minimum, scale):
    values = apply_minmax(means, minimum, scale)
    check(np.isfinite(values).all(), "Nonfinite normalized inputs")
    model.eval()
    p = torch.sigmoid(model(torch.from_numpy(values))).numpy()
    check(p.shape == (len(values),) and np.isfinite(p).all(), "Invalid head scores")
    return p


def fit_one(train, means, candidates, y, split, head, work):
    rep, fold, seed, tr, va = split
    seed_everything(seed)
    ids = train["ids"]
    minimum, scale, mask = fit_fold_minmax(train["embeddings"].reshape(-1, 128),
                                          np.repeat(ids, 50), ids[tr])
    check(mask.sum() == len(tr) * 50 and not mask.reshape(len(ids), 50)[va].any(), "Scaler leakage")
    x = apply_minmax(means[tr], minimum, scale)
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y[tr].astype(np.float32)))
    loader = DataLoader(data, batch_size=head["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = TransferHead(128)
    optimizer = torch.optim.Adam(model.parameters(), lr=head["learning_rate"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(head["epochs"]):
        losses = []
        for features, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features), target)
            check(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    validation = predict(model, means[va], minimum, scale)
    generated = predict(model, candidates, minimum, scale)
    file = work / "models" / f"repeat_{rep:02d}_fold_{fold:02d}"
    weights = file.with_suffix(".pt")
    params = file.with_suffix(".npz")
    torch.save(model.state_dict(), weights)
    np.savez_compressed(params, minimum=minimum, scale=scale, train_ids=ids[tr], validation_ids=ids[va])

    # Replay each saved model from disk before accepting its scores.
    replay = TransferHead(128)
    replay.load_state_dict(safe_load_state_dict(str(weights), "cpu"), strict=True)
    with np.load(params, allow_pickle=False) as saved:
        check(np.array_equal(ids[tr], saved["train_ids"]) and np.array_equal(ids[va], saved["validation_ids"]),
              "Scaler members")
        for subset, expected in ((means[va], validation), (candidates, generated)):
            check(np.array_equal(predict(replay, subset, saved["minimum"], saved["scale"]), expected),
                  "Score replay mismatch")
    return validation, generated, dict(repeat=rep, fold=fold, model_seed=seed, split_seed=42 + rep,
                                       n_train=len(tr), n_validation=len(va), n_train_complexes=int(mask.sum()),
                                       n_positive_validation=int(y[va].sum()), loss=float(np.mean(losses)),
                                       checkpoint=str(weights.relative_to(work)), checkpoint_sha256=sha(weights),
                                       scaler=str(params.relative_to(work)), scaler_sha256=sha(params))


def ranks(scores, tools, included):
    """Descending, resolving ties using the original candidate CSV order, as upstream."""
    global_rank = np.full(len(scores), -1)
    tool_rank = np.full(len(scores), -1)
    counts = {}
    rank = 0
    for i in np.argsort(-scores, kind="stable"):
        if not included[i]:
            continue
        rank += 1
        global_rank[i] = rank
        counts[tools[i]] = counts.get(tools[i], 0) + 1
        tool_rank[i] = counts[tools[i]]
    return global_rank, tool_rank


def predictions(rows, candidate, scores, out):
    mean, sd = scores.mean(axis=0), scores.std(axis=0)
    check(scores.shape == (25, 1117) and np.isfinite(scores).all(), "Incomplete 25-member predictions")
    tools = candidate["strata"]
    retry, special = candidate["retry_mask"], candidate["explicit_h_mask"]
    names = ("safc_equiscore_tl", "excluding_dg_retry", "excluding_dg_and_special_h")
    orders = {k: ranks(mean, tools, mask) for k, mask in zip(
        names, [np.ones(len(rows), bool), ~retry, ~(retry | special)])}
    predictions = []
    for i, r in enumerate(rows):
        row = dict(r)
        row["source_static_vina_score"] = row.pop("vina_score")
        row.update(vina_ensemble_mean=candidate["vina_scores"][i].mean(),
                   vina_ensemble_best=candidate["vina_scores"][i].min(),
                   retry_mask=bool(retry[i]), explicit_h_mask=bool(special[i]),
                   opt_status=candidate["opt_status"][i], safc_equiscore_tl_score=float(mean[i]),
                   safc_equiscore_tl_score_std=float(sd[i]), safc_equiscore_tl_score_n_models=25,
                   safc_equiscore_tl_score_n_conformations=50, safc_equiscore_tl_predicted_active=bool(mean[i] >= .5))
        for name, (global_r, tool_r) in orders.items():
            row[name + "_global_rank"] = int(global_r[i]) if global_r[i] > 0 else ""
            row[name + "_tool_rank"] = int(tool_r[i]) if tool_r[i] > 0 else ""
        predictions.append(row)
    write(out / "candidate_predictions.csv", predictions)
    return dict(n=len(rows), n_unique_keys=len(set(candidate["inchi_keys"])),
                n_numerically_above_or_equal_0_5=int((mean >= .5).sum()),
                n_retry=int(retry.sum()), n_special_h=int(special.sum()),
                n_without_retries=int((~retry).sum()), n_without_retries_or_special_h=int((~(retry | special)).sum()))

def fit(train, cand, crows, frozen, head, work):
    ids, y, scaf, splits, reference = frozen
    check(np.array_equal(train["ids"], ids), "Frozen training order")
    (work / "models").mkdir()
    means = train["embeddings"].mean(axis=1)
    new = cand["embeddings"].mean(axis=1)
    oof = np.full((2570, 5), np.nan, dtype=np.float32)
    gen = np.full((25, 1117), np.nan, dtype=np.float32)
    members, models, folds = [], [], []
    methods = ["safc_equiscore_tl", "ecfp4_lr", "ecfp4_rf"]
    for split in splits:
        rep, fold, seed, tr, va = split
        index = rep * 5 + fold
        check(np.isnan(oof[va, rep]).all() and np.isnan(gen[index]).all(), "Duplicate assignment")
        val, new_val, metadata = fit_one(train, means, new, y, split, head, work)
        models.append(metadata)
        oof[va, rep], gen[index] = val, new_val
        for i in va:
            members.append(dict(repeat=rep, fold=fold, model_seed=seed, subset="oof", ligand_id=ids[i],
                                safc_equiscore_tl_score=float(oof[i, rep]), ecfp4_lr=reference[i, rep, 0],
                                ecfp4_rf=reference[i, rep, 1]))
        for uid, v in zip(cand["ids"], new_val):
            members.append(dict(repeat=rep, fold=fold, model_seed=seed, subset="candidates", ligand_id=uid,
                                safc_equiscore_tl_score=float(v), ecfp4_lr="", ecfp4_rf=""))
        for name, v in zip(methods, (val, reference[va, rep, 0], reference[va, rep, 1])):
            folds.append(dict(repeat=rep, fold=fold, model_seed=seed, method=name,
                              n=len(va), **metrics(y[va], v)))
        print(f"PASS repeat={rep} fold={fold} seed={seed} validation={len(va)} candidates={len(new)}", flush=True)
    check(len(models) == 25 and len(members) == 40775 and np.isfinite(oof).all(), "Fold coverage")
    write(work / "model_manifest.csv", models)
    write(work / "members.csv", members)
    write(work / "fold_metrics.csv", folds)
    p = oof.mean(axis=1, dtype=np.float64).astype(np.float32)
    ecfp = reference.mean(axis=1)
    vina = train["vina_scores"]
    write(work / "oof_predictions.csv", [
        dict(ligand_id=k, scaffold=scaf[i], label=y[i], oof_repeats=5, oof_probability=float(p[i]),
             safc_equiscore_tl_predicted_active=bool(p[i] >= .5), ecfp4_lr=ecfp[i, 0], ecfp4_rf=ecfp[i, 1],
             vina_ensemble_mean=vina[i].mean(), vina_ensemble_best=vina[i].min(), opt_status=train["opt_status"][i])
        for i, k in enumerate(ids)])
    pooled = {name: metrics(y, score) for name, score in zip(methods, (p, ecfp[:, 0], ecfp[:, 1]))}
    pooled["negated_mean_vina"] = ranking(y, -vina.mean(axis=1))
    pooled["negated_best_vina"] = ranking(y, -vina.min(axis=1))
    reference_stats = json.loads((qa.REF / "summary.json").read_text())
    for key, name in (("LR", "ecfp4_lr"), ("RF", "ecfp4_rf")):
        for stat in ("roc_auc", "balanced_accuracy"):
            check(np.isclose(pooled[name][stat], reference_stats[key][stat], atol=1e-12, rtol=0),
                  "Frozen OOF baseline metric mismatch")
    return dict(oof=pooled, candidates=predictions(crows, cand, gen, work))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="Validate complete inputs only; do not fit")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, prov, trows, crows, boxes = qa.fixed_inputs()
    paths = dict(training=args.train.resolve(strict=True), candidates=args.candidates.resolve(strict=True))
    hashes = {k: sha(p) for k, p in paths.items()}
    check(len(set(hashes.values())) == 2, "Same archive used twice")
    train = qa.checked_matrix(paths["training"], "training", trows, boxes)
    cand = qa.checked_matrix(paths["candidates"], "candidates", crows, boxes)
    frozen = qa.frozen_splits(trows)
    print("PASS: BRAF 2570 training + 1117 candidates × 50 receptors, 25 scaffold folds", flush=True)
    if args.check:
        return
    dest = args.output.resolve()
    check(dest.parent == HERE and not dest.exists(), "Output must be a fresh child of braf_model")
    lock = (HERE / ".fit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(shutil.disk_usage(HERE).free > 3 * 1024**3, "Less than 3 GiB free")
    work = Path(tempfile.mkdtemp(prefix=".staging-", dir=HERE))
    print("Staging", work, flush=True)
    stats = fit(train, cand, crows, frozen, cfg["transfer_head"], work)
    check(hashes == {k: sha(p) for k, p in paths.items()}, "Input archives changed during training")
    check(qa.fixed_inputs()[1] == prov, "Runtime changed")
    summary = dict(status="complete", target="BRAF", cpu_threads=1, transfer_head=cfg["transfer_head"],
                   encoder=prov, aggregation="mean over 50 conformations; fold MinMax over train complexes only",
                   score="mean of 25 sigmoid outputs; member SD is not a confidence interval",
                   evaluation="mean of five OOF probabilities per compound; no threshold tuning",
                   input_sha256=hashes, source_pins=qa.PINS, n_training=2570, n_candidates=1117,
                   n_models=25, n_scaffolds=943, n_positive=2272, n_negative=298,
                   qc={k: qa.qc_summary(d) for k, d in [("training", train), ("candidates", cand)]},
                   scripts={f.name: sha(f) for f in (Path(__file__), Path(qa.__file__))},
                   output_sha256={str(f.relative_to(work)): sha(f) for f in sorted(work.rglob("*")) if f.is_file()},
                   metrics=stats)
    (work / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    check(not dest.exists(), "Output appeared during training")
    work.rename(dest)
    print("Published", dest, flush=True)


if __name__ == "__main__":
    main()
