"""Run BRAF ablations against the exact frozen scaffold assignments and original 50-frame heads."""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIMARY = ROOT / "braf_model/results"
FULL = ROOT / "braf_reserve/full"
sys.path.insert(0, str(PRIMARY.parent))
import preflight as qa
from preflight import sha, check, np, read, Chem
import train as main_fit
from train import predict, write, metrics, TransferHead, fit_fold_minmax, apply_minmax, seed_everything
from train import torch, DataLoader, TensorDataset, safe_load_state_dict
from rdkit.Chem import rdFingerprintGenerator
import head_model

NAMES = ("single_3skc", "state_3skc", "mixed_10", "dnn_fp", "dnn_fp_vina", "full_50")
RNG_BASE = 20261219
PINS = {
    PRIMARY / "summary.json": "d505d0c8c203f294a48ebcb963d7de6cc443356868335641a5112af72e740dfd",
    FULL / "summary.json": "f32a11bd4a9a30798bffc38f92b25a102e7aa4b80fac0014e14c6e195ed01c38"
}


def schedule(boxes):
    states = ("3SKC", "2FB8", "1UWH")
    groups = [[i for i, box in enumerate(boxes) if box["template"] == key] for key in states]
    check(list(map(len, groups)) == [10, 18, 22], "Unexpected receptor groups")
    check([r["receptor_key"] for r in boxes] == sorted(r["receptor_key"] for r in boxes), "Receptor order")
    plans, exports = [], []
    for rep in range(5):
        rng = np.random.Generator(np.random.PCG64(RNG_BASE + rep))
        mixed = sorted(int(i) for g, n in zip(groups, [4, 3, 3]) for i in rng.choice(g, n, replace=False))
        check(len(set(mixed)) == 10, "Duplicate snapshot")
        plan = dict(single_3skc=groups[0][:1], state_3skc=groups[0], mixed_10=mixed,
                    full_50=list(range(50)))
        plans.append(plan)
        for method, indices in plan.items():
            for k in indices:
                exports.append(dict(method=method, repeat=rep, index=k, template=boxes[k]["template"],
                                    receptor_key=boxes[k]["receptor_key"],
                                    frame_seed=RNG_BASE + rep if method == "mixed_10" else ""))
    return plans, exports


def fit(job):
    k, index = job
    method = NAMES[k]
    rep, fold, seed, tr, va = splits[index]
    seed_everything(seed)
    if method.startswith("dnn_fp"):
        x = ligand_views[method][:, None, :]
    elif method == "full_50":
        x = original
    else:
        x = np.take(original, plans[rep][method], axis=1)
    n, frames, dim = x.shape
    means = x.mean(axis=1)
    lo, scale, mask = fit_fold_minmax(x.reshape(-1, dim), np.repeat(ids, frames), ids[tr])
    check(mask.sum() == frames * len(tr) and not mask.reshape(n, frames)[va].any(), "Fold leakage")
    xx = apply_minmax(means[tr], lo, scale)
    data = TensorDataset(torch.from_numpy(xx), torch.from_numpy(y[tr].astype(np.float32)))
    loader = DataLoader(data, batch_size=head["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = TransferHead(dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=head["learning_rate"])
    criterion = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(head["epochs"]):
        for features, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), target)
            check(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            optimizer.step()
    scores = predict(model, means[va], lo, scale)
    if method == "full_50":
        row = manifest[rep, fold]
        check(int(row["model_seed"]) == seed, "Model seed")
        with np.load(PRIMARY / row["scaler"], allow_pickle=False) as old:
            for col, arr in (("minimum", lo), ("scale", scale), ("train_ids", ids[tr]), ("validation_ids", ids[va])):
                check(np.array_equal(old[col], arr), "Mismatch in scaler or member IDs: " + col)
        params = safe_load_state_dict(str(PRIMARY / row["checkpoint"]), "cpu")
        check(set(params) == set(model.state_dict()), "Different parameter keys")
        for col, arr in model.state_dict().items():
            check(torch.equal(arr, params[col]), ("Mismatch in full-model weights", col, rep, fold))
        check(np.array_equal(scores, published[va, rep]), ("Full OOF mismatch", rep, fold))
    return k, index, scores


def validate():
    for f, h in PINS.items():
        check(sha(f) == h, f)
    primary = json.loads((PRIMARY / "summary.json").read_text())
    full = json.loads((FULL / "summary.json").read_text())
    check(primary["status"] == "complete" and primary["n_models"] == 25, "Primary result")
    check(full["status"] == "verified" and full["n_pairs"] == 184350, "Input audit")
    for f, h in primary["output_sha256"].items():
        check(sha(PRIMARY / f) == h, f)
    for f, h in primary["scripts"].items():
        check(sha(PRIMARY.parent / f) == h, f)
    check(sha(FULL / "train.npz") == primary["input_sha256"]["training"] == full["outputs"]["train.npz"],
          "Changed training matrix")
    return primary

def main():
    global ids, y, original, plans, ligand_views, splits, head, published, manifest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8, choices=range(1, 11))
    args = parser.parse_args()
    os.umask(0o077)
    guard = (HERE / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest = HERE / "results"
    check(not dest.exists(), "Results already exist")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    primary = validate()
    cfg, prov, train, _, boxes = qa.fixed_inputs()
    head = cfg["transfer_head"]
    check(prov == primary["encoder"] and head == primary["transfer_head"], "Runtime changed")
    plans, exports = schedule(boxes)
    frozen = qa.frozen_splits(train)
    ids, y, scaf, splits, _ = frozen
    data = qa.checked_matrix(FULL / "train.npz", "training", train, boxes)
    check(np.array_equal(ids, data["ids"]), "Training order")
    original = data["embeddings"]
    vina = data["vina_scores"]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fp = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(r["smiles_canon"]))
                   for r in train]).astype(np.float32)
    ligand_views = dict(dnn_fp=fp, dnn_fp_vina=np.column_stack(
        (fp, vina.mean(axis=1), vina.min(axis=1))).astype(np.float32))
    check(np.isfinite(ligand_views["dnn_fp_vina"]).all(), "NaN")
    n = len(ids)
    manifest = {(int(r["repeat"]), int(r["fold"])): r for r in read(PRIMARY / "model_manifest.csv")}
    records = [r for r in read(PRIMARY / "members.csv") if r["subset"] == "oof"]
    check(len(manifest) == 25 and len(records) == 12850, "Published folds")
    reference = {(r["ligand_id"], int(r["repeat"]), int(r["fold"])): float(r["safc_equiscore_tl_score"])
                 for r in records}
    published = np.full((n, 5), np.nan, dtype=np.float32)
    for rep, fold, seed, tr, va in splits:
        published[va, rep] = [reference[ids[i], rep, fold] for i in va]
    check(np.isfinite(published).all(), "Missing primary scores")
    print("PASS: identities, SHA256, scaffold splits; starting 150 fits", flush=True)
    oof = np.full((len(NAMES), n, 5), np.nan, dtype=np.float32)
    jobs = [(k, i) for i in range(25) for k in (5, 0, 1, 2, 3, 4)]
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for count, (k, i, values) in enumerate(pool.imap_unordered(fit, jobs), 1):
            rep, fold, seed, tr, va = splits[i]
            check(np.isnan(oof[k, va, rep]).all(), "Duplicate validation prediction")
            oof[k, va, rep] = values
            if count % 10 == 0:
                print(count, "of", len(jobs), "fits done", flush=True)
    check(np.isfinite(oof).all() and (oof >= 0).all() and (oof <= 1).all(), "Invalid predictions")
    means = oof.mean(axis=2, dtype=np.float64).astype(np.float32)
    original_oof = read(PRIMARY / "oof_predictions.csv")
    check([r["ligand_id"] for r in original_oof] == ids.tolist(), "Original OOF order")
    check(np.array_equal(means[-1], [float(r["oof_probability"]) for r in original_oof]), "Pooled OOF mismatch")
    verify = validate()
    check(verify == primary, "Changed sources")
    work = Path(tempfile.mkdtemp(prefix=".outputs-", dir=HERE))
    write(work / "frames.csv", exports)
    write(work / "oof.csv", [dict(ligand_id=uid, **dict(zip(NAMES, map(float, means[:, i]))))
                             for i, uid in enumerate(ids)])
    write(work / "repeats.csv", [
        dict(ligand_id=ids[i], repeat=rep, fold=fold, model_seed=seed, label=y[i], scaffold=scaf[i],
             **dict(zip(NAMES, map(float, oof[:, i, rep]))))
        for rep, fold, seed, tr, va in splits for i in va])
    repeat_stats = [dict(method=method, repeat=j, **metrics(y, oof[k, :, j]))
                    for k, method in enumerate(NAMES) for j in range(5)]
    write(work / "repeat_metrics.csv", repeat_stats)
    stats = {m: metrics(y, values) for m, values in zip(NAMES, means)}
    check(stats["full_50"] == primary["metrics"]["oof"]["safc_equiscore_tl"], "Primary scores")
    sources = list(PINS) + [Path(__file__), Path(qa.__file__), Path(main_fit.__file__), FULL / "train.npz",
                            qa.REF / "folds.csv", qa.BRAF / "boxes.csv", qa.BRAF / "inputs/train.csv"]
    summary = dict(status="verified", n_ligands=n, n_repeats=5, n_folds=5, n_fits=len(jobs),
                   full_retrained_25_sets_of_weights_identical=True, full_max_abs_oof_error=0.0,
                   metrics=stats, mixed10_draw="PCG64(seed=20261219+repeat); 3SKC 4, 2FB8 3, 1UWH 3",
                   runtime=prov["runtime_versions"], checkpoint_sha256=prov["checkpoint_sha256"],
                   head=head, head_model_sha256=sha(head_model.__file__),
                   source_sha256={str(f.relative_to(ROOT)): sha(f) for f in sources},
                   output_sha256={p.name: sha(p) for p in sorted(work.iterdir())})
    (work / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    check(not dest.exists(), "Destination already exists")
    work.rename(dest)
    print("PASS", stats, flush=True)


if __name__ == "__main__":
    main()
