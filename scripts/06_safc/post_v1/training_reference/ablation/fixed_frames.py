"""Complete 5 x 5 BRAF CV independently for each of the five presampled mixed ensembles."""
from pathlib import Path
import multiprocessing as mp
import json
import os
import fcntl
import tempfile
import fit as ab
import verify
from fit import HERE, ROOT, FULL, qa, check, read, write, sha, metrics, np, torch

MAIN = HERE / "results"


def train_draw(job):
    draw, index = job
    ab.plans = [schedules[draw]] * 5
    _, _, scores = ab.fit((ab.NAMES.index("mixed_10"), index))
    return draw, index, scores


def compare(a, b, draw, repeat=None):
    r = {"draw": draw, "frame_seed": ab.RNG_BASE + draw}
    if repeat is not None:
        r["repeat"] = repeat
    for key in ["roc_auc", "balanced_accuracy", "average_precision"]:
        r["mixed_" + key] = a[key]
        r["state_" + key] = b[key]
        r["delta_" + key] = a[key] - b[key]
    return r


def main():
    global schedules
    os.umask(0o077)
    lock = (HERE / ".fixed.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest = HERE / "fixed"
    check(not dest.exists(), "Already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    primary = ab.validate()
    verify.verify()
    cfg, prov, rows, _, boxes = qa.fixed_inputs()
    ab.head = cfg["transfer_head"]
    check(prov == primary["encoder"] and ab.head == primary["transfer_head"], "Runtime")
    schedules, exports = ab.schedule(boxes)
    saved = read(MAIN / "frames.csv")
    check([{k: str(v) for k, v in r.items()} for r in exports] == saved, "Different receptors")
    ab.ids, ab.y, scaffolds, ab.splits, _ = qa.frozen_splits(rows)
    data = qa.checked_matrix(FULL / "train.npz", "training", rows, boxes)
    check(np.array_equal(ab.ids, data["ids"]), "Training order")
    ab.original = data["embeddings"]
    ids, y, splits = ab.ids, ab.y, ab.splits
    index = {uid: i for i, uid in enumerate(ids)}
    state, mixed = (np.full((len(ids), 5), np.nan, dtype=np.float32) for _ in range(2))
    for r in read(MAIN / "repeats.csv"):
        i, j = index[r["ligand_id"]], int(r["repeat"])
        state[i, j], mixed[i, j] = float(r["state_3skc"]), float(r["mixed_10"])
    check(np.isfinite(state).all() and np.isfinite(mixed).all(), "Reference scores")
    fixed = np.full((5, len(ids), 5), np.nan, dtype=np.float32)
    print("PASS source and fixed-frame checks; starting five 25-fit reruns", flush=True)
    jobs = [(draw, item) for draw in range(5) for item in range(25)]
    with mp.get_context("fork").Pool(10) as pool:
        for n, (d, j, pred) in enumerate(pool.imap_unordered(train_draw, jobs), 1):
            rep, _, _, _, va = splits[j]
            check(np.isnan(fixed[d, va, rep]).all(), "Duplicate prediction")
            fixed[d, va, rep] = pred
            if rep == d:
                check(np.array_equal(pred, mixed[va, d]), ("Different refit", d, j))
            if n % 25 == 0:
                print(n, "of", len(jobs), "fits complete", flush=True)
    check(np.isfinite(fixed).all() and (fixed >= 0).all() and (fixed <= 1).all(), "Incomplete")
    means = fixed.mean(axis=2, dtype=np.float64).astype(np.float32)
    baseline = state.mean(axis=1, dtype=np.float64).astype(np.float32)
    check(np.array_equal(baseline, [float(r["state_3skc"]) for r in read(MAIN / "oof.csv")]), "Baseline")
    contrasts = [compare(metrics(y, scores), metrics(y, baseline), d) for d, scores in enumerate(means)]
    paired = [compare(metrics(y, fixed[d, :, j]), metrics(y, state[:, j]), d, j)
              for d in range(5) for j in range(5)]
    out = Path(tempfile.mkdtemp(prefix=".fixed-", dir=HERE))
    names = ["draw_" + str(i) for i in range(5)]
    write(out / "oof.csv", [
        dict(ligand_id=uid, state_3skc=float(baseline[i]), **dict(zip(names, map(float, means[:, i]))))
        for i, uid in enumerate(ids)])
    write(out / "repeats.csv", [
        dict(ligand_id=ids[i], repeat=j, fold=f, model_seed=seed, label=y[i], scaffold=scaffolds[i],
             state_3skc=float(state[i, j]), **dict(zip(names, map(float, fixed[:, i, j]))))
        for j, f, seed, _, va in splits for i in va])
    write(out / "contrasts.csv", contrasts)
    write(out / "paired_repeats.csv", paired)
    write(out / "frames.csv", [dict(draw=r["repeat"], frame_seed=r["frame_seed"], index=r["index"],
                                    template=r["template"], receptor_key=r["receptor_key"])
                              for r in exports if r["method"] == "mixed_10"])
    check(ab.validate() == primary, "Modified sources")
    verify.verify()
    sources = [Path(__file__), Path(ab.__file__), Path(verify.__file__), MAIN / "summary.json",
               MAIN / "frames.csv", MAIN / "repeats.csv", MAIN / "oof.csv"]
    stats = {key: float(np.mean([r[key] for r in contrasts])) for key in contrasts[0]
             if key not in ("draw", "frame_seed")}
    stats_rep = {key: float(np.mean([r[key] for r in paired])) for key in stats}
    summary = dict(status="verified", n_fits=125, n_draws=5, n_repeats=5, n_ligands=len(ids),
                   metric_summary_across_fixed_ensembles=stats, metric_summary_across_draw_repeat_pairs=stats_rep,
                   definition="mixed minus state_3skc. Mean of metrics, not metric of mean across ensembles.",
                   diagonal_max_abs_oof_error=0.0, head=ab.head, runtime=prov["runtime_versions"],
                   source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
                   output_sha256={p.name: sha(p) for p in sorted(out.iterdir())})
    (out / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    check(not dest.exists(), "Destination exists")
    out.rename(dest)
    print("PASS", stats, stats_rep, flush=True)


if __name__ == "__main__":
    main()
