#!/usr/bin/env python3
"""Benchmark classical transfer heads under the production resampling protocol.

The script consumes the same precomputed 128-dimensional graph features and
labels as ``11_train_equiscore_tl.py``. Every candidate sees identical
scaffold folds and repeated positive-undersampling subsets. Predictions are
averaged across repeats within each fold, matching the production DNN.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "scripts" / "11_train_equiscore_tl.py"
DEFAULT_MODEL_ROOT = ROOT / "models" / "transfer_head_benchmark_resample"
DEFAULT_CACHE = ROOT / "graphs" / "cache" / "aggregated_mean_all_existing_labels.npz"
DEFAULT_DNN_PREDICTIONS = ROOT / "models" / "transfer_head_benchmark_resample" / "dnn" / "predictions_cv.csv"


def load_training_module():
    spec = importlib.util.spec_from_file_location("safc_train11", TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def source_signature(paths: list[Path]) -> dict[str, dict[str, int]]:
    return {
        str(path.relative_to(ROOT)): {
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in paths
    }


def load_dataset(train11, cache_path: Path, rebuild_cache: bool) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    manifest_path = train11.GRAPH_MANIFEST
    internal_path = train11.INTERNAL_CSV
    sources = source_signature([manifest_path, internal_path])

    if cache_path.exists() and not rebuild_cache:
        cached = np.load(cache_path, allow_pickle=False)
        cached_sources = json.loads(str(cached["source_signature"].item()))
        if cached_sources == sources:
            frame = pd.DataFrame({
                "ligand_id": cached["ligand_ids"].astype(str),
                "smiles_canon": cached["smiles"].astype(str),
                "label": cached["labels"].astype(int),
            })
            frame["sampling_group"] = frame["ligand_id"]
            print(f"[benchmark] Loaded feature cache: {cache_path}")
            return cached["features"].astype(np.float32), cached["labels"].astype(int), frame
        print("[benchmark] Cache source signature changed; rebuilding")

    manifest = pd.read_csv(manifest_path)
    rows = []
    missing = 0
    started = time.time()
    for row in manifest.itertuples(index=False):
        feature_path = ROOT / row.file_path
        if not feature_path.exists():
            missing += 1
            continue
        with feature_path.open("rb") as handle:
            payload = pickle.load(handle)
        feature = np.nan_to_num(
            np.asarray(payload["features"], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        rows.append({
            "ligand_id": row.ligand_id,
            "state_arm": row.state_arm,
            "feature_vec": feature,
        })
    if missing:
        raise RuntimeError(f"Missing {missing} graph feature files")
    print(f"[benchmark] Loaded {len(rows)} graph vectors in {time.time() - started:.1f}s")

    feature_frame = pd.DataFrame(rows)
    state_arms = sorted(feature_frame["state_arm"].unique())
    aggregate = train11.aggregate_features(feature_frame, aggregator="mean", state_arms=state_arms)

    metadata = pd.read_csv(internal_path)
    if "label" not in metadata:
        raise RuntimeError(f"Expected existing label column in {internal_path}")
    labels = pd.to_numeric(metadata["label"], errors="raise").astype(int)
    label_map = dict(zip(metadata["inchikey"].astype(str), labels))
    smiles_map = dict(zip(metadata["inchikey"].astype(str), metadata["smiles_canon"].astype(str)))
    aggregate["label"] = aggregate["ligand_id"].map(label_map)
    aggregate["smiles_canon"] = aggregate["ligand_id"].map(smiles_map)
    aggregate = aggregate.dropna(subset=["label", "smiles_canon"]).reset_index(drop=True)
    aggregate["label"] = aggregate["label"].astype(int)
    aggregate["sampling_group"] = aggregate["ligand_id"]

    X = np.stack(aggregate["feature_vec"].to_numpy()).astype(np.float32)
    y = aggregate["label"].to_numpy(dtype=int)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        features=X,
        labels=y,
        ligand_ids=aggregate["ligand_id"].to_numpy(dtype=str),
        smiles=aggregate["smiles_canon"].to_numpy(dtype=str),
        source_signature=np.array(json.dumps(sources, sort_keys=True)),
    )
    print(f"[benchmark] Wrote feature cache: {cache_path}")
    return X, y, aggregate.drop(columns=["feature_vec"])


def make_estimator(name: str, seed: int, threads: int):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            bootstrap=True,
            n_jobs=threads,
            random_state=seed,
        )
    if name == "rf_regularized":
        return RandomForestClassifier(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=3,
            bootstrap=True,
            n_jobs=threads,
            random_state=seed,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=threads,
            random_state=seed,
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=10,
            l2_regularization=0.1,
            early_stopping=False,
            random_state=seed,
        )
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, random_state=seed),
        )
    if name == "rbf_svm":
        return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", random_state=seed))
    raise ValueError(f"Unknown model: {name}")


def predict_score(estimator, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=np.float64)
    return expit(np.asarray(estimator.decision_function(X), dtype=np.float64))


def finite_metrics(train11, y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = train11.compute_metrics_from_scores(y_true.astype(int), scores.astype(float))
    return {key: float(value) for key, value in metrics.items()}


def load_dnn_oof(path: Path, ligand_ids: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    if not path.exists():
        print(f"[benchmark] DNN predictions not found yet: {path}")
        return None
    frame = pd.read_csv(path).set_index("inchikey")
    missing = [ligand for ligand in ligand_ids if ligand not in frame.index]
    if missing:
        raise RuntimeError(f"DNN OOF predictions are missing {len(missing)} benchmark ligands")
    aligned = frame.loc[ligand_ids]
    if not np.array_equal(aligned["y_true"].to_numpy(dtype=int), y):
        raise RuntimeError("DNN labels do not align with the benchmark labels")
    return aligned["y_pred"].to_numpy(dtype=float)


def bootstrap_auc_differences(
    train11,
    y: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    seed: int,
    iterations: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    deltas = {"auc_roc": [], "auc_pr": [], "balanced_acc": []}
    n = len(y)
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        if np.unique(y[idx]).size < 2:
            continue
        cand_metrics = finite_metrics(train11, y[idx], candidate[idx])
        base_metrics = finite_metrics(train11, y[idx], baseline[idx])
        for key in deltas:
            deltas[key].append(cand_metrics[key] - base_metrics[key])
    result = {}
    for key, values in deltas.items():
        array = np.asarray(values, dtype=float)
        result[key] = {
            "delta": float(np.mean(array)),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["rf", "rf_regularized", "extra_trees", "hist_gb", "logistic", "rbf_svm"],
        choices=["rf", "rf_regularized", "extra_trees", "hist_gb", "logistic", "rbf_svm"],
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--sampling-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--dnn-predictions", type=Path, default=DEFAULT_DNN_PREDICTIONS)
    parser.add_argument("--no-save-models", action="store_true")
    args = parser.parse_args()

    if args.n_folds < 2 or args.repeats < 1 or args.sampling_ratio <= 0 or args.threads < 1:
        parser.error("folds/repeats/threads must be positive and folds >= 2")

    train11 = load_training_module()
    train11.configure_reproducibility(args.seed, deterministic=True)
    X, y, frame = load_dataset(train11, args.cache, args.rebuild_cache)
    print(f"[benchmark] Dataset: n={len(y)}, d={X.shape[1]}, positive={int(y.sum())}, negative={int((1-y).sum())}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = list(train11.scaffold_kfold(frame, n_folds=args.n_folds, seed=args.seed))
    oof = {name: np.full(len(y), np.nan, dtype=float) for name in args.models}
    fold_rows: list[dict] = []
    repeat_rows: list[dict] = []

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        repeat_sets = train11.build_resampled_train_sets(
            train_idx=train_idx,
            agg_internal=frame,
            sampling_mode="repeated_pos_undersample",
            group_mode="ligand",
            repeats=args.repeats,
            ratio=args.sampling_ratio,
            seed=args.seed + fold - 1,
        )
        print(f"[benchmark] Fold {fold}/{args.n_folds}: train={len(train_idx)}, val={len(val_idx)}")

        for name in args.models:
            started = time.time()
            repeat_predictions = []
            for repeat, local_idx in enumerate(repeat_sets, start=1):
                subset_idx = train_idx[local_idx]
                fit_seed = args.seed + fold * 10_000 + repeat
                estimator = make_estimator(name, seed=fit_seed, threads=args.threads)
                estimator.fit(X[subset_idx], y[subset_idx])
                scores = predict_score(estimator, X[val_idx])
                repeat_predictions.append(scores)
                repeat_metrics = finite_metrics(train11, y[val_idx], scores)
                repeat_rows.append({
                    "model": name,
                    "fold": fold,
                    "repeat": repeat,
                    "n_train": len(subset_idx),
                    "n_positive": int(y[subset_idx].sum()),
                    "n_negative": int((1 - y[subset_idx]).sum()),
                    **repeat_metrics,
                })
                if not args.no_save_models:
                    model_path = args.output_dir / name / "checkpoints" / f"fold{fold}_repeat{repeat}.joblib"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(estimator, model_path, compress=3)

            ensemble_scores = np.mean(np.stack(repeat_predictions), axis=0)
            oof[name][val_idx] = ensemble_scores
            fold_metrics = finite_metrics(train11, y[val_idx], ensemble_scores)
            fold_rows.append({
                "model": name,
                "fold": fold,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "elapsed_seconds": time.time() - started,
                **fold_metrics,
            })
            print(
                f"  {name:14s} AUC={fold_metrics['auc_roc']:.4f} "
                f"PR={fold_metrics['auc_pr']:.4f} BACC={fold_metrics['balanced_acc']:.4f} "
                f"({time.time() - started:.1f}s)"
            )

    if any(np.isnan(scores).any() for scores in oof.values()):
        raise RuntimeError("OOF predictions were not populated for every model")

    dnn_scores = load_dnn_oof(args.dnn_predictions, frame["ligand_id"].to_numpy(), y)
    if dnn_scores is not None:
        oof["dnn"] = dnn_scores

    summary_rows = []
    for name, scores in oof.items():
        summary_rows.append({"model": name, **finite_metrics(train11, y, scores)})
    summary = pd.DataFrame(summary_rows).sort_values(["auc_roc", "auc_pr"], ascending=False)

    prediction_frame = frame[["ligand_id", "smiles_canon", "label"]].copy()
    for name, scores in oof.items():
        prediction_frame[f"score_{name}"] = scores
    prediction_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(args.output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(repeat_rows).to_csv(args.output_dir / "repeat_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    comparisons = {}
    recommendation = {"baseline": "dnn", "recommended_model": None, "change_main_model": None}
    if dnn_scores is not None:
        for name in args.models:
            comparisons[name] = bootstrap_auc_differences(
                train11,
                y,
                oof[name],
                dnn_scores,
                seed=args.seed + sum(ord(char) for char in name),
                iterations=args.bootstrap_iterations,
            )
        best_name = summary.iloc[0]["model"]
        recommendation["recommended_model"] = best_name
        if best_name == "dnn":
            recommendation["change_main_model"] = False
            recommendation["reason"] = "DNN retains the highest OOF ROC-AUC."
        else:
            delta = comparisons[best_name]["auc_roc"]
            pr_delta = comparisons[best_name]["auc_pr"]
            promote = delta["ci95_low"] > 0.0 and pr_delta["ci95_low"] > -0.002
            recommendation["change_main_model"] = bool(promote)
            recommendation["reason"] = (
                "Challenger has a positive paired-bootstrap ROC-AUC CI and no material PR-AUC loss."
                if promote
                else "Challenger advantage is not robust enough under the preregistered promotion rule."
            )

    config = {
        "models": args.models,
        "n_folds": args.n_folds,
        "cv_split_mode": "scaffold",
        "sampling": "repeated_pos_undersample",
        "sampling_group": "ligand",
        "sampling_repeats": args.repeats,
        "sampling_target_ratio": args.sampling_ratio,
        "seed": args.seed,
        "threads": args.threads,
        "feature_aggregator": "mean",
        "feature_block": "all",
        "feature_scale": "estimator_specific",
        "bootstrap_iterations": args.bootstrap_iterations,
    }
    (args.output_dir / "benchmark_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output_dir / "paired_bootstrap_vs_dnn.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    (args.output_dir / "recommendation.json").write_text(json.dumps(recommendation, indent=2) + "\n")

    print("\n[benchmark] OOF summary")
    print(summary[["model", "auc_roc", "auc_pr", "balanced_acc", "specificity", "f1"]].to_string(index=False))
    print(f"[benchmark] Results: {args.output_dir}")


if __name__ == "__main__":
    main()
