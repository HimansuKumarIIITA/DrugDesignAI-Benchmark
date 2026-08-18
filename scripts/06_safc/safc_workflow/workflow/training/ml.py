#!/usr/bin/env python3
"""Train sklearn ML heads on the same SAFC features used by the DNN head."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = ROOT / "models"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


dnn_backend = load_module("dnn_backend", Path(__file__).resolve().parent / "dnn.py")


def build_estimator(model_name: str, seed: int):
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(C=3.0, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
        )
    if model_name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=8,
            min_samples_leaf=2,
            l2_regularization=0.01,
            random_state=seed,
        )
    if model_name == "logreg":
        return make_pipeline(
            RobustScaler(),
            LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=5000, random_state=seed
            ),
        )
    raise ValueError(f"Unknown --ml-model: {model_name}")


def predict_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(np.float32)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X).astype(np.float32)
        return (1.0 / (1.0 + np.exp(-scores))).astype(np.float32)
    return model.predict(X).astype(np.float32)


def load_feature_rows(graph_manifest: Path) -> pd.DataFrame:
    if not graph_manifest.exists():
        sys.exit(f"ERROR: {graph_manifest} not found. Run build_complex_features.py first.")
    gdf = pd.read_csv(graph_manifest)
    required_columns = {"ligand_id", "state_arm", "receptor_id", "file_path"}
    missing_columns = required_columns - set(gdf.columns)
    if missing_columns:
        sys.exit(
            f"ERROR: {graph_manifest} is missing columns: {sorted(missing_columns)}"
        )
    print(f"[ml] Graph manifest: {len(gdf)} rows, {gdf['ligand_id'].nunique()} ligands")

    feat_rows = []
    missing_paths = []
    for _, row in gdf.iterrows():
        fpath = dnn_backend.resolve_feature_path(graph_manifest, row["file_path"])
        if not fpath.exists():
            missing_paths.append(str(row["file_path"]))
            continue
        with open(fpath, "rb") as handle:
            data = pickle.load(handle)
        feature_vec = np.asarray(data.get("features"), dtype=np.float32)
        if feature_vec.shape != (128,):
            sys.exit(
                f"ERROR: {fpath} has feature shape {feature_vec.shape}; expected (128,)."
            )
        if not np.isfinite(feature_vec).all():
            sys.exit(f"ERROR: {fpath} contains non-finite feature values.")
        feat_rows.append({
            "ligand_id": row["ligand_id"],
            "state_arm": row["state_arm"],
            "receptor_id": row["receptor_id"],
            "feature_vec": feature_vec,
        })
    if missing_paths:
        sys.exit(
            "ERROR: Graph manifest references missing feature files, including: "
            + ", ".join(missing_paths[:5])
        )
    print(f"[ml] Loaded {len(feat_rows)} feature vectors")
    if not feat_rows:
        sys.exit("ERROR: No feature vectors loaded.")
    return pd.DataFrame(feat_rows)


def load_training_matrix(args: argparse.Namespace):
    manifest_path = Path(args.graph_manifest).resolve()
    feat_df = load_feature_rows(manifest_path)
    state_arms = sorted(feat_df["state_arm"].unique())
    print(f"[ml] State arms: {state_arms}")
    agg_df = dnn_backend.aggregate_features(feat_df, aggregator=args.aggregator, state_arms=state_arms)
    in_dim = int(agg_df.iloc[0]["feature_vec"].shape[0])
    print(f"[ml] Aggregated: {len(agg_df)} ligands, feature dim={in_dim}")

    internal_csv = Path(args.internal_csv).resolve()
    external_csv = Path(args.external_csv).resolve()
    if not internal_csv.exists():
        sys.exit(f"ERROR: {internal_csv} not found.")
    internal = pd.read_csv(internal_csv)
    dnn_backend.validate_metadata_identifiers(internal, internal_csv)
    if args.use_existing_labels:
        if "label" not in internal.columns:
            sys.exit(f"ERROR: {internal_csv} must contain 'label' when --use-existing-labels is set.")
        try:
            derived = dnn_backend.strict_binary_labels(
                internal["label"], str(internal_csv)
            )
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
    else:
        if "pActivity" not in internal.columns:
            sys.exit(f"ERROR: {internal_csv} must contain 'pActivity' for threshold-based labeling.")
        activity = pd.to_numeric(internal["pActivity"], errors="coerce")
        if activity.isna().any() or not np.isfinite(activity.to_numpy(dtype=float)).all():
            sys.exit(f"ERROR: {internal_csv} contains invalid pActivity values.")
        derived = (activity > args.label_threshold).astype(int)

    label_map = dict(zip(internal["inchikey"], derived))
    if "smiles_canon" in internal.columns:
        smiles_map = dict(zip(internal["inchikey"], internal["smiles_canon"]))
    elif "smiles" in internal.columns:
        smiles_map = dict(zip(internal["inchikey"], internal["smiles"]))
    else:
        if args.cv_split_mode == "scaffold":
            sys.exit(
                f"ERROR: {internal_csv} requires smiles_canon or smiles for scaffold CV."
            )
        smiles_map = dict(zip(internal["inchikey"], internal["inchikey"]))

    if external_csv.exists():
        warnings.warn(
            "--external-csv is retained for CLI compatibility but is not used for "
            "model selection or fitting; evaluate external data in a separate step.",
            FutureWarning,
        )

    agg_df["label"] = agg_df["ligand_id"].map(label_map)
    agg_df = agg_df.dropna(subset=["label"])
    agg_df["label"] = agg_df["label"].astype(int)
    internal_iks = set(internal["inchikey"].astype(str))
    featured_iks = set(agg_df["ligand_id"].astype(str))
    missing_internal = sorted(internal_iks - featured_iks)
    if missing_internal:
        sys.exit(
            "ERROR: Internal ligands are missing aggregated graph features, including: "
            + ", ".join(missing_internal[:5])
        )
    agg_internal = agg_df[agg_df["ligand_id"].isin(internal_iks)].copy()
    if agg_internal.empty:
        sys.exit("ERROR: No internal ligands with graph features found.")

    agg_internal["smiles_canon"] = agg_internal["ligand_id"].map(smiles_map)
    agg_internal["sampling_group"] = agg_internal["ligand_id"]
    if args.sampling_group == "scaffold":
        agg_internal["sampling_group"] = dnn_backend.scaffold_groups(agg_internal)

    X_all = np.stack(agg_internal["feature_vec"].values).astype(np.float32)
    y_all = agg_internal["label"].values.astype(np.float32)
    iks = agg_internal["ligand_id"].values
    n_pos = int((y_all == 1).sum())
    n_neg = int((y_all == 0).sum())
    print(f"[ml] Labels: {n_pos} active, {n_neg} inactive")
    return agg_internal, X_all, y_all, iks, in_dim, state_arms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sklearn ML heads on SAFC feature vectors.")
    parser.add_argument("--ml-model", default="rf", choices=["rf", "extra_trees", "svm", "hgb", "logreg"])
    parser.add_argument("--aggregator", default="mean", choices=["mean", "concat"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cv-split-mode",
        default="random",
        choices=["random", "scaffold"],
        help="Molecule-level stratified or Bemis-Murcko scaffold CV.",
    )
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--graph-manifest", default=str(dnn_backend.GRAPH_MANIFEST))
    parser.add_argument("--internal-csv", default=str(dnn_backend.INTERNAL_CSV))
    parser.add_argument("--external-csv", default=str(ROOT / "data" / "processed" / "_no_external.csv"))
    parser.add_argument("--label-threshold", type=float, default=dnn_backend.DEFAULT_LABEL_THRESHOLD)
    parser.add_argument("--use-existing-labels", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for ML-head checkpoints, metrics, and predictions. Defaults to models/safc_ml_<ml-model>.",
    )
    parser.add_argument("--train-sampling", default="none", choices=["none", "repeated_pos_undersample", "repeated_balanced_bootstrap"])
    parser.add_argument("--sampling-group", default="ligand", choices=["ligand", "scaffold"])
    parser.add_argument("--sampling-repeats", type=int, default=5)
    parser.add_argument("--sampling-target-ratio", type=float, default=1.0)
    args = parser.parse_args()

    if args.n_folds < 2:
        sys.exit("ERROR: --n-folds must be at least 2.")
    if args.sampling_repeats < 1:
        sys.exit("ERROR: --sampling-repeats must be at least 1.")
    if args.sampling_target_ratio <= 0:
        sys.exit("ERROR: --sampling-target-ratio must be positive.")

    split_seed = args.seed if args.split_seed is None else args.split_seed
    agg_internal, X_all, y_all, iks, in_dim, state_arms = load_training_matrix(args)
    print(
        f"[ml] ML head: {args.ml_model}; train_sampling={args.train_sampling} "
        f"(group={args.sampling_group}, repeats={args.sampling_repeats}, ratio={args.sampling_target_ratio:.3f})"
    )
    print(f"[ml] CV split seed: {split_seed}")

    model_dir = Path(args.output_dir) if args.output_dir else DEFAULT_MODEL_ROOT / f"safc_ml_{args.ml_model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = model_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    cv = dnn_backend.validated_cv_splits(
        agg_internal,
        y_all,
        n_folds=args.n_folds,
        seed=split_seed,
        mode=args.cv_split_mode,
    )
    fold_metrics = []
    fold_repeat_metrics = []
    fold_sizes = []
    checkpoint_groups: list[list[Path]] = []
    oof_preds = np.full(len(X_all), np.nan, dtype=np.float32)
    fold_assignments = np.full(len(X_all), -1, dtype=int)

    for fold_idx, (train_idx, val_idx) in enumerate(cv, start=1):
        print(f"\n{'=' * 50}")
        print(f"[ml] Fold {fold_idx}/{args.n_folds}")
        current_seed = args.seed + fold_idx - 1
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_val, y_val = X_all[val_idx], y_all[val_idx]
        repeat_train_sets = dnn_backend.build_resampled_train_sets(
            train_idx=train_idx,
            agg_internal=agg_internal,
            sampling_mode=args.train_sampling,
            group_mode=args.sampling_group,
            repeats=args.sampling_repeats,
            ratio=args.sampling_target_ratio,
            seed=current_seed,
        )
        repeat_preds = []
        repeat_metrics = []
        checkpoint_paths = []
        for repeat_idx, subset_idx in enumerate(repeat_train_sets, start=1):
            repeat_seed = current_seed + (repeat_idx - 1) * dnn_backend.REPEAT_SEED_OFFSET
            estimator = build_estimator(args.ml_model, repeat_seed)
            estimator.fit(X_train[subset_idx], y_train[subset_idx].astype(int))
            val_preds = predict_scores(estimator, X_val)
            if not np.isfinite(val_preds).all():
                raise RuntimeError(
                    f"fold {fold_idx}, repeat {repeat_idx} produced non-finite predictions"
                )
            val_met = dnn_backend.compute_metrics_from_scores(y_val, val_preds)
            repeat_preds.append(val_preds)
            repeat_metrics.append(val_met)
            if len(repeat_train_sets) == 1:
                ckpt_path = ckpt_dir / f"fold{fold_idx}.joblib"
            else:
                ckpt_path = ckpt_dir / f"fold{fold_idx}_repeat{repeat_idx}.joblib"
            joblib.dump(estimator, ckpt_path)
            checkpoint_paths.append(ckpt_path)
            print(
                f"  repeat {repeat_idx}/{len(repeat_train_sets)}  "
                f"AUC={val_met.get('auc_roc', float('nan')):.4f}  "
                f"PR-AUC={val_met.get('auc_pr', float('nan')):.4f}  -> {ckpt_path}"
            )

        val_preds = np.stack(repeat_preds, axis=0).mean(axis=0)
        val_met = dnn_backend.compute_metrics_from_scores(y_val, val_preds)
        oof_preds[val_idx] = val_preds
        fold_assignments[val_idx] = fold_idx
        fold_metrics.append(val_met)
        fold_repeat_metrics.append(repeat_metrics)
        checkpoint_groups.append(checkpoint_paths)
        fold_sizes.append({"fold": fold_idx, "n_train": int(len(X_train)), "n_val": int(len(X_val))})

        pd.DataFrame({
            "inchikey": iks[val_idx],
            "y_true": y_val.astype(int),
            "y_pred": val_preds,
        }).to_csv(model_dir / f"predictions_fold{fold_idx}.csv", index=False)
        print(
            f"  [fold {fold_idx}] ensemble  AUC={val_met.get('auc_roc', float('nan')):.4f}  "
            f"PR-AUC={val_met.get('auc_pr', float('nan')):.4f}  ACC={val_met.get('acc', float('nan')):.4f}"
        )

    if np.isnan(oof_preds).any() or (fold_assignments < 0).any():
        sys.exit("ERROR: OOF predictions were not populated for all ligands.")

    oof_metrics = dnn_backend.compute_metrics_from_scores(y_all, oof_preds)
    cv_summary = dnn_backend.summarize_cv_metrics(fold_metrics)
    if args.train_sampling == "repeated_balanced_bootstrap":
        sampling_unit = "ligand"
    elif args.train_sampling == "none":
        sampling_unit = "full_training_fold"
    else:
        sampling_unit = args.sampling_group
    inference_members = []
    for fold_idx, checkpoint_paths in enumerate(checkpoint_groups, start=1):
        for repeat_idx, checkpoint_path in enumerate(checkpoint_paths, start=1):
            if not checkpoint_path.is_file():
                raise RuntimeError(
                    f"Missing checkpoint for fold {fold_idx}, repeat {repeat_idx}"
                )
            inference_members.append({
                "fold": fold_idx,
                "repeat": repeat_idx,
                "checkpoint": checkpoint_path.relative_to(model_dir).as_posix(),
            })

    model_metadata = {
        "schema_version": 1,
        "scorer_backend": "sklearn",
        "ml_model": args.ml_model,
        "checkpoint_format": "joblib_estimator",
        "aggregator": args.aggregator,
        "state_arms": state_arms,
        "input_dim": int(in_dim),
        "seed": args.seed,
        "n_folds": args.n_folds,
        "split_seed": split_seed,
        "cv_split_mode": args.cv_split_mode,
        "label_source": "label" if args.use_existing_labels else "pActivity",
        "label_threshold": None if args.use_existing_labels else args.label_threshold,
        "class_mapping": {"inactive": 0, "active": 1},
        "train_sampling": args.train_sampling,
        "sampling_group_requested": args.sampling_group,
        "sampling_group_applied": args.train_sampling == "repeated_pos_undersample",
        "sampling_unit": sampling_unit,
        "ensemble_repeats": args.sampling_repeats,
        "sampling_target_ratio": args.sampling_target_ratio,
        "checkpoint_policy": "fit_once_per_cv_training_fold",
    }
    with open(model_dir / "model_meta.json", "w") as handle:
        json.dump(model_metadata, handle, indent=2)
    with open(model_dir / "inference_manifest.json", "w") as handle:
        json.dump({
            **model_metadata,
            "ensemble_policy": "mean_probability_across_all_cv_fold_members",
            "members": inference_members,
        }, handle, indent=2)

    with open(model_dir / "metrics_cv.json", "w") as handle:
        json.dump({
            "cv_type": args.cv_split_mode,
            "scorer_backend": "sklearn",
            "ml_model": args.ml_model,
            "n_folds": args.n_folds,
            "aggregator": args.aggregator,
            "split_seed": split_seed,
            "cv_split_mode": args.cv_split_mode,
            "label_source": "label" if args.use_existing_labels else "pActivity",
            "label_threshold": args.label_threshold,
            "train_sampling": args.train_sampling,
            "sampling_group": args.sampling_group,
            "sampling_group_applied": args.train_sampling == "repeated_pos_undersample",
            "sampling_unit": sampling_unit,
            "sampling_repeats": args.sampling_repeats,
            "sampling_target_ratio": args.sampling_target_ratio,
            "n_samples": int(len(X_all)),
            "fold_sizes": fold_sizes,
            "fold_metrics": [{k: float(v) for k, v in metric.items()} for metric in fold_metrics],
            "fold_repeat_metrics": [
                [{key: float(value) for key, value in repeat_metric.items()} for repeat_metric in repeat_list]
                for repeat_list in fold_repeat_metrics
            ],
            "cv_summary": {
                key: {sub_key: float(sub_value) for sub_key, sub_value in value.items()}
                for key, value in cv_summary.items()
            },
            "oof": {k: float(v) for k, v in oof_metrics.items()},
        }, handle, indent=2)

    pd.DataFrame({
        "inchikey": iks,
        "y_true": y_all.astype(int),
        "y_pred": oof_preds,
        "fold": fold_assignments,
    }).to_csv(model_dir / "predictions_cv.csv", index=False)
    print(
        f"\n[ml] OOF CV — AUC={oof_metrics.get('auc_roc', float('nan')):.4f}  "
        f"PR-AUC={oof_metrics.get('auc_pr', float('nan')):.4f}  "
        f"ACC={oof_metrics.get('acc', float('nan')):.4f}"
    )
    print(f"[ml] Done. Results in {model_dir}")


if __name__ == "__main__":
    main()
