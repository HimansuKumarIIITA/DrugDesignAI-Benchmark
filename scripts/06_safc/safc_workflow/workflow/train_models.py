#!/usr/bin/env python3
"""Benchmark all SAFC model families and select a primary model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DNN_SCRIPT = ROOT / "workflow" / "training" / "dnn.py"
ML_SCRIPT = ROOT / "workflow" / "training" / "ml.py"
DEFAULT_MODELS = "dnn_bce,dnn_focal,rf,extra_trees,svm,hgb,logreg"
DEFAULT_SAMPLINGS = "none,repeated_balanced_bootstrap"
DEFAULT_SPLITS = "random,scaffold"
DEFAULT_AGGREGATORS = "mean,concat"


def csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def metric_value(metrics: dict, key: str) -> float:
    value = float(metrics.get("oof", {}).get(key, float("nan")))
    return value if math.isfinite(value) else float("nan")


def resolve_label_source(csv_path: Path, requested: str) -> str:
    columns = set(pd.read_csv(csv_path, nrows=0).columns)
    if requested == "auto":
        if "label" in columns:
            return "label"
        if "pActivity" in columns:
            return "pactivity"
        raise ValueError(
            f"{csv_path} must contain either a binary 'label' column or a numeric 'pActivity' column"
        )
    required = "label" if requested == "label" else "pActivity"
    if required not in columns:
        raise ValueError(f"--label-source {requested} requires column {required!r} in {csv_path}")
    return requested


def validate_label_source(csv_path: Path, label_source: str) -> None:
    """Fail before the sweep if identifiers or labels are ambiguous."""
    frame = pd.read_csv(csv_path)
    if "inchikey" not in frame.columns:
        raise ValueError(f"{csv_path} must contain an 'inchikey' column")
    identifiers = frame["inchikey"].astype("string")
    if identifiers.isna().any() or identifiers.str.strip().eq("").any():
        raise ValueError(f"{csv_path} contains missing or blank inchikey values")
    if identifiers.duplicated().any():
        duplicates = sorted(identifiers[identifiers.duplicated(keep=False)].unique())
        raise ValueError(f"{csv_path} contains duplicate inchikey values: {duplicates[:5]}")

    column = "label" if label_source == "label" else "pActivity"
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not values.map(math.isfinite).all():
        raise ValueError(f"{csv_path} contains non-numeric or non-finite {column} values")
    if label_source == "label":
        observed = set(values.astype(float).unique())
        if not observed.issubset({0.0, 1.0}):
            raise ValueError(
                f"{csv_path} label values must be exactly 0 or 1; observed {sorted(observed)}"
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_input_name(path: Path) -> str:
    """Describe an input without recording a machine-specific absolute path."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return f"external/{path.name}"


def resolve_feature_path(manifest_path: Path, value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    root_candidate = ROOT / path
    manifest_candidate = manifest_path.parent / path
    if root_candidate.is_file():
        return root_candidate
    return manifest_candidate


def fingerprint_inputs(graph_manifest: Path, internal_csv: Path) -> dict:
    """Fingerprint the manifest, every referenced feature file, and labels."""
    manifest = pd.read_csv(graph_manifest)
    if "file_path" not in manifest.columns:
        raise ValueError(f"{graph_manifest} must contain a 'file_path' column")
    feature_digest = hashlib.sha256()
    for row_number, value in enumerate(manifest["file_path"].tolist(), start=1):
        feature_path = resolve_feature_path(graph_manifest, value)
        if not feature_path.is_file():
            raise FileNotFoundError(
                f"Feature file from manifest row {row_number} does not exist: {feature_path}"
            )
        feature_digest.update(str(row_number).encode())
        feature_digest.update(str(value).encode())
        feature_digest.update(sha256_file(feature_path).encode())
    return {
        "graph_manifest": {
            "path": portable_input_name(graph_manifest),
            "sha256": sha256_file(graph_manifest),
            "feature_file_count": int(len(manifest)),
            "feature_files_sha256": feature_digest.hexdigest(),
        },
        "internal_csv": {
            "path": portable_input_name(internal_csv),
            "sha256": sha256_file(internal_csv),
        },
    }


def candidate_provenance(
    args: argparse.Namespace,
    model_name: str,
    sampling: str,
    split_mode: str,
    aggregator: str,
) -> dict:
    backend = DNN_SCRIPT if model_name.startswith("dnn_") else ML_SCRIPT
    code_paths = [Path(__file__).resolve(), backend, DNN_SCRIPT]
    code = {
        portable_input_name(path): sha256_file(path)
        for path in sorted(set(code_paths))
    }
    parameters = {
        "model": model_name,
        "sampling": sampling,
        "split_mode": split_mode,
        "aggregator": aggregator,
        "n_folds": args.n_folds,
        "epochs": args.epochs if model_name.startswith("dnn_") else None,
        "batch_size": args.batch_size if model_name.startswith("dnn_") else None,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "ensemble_repeats": args.ensemble_repeats,
        "label_source": args.label_source,
        "label_threshold": args.label_threshold,
        "feature_scale": "robust" if model_name.startswith("dnn_") else "estimator_owned",
        "sampling_unit": "ligand" if sampling == "repeated_balanced_bootstrap" else "full_fold",
        "checkpoint_policy": "fixed_epochs" if model_name.startswith("dnn_") else "fit_once",
    }
    software_versions = {"python": ".".join(map(str, sys.version_info[:3]))}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "rdkit"):
        try:
            software_versions[package] = version(package)
        except PackageNotFoundError:
            software_versions[package] = "not-installed"
    return {
        "schema_version": 1,
        "inputs": args.input_fingerprint,
        "parameters": parameters,
        "code_sha256": code,
        "software_versions": software_versions,
    }


def provenance_digest(provenance: dict) -> str:
    canonical = json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def cached_run_is_complete(run_dir: Path, metrics_path: Path) -> bool:
    """Require usable metrics and every portable inference artifact."""
    inference_path = run_dir / "inference_manifest.json"
    required_outputs = (
        metrics_path,
        inference_path,
        run_dir / "model_meta.json",
        run_dir / "predictions_cv.csv",
    )
    if not all(path.is_file() for path in required_outputs):
        return False
    try:
        with open(metrics_path) as handle:
            metrics = json.load(handle)
        with open(inference_path) as handle:
            inference = json.load(handle)
        if not metrics.get("oof") or int(metrics.get("n_samples", 0)) < 1:
            return False
        members = inference.get("members", [])
        if not members:
            return False
        for member in members:
            if "checkpoint" not in member:
                return False
            if inference.get("scaler_format") and "scaler" not in member:
                return False
            for key in ("checkpoint", "scaler"):
                if key not in member:
                    continue
                relative_path = Path(member[key])
                artifact_path = (run_dir / relative_path).resolve()
                try:
                    artifact_path.relative_to(run_dir.resolve())
                except ValueError:
                    return False
                if relative_path.is_absolute() or not artifact_path.is_file():
                    return False
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def run_candidate(
    args: argparse.Namespace,
    model_name: str,
    sampling: str,
    split_mode: str,
    aggregator: str,
) -> Path:
    provenance = candidate_provenance(args, model_name, sampling, split_mode, aggregator)
    digest = provenance_digest(provenance)
    provenance["provenance_sha256"] = digest
    run_name = f"{model_name}__{sampling}__{split_mode}__{aggregator}__{digest[:12]}"
    run_dir = args.output_root / run_name
    metrics_path = run_dir / "metrics_cv.json"
    provenance_path = run_dir / "run_provenance.json"
    cached = None
    if provenance_path.is_file():
        try:
            with open(provenance_path) as handle:
                cached = json.load(handle)
        except (OSError, json.JSONDecodeError):
            cached = None
    if (
        cached == provenance
        and cached_run_is_complete(run_dir, metrics_path)
        and not args.force
    ):
        print(f"[train] Reusing {run_name}")
        return metrics_path

    run_dir.mkdir(parents=True, exist_ok=True)
    # A failed retraining must never leave an older metrics file looking valid.
    metrics_path.unlink(missing_ok=True)
    with open(provenance_path, "w") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True)

    common = [
        "--aggregator", aggregator,
        "--n-folds", str(args.n_folds),
        "--seed", str(args.seed),
        "--split-seed", str(args.split_seed),
        "--cv-split-mode", split_mode,
        "--graph-manifest", str(args.graph_manifest),
        "--internal-csv", str(args.internal_csv),
        "--label-threshold", str(args.label_threshold),
        "--output-dir", str(run_dir),
        "--train-sampling", sampling,
        "--sampling-repeats", str(args.ensemble_repeats),
        "--sampling-group", "ligand",
    ]
    if args.label_source == "label":
        common.append("--use-existing-labels")
    if model_name.startswith("dnn_"):
        command = [
            sys.executable,
            str(DNN_SCRIPT),
            "--loss", model_name.removeprefix("dnn_"),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--feature-scale", "robust",
            *common,
        ]
    else:
        command = [sys.executable, str(ML_SCRIPT), "--ml-model", model_name, *common]

    print(f"\n[train] Running {run_name}")
    subprocess.run(command, cwd=ROOT, check=True)
    if not cached_run_is_complete(run_dir, metrics_path):
        raise RuntimeError(f"Training backend did not produce a complete run bundle: {run_dir}")
    return metrics_path


def select_primary(
    output_root: Path,
    expected_splits: list[str],
    metrics_paths: list[Path] | None = None,
) -> pd.DataFrame:
    rows = []
    current_metrics = (
        sorted(metrics_paths)
        if metrics_paths is not None
        else sorted(output_root.glob("*/metrics_cv.json"))
    )
    for metrics_path in current_metrics:
        run_name = metrics_path.parent.name
        provenance_path = metrics_path.parent / "run_provenance.json"
        if provenance_path.is_file():
            with open(provenance_path) as handle:
                provenance = json.load(handle)
            params = provenance["parameters"]
            model_name = params["model"]
            sampling = params["sampling"]
            split_mode = params["split_mode"]
            aggregator = params["aggregator"]
        else:
            # Backward-compatible library use for pre-provenance result folders.
            parts = run_name.split("__")
            if len(parts) != 4:
                continue
            model_name, sampling, split_mode, aggregator = parts
        with open(metrics_path) as handle:
            metrics = json.load(handle)
        auc_roc = metric_value(metrics, "auc_roc")
        auc_pr = metric_value(metrics, "auc_pr")
        balanced_acc = metric_value(metrics, "balanced_acc")
        discrimination = (auc_roc + auc_pr) / 2.0
        rows.append({
            "model": model_name,
            "sampling": sampling,
            "split_mode": split_mode,
            "aggregator": aggregator,
            "n_samples": metrics.get("n_samples"),
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "balanced_acc": balanced_acc,
            "discrimination": discrimination,
            "run_dir": metrics_path.parent.name,
        })

    runs = pd.DataFrame(rows)
    if runs.empty:
        raise RuntimeError("No completed model metrics found")
    runs.to_csv(output_root / "all_runs.csv", index=False)

    grouped_rows = []
    candidate_cols = ["model", "sampling", "aggregator"]
    for key, group in runs.groupby(candidate_cols, sort=False):
        available = set(group["split_mode"])
        if not set(expected_splits).issubset(available):
            continue
        split_scores = {
            split: float(group.loc[group["split_mode"].eq(split), "discrimination"].iloc[0])
            for split in expected_splits
        }
        values = list(split_scores.values())
        if not all(math.isfinite(value) for value in values):
            continue
        robust_score = 0.8 * min(values) + 0.2 * max(values)
        grouped_rows.append({
            "model": key[0],
            "sampling": key[1],
            "aggregator": key[2],
            **{f"{split}_discrimination": value for split, value in split_scores.items()},
            "selection_score": robust_score,
        })

    ranking = pd.DataFrame(grouped_rows)
    if ranking.empty:
        raise RuntimeError("No candidate has all required split-mode results")
    ranking = ranking.sort_values(
        ["selection_score", "model", "sampling", "aggregator"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking.to_csv(output_root / "model_selection.csv", index=False)

    winner = ranking.iloc[0].to_dict()
    winner_runs = runs[
        runs["model"].eq(winner["model"])
        & runs["sampling"].eq(winner["sampling"])
        & runs["aggregator"].eq(winner["aggregator"])
    ].sort_values("split_mode")
    selection = {
        "primary_model": {
            "model": winner["model"],
            "sampling": winner["sampling"],
            "aggregator": winner["aggregator"],
            "selection_score": winner["selection_score"],
            "run_directories": dict(zip(winner_runs["split_mode"], winner_runs["run_dir"])),
            "inference_run_directory": (
                winner_runs.loc[winner_runs["split_mode"].eq("random"), "run_dir"].iloc[0]
                if winner_runs["split_mode"].eq("random").any()
                else winner_runs.iloc[0]["run_dir"]
            ),
            "inference_policy": (
                "Mean the probabilities from all members listed in the selected "
                "run's inference_manifest.json."
            ),
        },
        "selection_rule": (
            "For each split, discrimination=(OOF ROC-AUC + OOF PR-AUC)/2; "
            "selection_score=0.8*worst_split + 0.2*best_split."
        ),
        "required_split_modes": expected_splits,
        "ranking_csv": "model_selection.csv",
        "all_runs_csv": "all_runs.csv",
    }
    with open(output_root / "primary_model.json", "w") as handle:
        json.dump(selection, handle, indent=2)
    return ranking


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-manifest", type=Path, required=True)
    parser.add_argument("--internal-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "models" / "model_sweep")
    parser.add_argument(
        "--label-source",
        choices=["auto", "label", "pactivity"],
        default="auto",
        help="Use binary label, derive from pActivity, or detect automatically (default: auto).",
    )
    parser.add_argument("--label-threshold", type=float, default=7.0)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--samplings", default=DEFAULT_SAMPLINGS)
    parser.add_argument("--split-modes", default=DEFAULT_SPLITS)
    parser.add_argument("--aggregators", default=DEFAULT_AGGREGATORS)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--ensemble-repeats",
        type=int,
        default=5,
        help="Equal number of independently seeded members for every sampling strategy.",
    )
    parser.add_argument("--seed-repeats", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--bootstrap-repeats", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.graph_manifest = args.graph_manifest.resolve()
    args.internal_csv = args.internal_csv.resolve()
    if not args.graph_manifest.is_file():
        raise FileNotFoundError(args.graph_manifest)
    if not args.internal_csv.is_file():
        raise FileNotFoundError(args.internal_csv)
    args.label_source = resolve_label_source(args.internal_csv, args.label_source)
    validate_label_source(args.internal_csv, args.label_source)
    print(f"[train] Label source: {args.label_source}")
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    legacy_repeats = [
        value for value in (args.seed_repeats, args.bootstrap_repeats) if value is not None
    ]
    if legacy_repeats:
        if len(set(legacy_repeats)) != 1:
            raise ValueError(
                "Deprecated --seed-repeats and --bootstrap-repeats disagree; "
                "use one --ensemble-repeats value for a fair comparison"
            )
        warnings.warn(
            "--seed-repeats/--bootstrap-repeats are deprecated; use --ensemble-repeats",
            FutureWarning,
        )
        args.ensemble_repeats = legacy_repeats[0]
    if args.ensemble_repeats < 1:
        raise ValueError("--ensemble-repeats must be at least 1")
    if args.n_folds < 2:
        raise ValueError("--n-folds must be at least 2")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not math.isfinite(args.label_threshold):
        raise ValueError("--label-threshold must be finite")
    args.input_fingerprint = fingerprint_inputs(args.graph_manifest, args.internal_csv)
    models = csv_values(args.models)
    samplings = csv_values(args.samplings)
    split_modes = csv_values(args.split_modes)
    aggregators = csv_values(args.aggregators)
    if not all((models, samplings, split_modes, aggregators)):
        raise ValueError("Model, sampling, split-mode, and aggregator lists cannot be empty")

    valid_models = {"dnn_bce", "dnn_focal", "rf", "extra_trees", "svm", "hgb", "logreg"}
    unknown = set(models) - valid_models
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    valid_samplings = {"none", "repeated_balanced_bootstrap"}
    valid_splits = {"random", "scaffold"}
    valid_aggregators = {"mean", "concat"}
    if set(samplings) - valid_samplings:
        raise ValueError(f"Unknown samplings: {sorted(set(samplings) - valid_samplings)}")
    if set(split_modes) - valid_splits:
        raise ValueError(f"Unknown split modes: {sorted(set(split_modes) - valid_splits)}")
    if set(aggregators) - valid_aggregators:
        raise ValueError(f"Unknown aggregators: {sorted(set(aggregators) - valid_aggregators)}")

    current_metrics: list[Path] = []
    for aggregator in aggregators:
        for sampling in samplings:
            for split_mode in split_modes:
                for model_name in models:
                    current_metrics.append(
                        run_candidate(args, model_name, sampling, split_mode, aggregator)
                    )

    ranking = select_primary(args.output_root, split_modes, current_metrics)
    print("\n[train] Model ranking")
    print(ranking.to_string(index=False))
    print(f"[train] Primary model: {args.output_root / 'primary_model.json'}")


if __name__ == "__main__":
    main()
