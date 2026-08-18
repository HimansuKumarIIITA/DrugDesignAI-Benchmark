#!/usr/bin/env python3
"""Predict the 12-method generated set with the resampled DNN ensemble."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_ROOT = REPO_ROOT / "result/06_safc/braf_safc_scores"
DEFAULT_INPUT = (
    PREDICTION_ROOT
    / "all_12_workflows_braf_3skc_safc_extra_trees.csv"
)
DEFAULT_FEATURES = REPO_ROOT / "data/06_safc/braf_application/candidate_features/aggregated_mean.npz"
DEFAULT_MODELS = REPO_ROOT / "data/06_safc/model_development/model_artifacts/dnn_reference"
DEFAULT_OUTPUT = PREDICTION_ROOT / "dnn_reference_runtime"


class DNNNet(nn.Module):
    """The 128 -> 64 -> 32 -> 1 transfer head used during training."""

    def __init__(self, in_dim: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.layers(values)).squeeze(1)


def parse_checkpoint_name(path: Path) -> tuple[int, int]:
    match = re.fullmatch(r"best_fold(\d+)_repeat(\d+)\.pt", path.name)
    if match is None:
        raise RuntimeError(f"Unexpected checkpoint name: {path.name}")
    return int(match.group(1)), int(match.group(2))


def load_inputs(input_path: Path, feature_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    frame = pd.read_csv(input_path)
    required = {"molecule_uid", "tool", "identifier"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Input CSV is missing columns: {sorted(missing)}")

    data = np.load(feature_path, allow_pickle=False)
    feature_uids = data["uids"].astype(str)
    frame_uids = frame["molecule_uid"].astype(str).to_numpy()
    if not np.array_equal(feature_uids, frame_uids):
        raise RuntimeError("Aggregated feature order does not match the prediction table")
    features = np.nan_to_num(
        data["features"].astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if features.ndim != 2 or features.shape[1] != 128:
        raise RuntimeError(f"Expected an N x 128 feature matrix, found {features.shape}")
    counts = data["counts"].astype(int)
    expected = int(data["expected_conformations"])
    return frame, features, counts, expected


def predict_ensemble(
    features: np.ndarray,
    model_root: Path,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    config_path = model_root / "metrics_cv.json"
    with config_path.open() as handle:
        config = json.load(handle)
    if config.get("aggregator") != "mean" or config.get("feature_scale") != "none":
        raise RuntimeError(
            "DNN configuration is incompatible with raw mean-aggregated features: "
            f"aggregator={config.get('aggregator')}, feature_scale={config.get('feature_scale')}"
        )

    checkpoints = sorted(
        (model_root / "checkpoints").glob("best_fold*_repeat*.pt"),
        key=parse_checkpoint_name,
    )
    grouped: dict[int, list[Path]] = defaultdict(list)
    for checkpoint in checkpoints:
        fold, _ = parse_checkpoint_name(checkpoint)
        grouped[fold].append(checkpoint)
    expected_folds = set(range(1, int(config["n_folds"]) + 1))
    if set(grouped) != expected_folds:
        raise RuntimeError(
            f"Checkpoint fold mismatch: expected={sorted(expected_folds)}, "
            f"found={sorted(grouped)}"
        )

    tensor = torch.from_numpy(features)
    member_columns: dict[str, np.ndarray] = {}
    fold_scores = []
    for fold in sorted(grouped):
        repeat_scores = []
        for checkpoint in tqdm(grouped[fold], desc=f"DNN fold {fold}", leave=False):
            model = DNNNet(in_dim=features.shape[1]).to(device)
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            batches = []
            with torch.inference_mode():
                for start in range(0, len(tensor), batch_size):
                    batch = tensor[start : start + batch_size].to(device)
                    batches.append(model(batch).cpu().numpy())
            predictions = np.concatenate(batches).astype(np.float64)
            repeat_scores.append(predictions)
            member_columns[checkpoint.stem] = predictions
        fold_scores.append(np.stack(repeat_scores, axis=1).mean(axis=1))

    fold_matrix = np.stack(fold_scores, axis=1)
    score_mean = fold_matrix.mean(axis=1)
    score_std = fold_matrix.std(axis=1)
    members = pd.DataFrame(member_columns)
    return score_mean, score_std, members


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Defaults to CUDA when available.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    frame, features, counts, expected = load_inputs(args.input, args.features)
    score_mean, score_std, members = predict_ensemble(
        features,
        args.model_root,
        args.batch_size,
        device,
    )
    score_mean[counts == 0] = np.nan
    score_std[counts == 0] = np.nan

    result = frame.copy()
    result["safc_dnn_score"] = score_mean
    result["safc_dnn_std"] = score_std
    result["safc_dnn_global_rank"] = result["safc_dnn_score"].rank(
        method="first",
        ascending=False,
        na_option="bottom",
    ).astype("Int64")
    result["safc_dnn_tool_rank"] = result.groupby("tool", sort=False)["safc_dnn_score"].rank(
        method="first",
        ascending=False,
        na_option="bottom",
    ).astype("Int64")
    result["safc_dnn_predicted_active"] = np.where(
        np.isnan(score_mean),
        pd.NA,
        score_mean >= 0.5,
    )
    result["safc_n_conformations"] = counts
    result["safc_expected_conformations"] = expected

    result_dir = args.output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    combined_path = (
        result_dir
        / "All_12_Tools_ADB_3skc_BR2_A_801_QED_SA_Vina_SAFC_DNN.csv"
    )
    result.to_csv(combined_path, index=False)
    result.sort_values("safc_dnn_global_rank").to_csv(
        result_dir / "ranked_all_molecules_dnn.csv",
        index=False,
    )
    for tool, group in result.groupby("tool", sort=False):
        safe_tool = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tool))
        group.to_csv(result_dir / f"{safe_tool}_SAFC_DNN.csv", index=False)

    members.insert(0, "molecule_uid", frame["molecule_uid"].to_numpy())
    members.to_csv(result_dir / "dnn_ensemble_member_scores.csv", index=False)
    summary = result.groupby("tool", sort=False).agg(
        n_molecules=("molecule_uid", "size"),
        n_scored=("safc_dnn_score", "count"),
        mean_score=("safc_dnn_score", "mean"),
        median_score=("safc_dnn_score", "median"),
        q1_score=("safc_dnn_score", lambda values: values.quantile(0.25)),
        q3_score=("safc_dnn_score", lambda values: values.quantile(0.75)),
        predicted_active=(
            "safc_dnn_predicted_active",
            lambda values: int(pd.Series(values).fillna(False).sum()),
        ),
    ).reset_index()
    summary["active_fraction"] = summary["predicted_active"] / summary["n_scored"]
    summary.to_csv(result_dir / "tool_prediction_summary_dnn.csv", index=False)

    print(f"Device: {device}")
    print(f"DNN checkpoints: {len(members.columns) - 1}")
    print(f"Predictions: {combined_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

