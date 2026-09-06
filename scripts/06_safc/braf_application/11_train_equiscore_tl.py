#!/usr/bin/env python3
"""
11_train_equiscore_tl.py
------------------------
Train the historical engineered-feature DNN (legacy filename).

Despite this file's retained name, its 128-D inputs are handcrafted arrays;
it does not execute the official EquiScore graph encoder. Use the isolated
``../equiscore_tl/`` backend for true SAFC-EquiScore-TL.

Architecture (matching Dynamic-GLEP DNN):
  128 → 64 → 32 → 1 (Sigmoid)

Aggregation across receptor conformations:
  for each ligand, gather all 128-dim vectors over (state × receptor) pairs,
  then reduce to a single 128-dim input via mean (--aggregator mean)
  or per-state-arm mean then concat (--aggregator concat).

Internal evaluation:
    5-fold stratified cross validation by default.
    Optional repeated group-aware positive undersampling can be enabled for
    the training portion of each fold when positives dominate the dataset.

Loss:
    BCE is the default. Focal loss can be enabled as an alternative.

External evaluation:
    if splits/external_test.csv exists, evaluate an ensemble formed by
    averaging predictions from the fold checkpoints.

Usage:
    python scripts/11_train_equiscore_tl.py [--aggregator mean|concat]
                                                                                    [--n-folds 5]
                                                                                    [--epochs 100] [--batch-size 64]
                                                                                    [--seed 42]

Default label policy:
    active if pActivity > 7.0, inactive otherwise.
    Use --label-threshold to override the default threshold.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT          = Path(__file__).resolve().parent.parent
CFG_PATH      = ROOT / "configs" / "config.yaml"
with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)

PATHS = CFG.get("paths", {})
GRAPH_MANIFEST = ROOT / "graphs" / "manifests" / "graph_manifest.csv"
SPLITS_DIR    = ROOT / "splits"
DEFAULT_MODEL_DIR = ROOT / "models" / "equiscore_tl"
INTERNAL_CSV  = ROOT / PATHS.get("ligand_internal_csv", "data/processed/ligand_internal.csv")
LEGACY_INTERNAL_CSV = ROOT / PATHS.get("legacy_internal_csv", "data/processed/zak_internal.csv")
EXTERNAL_CSV  = ROOT / PATHS.get("bindingdb_external_csv", "data/external/bindingdb_external.csv")
DEFAULT_LABEL_THRESHOLD = 7.0
SPLIT_SEED_OFFSETS = {"random": 0, "scaffold": 10_000}
REPEAT_SEED_OFFSET = 1_000


def configure_reproducibility(seed: int, deterministic: bool = True) -> None:
    """Configure Python, NumPy, and PyTorch for repeatable runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a generator with a fixed seed for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def split_seed(base_seed: int, split_type: str) -> int:
    """Derive a stable per-split seed so split order does not affect results."""
    return base_seed + SPLIT_SEED_OFFSETS.get(split_type, 0)


# ── DNN (matching Dynamic-GLEP architecture) ─────────────────────────────────

class DNNNet(nn.Module):
    """128 → 64 → 32 → 1, Sigmoid output (binary classification)."""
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.layers(x)).squeeze(1)


class FocalBCELoss(nn.Module):
    """Binary focal loss applied to sigmoid probabilities."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None, eps: float = 1e-8):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(self.eps, 1.0 - self.eps)
        target = target.float()

        pt = torch.where(target > 0.5, pred, 1.0 - pred)
        ce = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
        focal_weight = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = torch.where(
                target > 0.5,
                torch.full_like(pred, self.alpha),
                torch.full_like(pred, 1.0 - self.alpha),
            )
            focal_weight = focal_weight * alpha_t

        return (focal_weight * ce).mean()


# ── Scaffold splitting ────────────────────────────────────────────────────────

def _bemis_murcko_scaffold(smiles: str) -> str:
    """Return Bemis-Murcko framework SMILES or empty string on failure."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def scaffold_kfold(df_lig: pd.DataFrame, n_folds: int = 5, seed: int = 42):
    """
    Scaffold-based k-fold CV split (Bemis-Murcko).
    Scaffold groups are assigned greedily to folds to balance fold sizes
    while ensuring all molecules from one scaffold stay in the same fold.

    Yields (train_indices, val_indices) as integer index arrays into df_lig.
    """
    df = df_lig.reset_index(drop=True)
    scaffolds = df["smiles_canon"].map(_bemis_murcko_scaffold).fillna("")

    # Build scaffold → row indices mapping
    scaffold_map: dict[str, list[int]] = {}
    for idx, sc in enumerate(scaffolds):
        scaffold_map.setdefault(sc, []).append(idx)

    # Shuffle scaffold groups for randomness
    rng = np.random.default_rng(seed)
    scaffold_groups = list(scaffold_map.values())
    order = rng.permutation(len(scaffold_groups)).tolist()
    scaffold_groups = [scaffold_groups[i] for i in order]

    # Greedy assignment: put each scaffold group in the smallest fold
    fold_buckets: list[list[int]] = [[] for _ in range(n_folds)]
    fold_sizes = np.zeros(n_folds, dtype=int)
    for group in scaffold_groups:
        smallest = int(np.argmin(fold_sizes))
        fold_buckets[smallest].extend(group)
        fold_sizes[smallest] += len(group)

    for val_fold in range(n_folds):
        val_idx = np.array(fold_buckets[val_fold], dtype=int)
        train_idx = np.array(
            [i for f in range(n_folds) if f != val_fold for i in fold_buckets[f]],
            dtype=int,
        )
        yield train_idx, val_idx


def scaffold_split(df_lig: pd.DataFrame, train_frac: float = 0.7,
                   val_frac: float = 0.15, seed: int = 42):
    """
    Split ligands by Bemis-Murcko scaffold while approximately matching
    total and class counts across splits.

    Returns (train_iks, val_iks, test_iks) sets.
    """
    def _rounded_targets(total: int, fracs: dict[str, float]) -> dict[str, int]:
        raw = {name: total * frac for name, frac in fracs.items()}
        base = {name: int(np.floor(value)) for name, value in raw.items()}
        remainder = total - sum(base.values())
        order = sorted(fracs, key=lambda name: raw[name] - base[name], reverse=True)
        for name in order[:remainder]:
            base[name] += 1
        return base

    def _score_counts(counts: dict[str, dict[str, int]],
                      targets: dict[str, dict[str, int]],
                      require_pos: bool,
                      require_neg: bool) -> float:
        score = 0.0
        for split_name, split_counts in counts.items():
            split_target = targets[split_name]
            score += abs(split_counts["total"] - split_target["total"])
            score += 2.0 * abs(split_counts["pos"] - split_target["pos"])
            score += 2.0 * abs(split_counts["neg"] - split_target["neg"])
            if split_counts["total"] == 0:
                score += 100.0
            if require_pos and split_counts["pos"] == 0:
                score += 50.0
            if require_neg and split_counts["neg"] == 0:
                score += 50.0
        return score

    rng = np.random.default_rng(seed)
    split_fracs = {
        "train": train_frac,
        "val": val_frac,
        "test": max(0.0, 1.0 - train_frac - val_frac),
    }
    groups = []
    for scaffold, sub in df_lig.groupby("scaffold", sort=False, dropna=False):
        labels = sub["label"].astype(int).to_numpy()
        groups.append({
            "scaffold": scaffold,
            "inchikeys": sub["inchikey"].tolist(),
            "total": len(sub),
            "pos": int((labels == 1).sum()),
            "neg": int((labels == 0).sum()),
        })

    total_pos = int((df_lig["label"].astype(int) == 1).sum())
    total_neg = int((df_lig["label"].astype(int) == 0).sum())
    targets = {
        split_name: {
            "total": _rounded_targets(len(df_lig), split_fracs)[split_name],
            "pos": _rounded_targets(total_pos, split_fracs)[split_name],
            "neg": _rounded_targets(total_neg, split_fracs)[split_name],
        }
        for split_name in split_fracs
    }

    require_pos = total_pos >= len(split_fracs)
    require_neg = total_neg >= len(split_fracs)
    best_assignment = None
    best_score = float("inf")
    n_trials = max(512, len(groups) * 128)
    split_names = list(split_fracs)

    for _ in range(n_trials):
        counts = {
            name: {"total": 0, "pos": 0, "neg": 0}
            for name in split_names
        }
        assignment = {name: [] for name in split_names}
        order = rng.permutation(len(groups))
        for group_idx in order:
            group = groups[int(group_idx)]
            best_split = None
            best_split_score = float("inf")
            for split_name in split_names:
                trial_counts = {
                    name: split_counts.copy() for name, split_counts in counts.items()
                }
                trial_counts[split_name]["total"] += group["total"]
                trial_counts[split_name]["pos"] += group["pos"]
                trial_counts[split_name]["neg"] += group["neg"]
                score = _score_counts(trial_counts, targets, require_pos, require_neg)
                if score < best_split_score:
                    best_split_score = score
                    best_split = split_name

            assignment[best_split].append(group)
            counts[best_split]["total"] += group["total"]
            counts[best_split]["pos"] += group["pos"]
            counts[best_split]["neg"] += group["neg"]

        final_score = _score_counts(counts, targets, require_pos, require_neg)
        if final_score < best_score:
            best_score = final_score
            best_assignment = assignment

    train_iks = {ik for group in best_assignment["train"] for ik in group["inchikeys"]}
    val_iks = {ik for group in best_assignment["val"] for ik in group["inchikeys"]}
    test_iks = {ik for group in best_assignment["test"] for ik in group["inchikeys"]}
    return train_iks, val_iks, test_iks


# ── Feature aggregation ───────────────────────────────────────────────────────

def aggregate_features(feat_df: pd.DataFrame,
                        aggregator: str = "mean",
                        state_arms: list[str] | None = None) -> pd.DataFrame:
    """
    feat_df must have columns: ligand_id, state_arm, feature_128d (numpy array or list)

    aggregator == 'mean':
        mean over ALL (state × receptor) rows → (N_ligands, 128)

    aggregator == 'concat':
        per state_arm: mean over receptor rows → (N_ligands, 128 × n_states)
        state_arms must be provided and ordered.
    """
    if aggregator == "mean":
        rows = []
        for ik, grp in feat_df.groupby("ligand_id"):
            vectors = np.stack(grp["feature_vec"].values)  # (K, 128)
            rows.append({"ligand_id": ik, "feature_vec": vectors.mean(axis=0)})
        return pd.DataFrame(rows)

    elif aggregator == "concat":
        if state_arms is None:
            state_arms = sorted(feat_df["state_arm"].unique())
        rows = []
        for ik, grp in feat_df.groupby("ligand_id"):
            parts = []
            for sa in state_arms:
                sub = grp[grp["state_arm"] == sa]
                if len(sub) == 0:
                    parts.append(np.zeros(128, dtype=np.float32))
                else:
                    vectors = np.stack(sub["feature_vec"].values)
                    parts.append(vectors.mean(axis=0))
            rows.append({"ligand_id": ik, "feature_vec": np.concatenate(parts)})
        return pd.DataFrame(rows)

    else:
        raise ValueError(f"Unknown aggregator: {aggregator!r}")


FEATURE_BLOCK_SLICES = {
    "ligand": slice(0, 64),
    "contact": slice(64, 112),
    "score": slice(112, 128),
}


def select_feature_block(
    feature_vec: np.ndarray,
    block_name: str,
    aggregator: str,
    state_arms: list[str],
) -> np.ndarray:
    """Return the requested feature block from an aggregated feature vector."""
    if block_name == "all":
        return feature_vec.astype(np.float32, copy=False)

    if block_name == "ligand_score":
        if aggregator == "mean":
            return np.concatenate([
                feature_vec[FEATURE_BLOCK_SLICES["ligand"]],
                feature_vec[FEATURE_BLOCK_SLICES["score"]],
            ]).astype(np.float32, copy=False)

        if aggregator == "concat":
            parts = []
            stride = 128
            for idx, _ in enumerate(state_arms):
                start = idx * stride
                parts.append(feature_vec[start:start + 64])
                parts.append(feature_vec[start + 112:start + 128])
            return np.concatenate(parts).astype(np.float32, copy=False)

        raise ValueError(f"Unknown aggregator: {aggregator!r}")

    if block_name == "ligand_contact":
        if aggregator == "mean":
            return np.concatenate([
                feature_vec[FEATURE_BLOCK_SLICES["ligand"]],
                feature_vec[FEATURE_BLOCK_SLICES["contact"]],
            ]).astype(np.float32, copy=False)

        if aggregator == "concat":
            parts = []
            stride = 128
            for idx, _ in enumerate(state_arms):
                start = idx * stride
                parts.append(feature_vec[start:start + 64])
                parts.append(feature_vec[start + 64:start + 112])
            return np.concatenate(parts).astype(np.float32, copy=False)

        raise ValueError(f"Unknown aggregator: {aggregator!r}")

    if block_name not in FEATURE_BLOCK_SLICES:
        raise ValueError(f"Unknown feature block: {block_name!r}")

    base_slice = FEATURE_BLOCK_SLICES[block_name]
    if aggregator == "mean":
        return feature_vec[base_slice].astype(np.float32, copy=False)

    if aggregator == "concat":
        parts = []
        stride = 128
        for idx, _ in enumerate(state_arms):
            start = idx * stride + base_slice.start
            stop = idx * stride + base_slice.stop
            parts.append(feature_vec[start:stop])
        return np.concatenate(parts).astype(np.float32, copy=False)

    raise ValueError(f"Unknown aggregator: {aggregator!r}")


# ── Metrics ───────────────────────────────────────────────────────────────────

def enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, frac: float) -> float:
    """Enrichment factor at top `frac` fraction of ranked compounds."""
    n       = len(y_true)
    n_top   = max(1, int(np.ceil(n * frac)))
    order   = np.argsort(y_score)[::-1]
    n_act   = y_true.sum()
    if n_act == 0:
        return float("nan")
    n_act_top = y_true[order[:n_top]].sum()
    return float(n_act_top / n_top) / float(n_act / n)


def compute_metrics_from_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute binary classification metrics from labels and scores."""
    if not np.isfinite(y_score).all():
        return {
            "tp": float("nan"),
            "tn": float("nan"),
            "fp": float("nan"),
            "fn": float("nan"),
            "acc": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "specificity": float("nan"),
            "npv": float("nan"),
            "f1": float("nan"),
            "balanced_acc": float("nan"),
            "auc_roc": float("nan"),
            "auc_pr": float("nan"),
            "ef1": float("nan"),
            "ef5": float("nan"),
        }

    y_label = (y_score >= 0.5).astype(np.float32)
    metrics: dict[str, float] = {}
    tp = int(((y_label == 1) & (y_true == 1)).sum())
    tn = int(((y_label == 0) & (y_true == 0)).sum())
    fp = int(((y_label == 1) & (y_true == 0)).sum())
    fn = int(((y_label == 0) & (y_true == 1)).sum())

    def safe_div(numer: float, denom: float) -> float:
        return float(numer / denom) if denom else float("nan")

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    npv = safe_div(tn, tn + fn)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)

    metrics["tp"] = float(tp)
    metrics["tn"] = float(tn)
    metrics["fp"] = float(fp)
    metrics["fn"] = float(fn)
    metrics["acc"] = float((y_label == y_true).mean())
    metrics["precision"] = precision
    metrics["recall"] = recall
    metrics["specificity"] = specificity
    metrics["npv"] = npv
    metrics["f1"] = f1
    metrics["balanced_acc"] = safe_div(recall + specificity, 2.0)
    if len(np.unique(y_true)) > 1:
        metrics["auc_roc"] = roc_auc_score(y_true, y_score)
        metrics["auc_pr"]  = average_precision_score(y_true, y_score)
        metrics["ef1"]     = enrichment_factor(y_true, y_score, 0.01)
        metrics["ef5"]     = enrichment_factor(y_true, y_score, 0.05)
    else:
        metrics.update({"auc_roc": float("nan"), "auc_pr": float("nan"),
                        "ef1": float("nan"), "ef5": float("nan")})
    return metrics


def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> dict:
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for X, y in loader:
            pred = model(X.to(device)).cpu().numpy()
            all_pred.append(pred)
            all_true.append(y.numpy())
    y_true  = np.concatenate(all_true)
    y_score = np.concatenate(all_pred)
    return compute_metrics_from_scores(y_true, y_score)


def loader_loss(model: nn.Module, loader: DataLoader,
                device: torch.device, criterion: nn.Module) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for X, y in loader:
            pred = model(X.to(device))
            loss = criterion(pred, y.to(device))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def collect_predictions(model: nn.Module, loader: DataLoader,
                        device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X, _ in loader:
            preds.append(model(X.to(device)).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=np.float32)


def summarize_cv_metrics(metrics_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Summarize per-fold metrics with mean and standard deviation."""
    if not metrics_list:
        return {}

    summary: dict[str, dict[str, float]] = {}
    for key in metrics_list[0]:
        values = np.array([metric.get(key, float("nan")) for metric in metrics_list], dtype=float)
        summary[key] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
        }
    return summary


def build_criterion(loss_name: str, focal_gamma: float, focal_alpha: float | None) -> nn.Module:
    """Build the requested binary classification loss."""
    if loss_name == "bce":
        return nn.BCELoss()
    if loss_name == "focal":
        return FocalBCELoss(gamma=focal_gamma, alpha=focal_alpha)
    raise ValueError(f"Unknown loss: {loss_name!r}")


def build_feature_scaler(feature_scale: str):
    """Create an optional feature scaler fitted on each training subset."""
    if feature_scale == "none":
        return None
    if feature_scale == "zscore":
        return StandardScaler()
    if feature_scale == "robust":
        return RobustScaler()
    if feature_scale == "score_zscore":
        return "score_zscore"
    raise ValueError(f"Unknown feature scale: {feature_scale!r}")


def score_scale_slices(feature_block: str, aggregator: str, state_arms: list[str]) -> list[slice]:
    """Return score-block slices inside supported aggregated feature layouts."""
    if aggregator == "mean":
        if feature_block == "ligand_score":
            return [slice(64, 80)]
        if feature_block == "all":
            return [slice(112, 128)]
    if aggregator == "concat":
        slices = []
        offset = 0
        for _ in state_arms:
            if feature_block == "ligand_score":
                slices.append(slice(offset + 64, offset + 80))
                offset += 80
            elif feature_block == "all":
                slices.append(slice(offset + 112, offset + 128))
                offset += 128
            else:
                raise ValueError(f"Unsupported feature block for score scaling: {feature_block!r}")
        return slices
    raise ValueError(f"Unknown aggregator: {aggregator!r}")


def apply_feature_scaler(
    X_train: np.ndarray,
    X_val: np.ndarray,
    feature_scale: str,
    feature_block: str,
    aggregator: str,
    state_arms: list[str],
) -> tuple[np.ndarray, np.ndarray, object | None]:
    """Fit an optional scaler on the train split and transform train/val."""
    if feature_scale == "none" and feature_block == "ligand_score":
        feature_scale = "zscore"

    scaler = build_feature_scaler(feature_scale)
    if scaler is None:
        return X_train, X_val, None

    if feature_scale == "score_zscore" or feature_block == "ligand_score":
        X_train_scaled = X_train.astype(np.float32, copy=True)
        X_val_scaled = X_val.astype(np.float32, copy=True)
        score_slices = score_scale_slices(feature_block, aggregator, state_arms)
        scalers = []
        for score_slice in score_slices:
            block_scaler = build_feature_scaler("zscore")
            X_train_scaled[:, score_slice] = block_scaler.fit_transform(X_train[:, score_slice]).astype(np.float32)
            X_val_scaled[:, score_slice] = block_scaler.transform(X_val[:, score_slice]).astype(np.float32)
            scalers.append((score_slice.start, score_slice.stop, block_scaler))
        return X_train_scaled, X_val_scaled, scalers

    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    return X_train_scaled, X_val_scaled, scaler


def transform_with_scaler(X: np.ndarray, scaler_info) -> np.ndarray:
    """Apply a previously fitted scaler or per-slice scaler bundle."""
    if scaler_info is None:
        return X.astype(np.float32, copy=False)

    if isinstance(scaler_info, list):
        X_scaled = X.astype(np.float32, copy=True)
        for start, stop, scaler in scaler_info:
            score_slice = slice(start, stop)
            X_scaled[:, score_slice] = scaler.transform(X[:, score_slice]).astype(np.float32)
        return X_scaled

    return scaler_info.transform(X).astype(np.float32)


def sample_positive_group_indices(
    train_df: pd.DataFrame,
    group_mode: str,
    ratio: float,
    seed: int,
) -> np.ndarray:
    """Sample a near-balanced subset by undersampling the positive class."""
    pos_df = train_df[train_df["label"] == 1].copy()
    neg_df = train_df[train_df["label"] == 0].copy()

    if pos_df.empty or neg_df.empty or len(pos_df) <= len(neg_df):
        return train_df["row_idx"].to_numpy(dtype=int)

    target_pos = max(1, min(len(pos_df), int(math.ceil(len(neg_df) * ratio))))
    rng = np.random.default_rng(seed)

    if group_mode == "ligand":
        chosen_pos = rng.choice(pos_df["row_idx"].to_numpy(dtype=int), size=target_pos, replace=False)
        chosen = np.concatenate([neg_df["row_idx"].to_numpy(dtype=int), chosen_pos])
        return np.sort(chosen)

    if group_mode != "scaffold":
        raise ValueError(f"Unknown sampling group mode: {group_mode!r}")

    grouped = []
    for group_key, group in pos_df.groupby("sampling_group", sort=False, dropna=False):
        grouped.append({
            "group_key": group_key,
            "row_idx": group["row_idx"].to_numpy(dtype=int),
            "size": int(len(group)),
        })

    rng.shuffle(grouped)
    chosen_groups: list[dict[str, object]] = []
    chosen_count = 0
    for group in grouped:
        if chosen_count >= target_pos:
            break
        chosen_groups.append(group)
        chosen_count += int(group["size"])

    if len(chosen_groups) > 1:
        last_group = chosen_groups[-1]
        keep_diff = abs(chosen_count - target_pos)
        drop_diff = abs((chosen_count - int(last_group["size"])) - target_pos)
        if drop_diff < keep_diff:
            chosen_groups.pop()

    if not chosen_groups:
        smallest_group = min(grouped, key=lambda item: int(item["size"]))
        chosen_groups = [smallest_group]

    chosen_pos = np.concatenate([group["row_idx"] for group in chosen_groups]).astype(int)
    chosen = np.concatenate([neg_df["row_idx"].to_numpy(dtype=int), chosen_pos])
    return np.sort(chosen)


def build_resampled_train_sets(
    train_idx: np.ndarray,
    agg_internal: pd.DataFrame,
    sampling_mode: str,
    group_mode: str,
    repeats: int,
    ratio: float,
    seed: int,
) -> list[np.ndarray]:
    """Build repeated train subsets for a fold.

    Each subset contains all negatives and an undersampled positive subset.
    Sampling is performed at the ligand or scaffold level.
    """
    if sampling_mode == "none":
        repeats = max(1, repeats)
        full_subset = np.arange(len(train_idx), dtype=int)
        return [full_subset.copy() for _ in range(repeats)]

    train_df = agg_internal.iloc[train_idx].copy().reset_index(drop=True)
    train_df["row_idx"] = np.arange(len(train_df), dtype=int)
    repeats = max(1, repeats)

    subsets = []
    for repeat_idx in range(repeats):
        subset = sample_positive_group_indices(
            train_df=train_df,
            group_mode=group_mode,
            ratio=ratio,
            seed=seed + repeat_idx * REPEAT_SEED_OFFSET,
        )
        subsets.append(subset)
    return subsets


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_model(X_train: np.ndarray, y_train: np.ndarray,
                    X_val:   np.ndarray, y_val:   np.ndarray,
                    in_dim: int, epochs: int, batch_size: int,
                    lr: float, device: torch.device,
                    loss_name: str, focal_gamma: float,
                    focal_alpha: float | None,
                    seed: int, deterministic: bool,
                    feature_scale: str,
                    feature_block: str,
                    aggregator: str,
                    state_arms: list[str],
                    checkpoint_path: Path) -> tuple[dict, np.ndarray]:
    """Train one model and return validation metrics and predictions."""
    configure_reproducibility(seed, deterministic=deterministic)
    loader_generator = make_torch_generator(seed)
    X_train, X_val, scaler = apply_feature_scaler(
        X_train,
        X_val,
        feature_scale,
        feature_block,
        aggregator,
        state_arms,
    )

    def _make_loader(X, y, shuffle=False):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=loader_generator if shuffle else None,
        )

    train_ldr = _make_loader(X_train, y_train, shuffle=True)
    val_ldr   = _make_loader(X_val,   y_val)
    model     = DNNNet(in_dim=in_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = build_criterion(loss_name=loss_name, focal_gamma=focal_gamma, focal_alpha=focal_alpha)

    best_val_auc = float("nan")
    best_val_loss = float("inf")
    best_state   = None
    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_ldr:
            optimizer.zero_grad()
            loss = criterion(model(X_b.to(device)), y_b.to(device))
            loss.backward()
            optimizer.step()

        if epoch % 10 == 0 or epoch == epochs:
            val_met = evaluate(model, val_ldr, device)
            val_auc = val_met.get("auc_roc", float("nan"))
            val_loss = loader_loss(model, val_ldr, device, criterion)

            is_better = False
            if not np.isnan(val_auc):
                if np.isnan(best_val_auc) or val_auc > best_val_auc or (
                    np.isclose(val_auc, best_val_auc) and val_loss < best_val_loss
                ):
                    is_better = True
            elif val_loss < best_val_loss:
                is_better = True

            if is_better:
                best_val_auc = val_auc
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, checkpoint_path)

            best_auc_str = "nan" if np.isnan(best_val_auc) else f"{best_val_auc:.4f}"
            print(
                f"  epoch {epoch:3d}  val_auc={val_auc:.4f}  "
                f"val_loss={val_loss:.4f}  best_auc={best_auc_str}  best_loss={best_val_loss:.4f}"
            )

    # Load best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    val_met   = evaluate(model, val_ldr, device)
    val_preds = collect_predictions(model, val_ldr, device)

    return val_met, val_preds, scaler


def train_one_fold(X_train: np.ndarray, y_train: np.ndarray,
                   X_val:   np.ndarray, y_val:   np.ndarray,
                   in_dim: int, epochs: int, batch_size: int,
                   lr: float, device: torch.device,
                   loss_name: str, focal_gamma: float,
                   focal_alpha: float | None,
                   seed: int, deterministic: bool,
                   feature_scale: str,
                   feature_block: str,
                   aggregator: str,
                   state_arms: list[str],
                   checkpoint_paths: list[Path],
                   repeat_train_sets: list[np.ndarray]) -> tuple[dict, np.ndarray, list[dict[str, float]], list[object | None]]:
    """Train one CV fold, optionally with repeated resampled training subsets."""
    repeat_preds = []
    repeat_metrics = []
    repeat_scalers = []

    for repeat_idx, (checkpoint_path, subset_idx) in enumerate(zip(checkpoint_paths, repeat_train_sets), start=1):
        repeat_seed = seed + (repeat_idx - 1) * REPEAT_SEED_OFFSET
        val_met, val_preds, scaler = train_one_model(
            X_train=X_train[subset_idx],
            y_train=y_train[subset_idx],
            X_val=X_val,
            y_val=y_val,
            in_dim=in_dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            focal_alpha=focal_alpha,
            seed=repeat_seed,
            deterministic=deterministic,
            feature_scale=feature_scale,
            feature_block=feature_block,
            aggregator=aggregator,
            state_arms=state_arms,
            checkpoint_path=checkpoint_path,
        )
        if not np.isfinite(val_preds).all():
            print(f"  repeat {repeat_idx}: non-finite validation predictions detected, skipping repeat")
            continue
        repeat_metrics.append(val_met)
        repeat_preds.append(val_preds)
        repeat_scalers.append(scaler)

    if not repeat_preds:
        raise RuntimeError("All repeated training runs produced non-finite validation predictions")

    pred_matrix = np.stack(repeat_preds, axis=0)
    ensemble_preds = pred_matrix.mean(axis=0)
    ensemble_metrics = compute_metrics_from_scores(y_val, ensemble_preds)
    return ensemble_metrics, ensemble_preds, repeat_metrics, repeat_scalers


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator",  default="mean", choices=["mean", "concat"])
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of folds for stratified cross validation.")
    parser.add_argument("--epochs",      type=int, default=100)
    parser.add_argument("--batch-size",  type=int, default=64)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Random seed used only for CV fold assignment. Defaults to --seed when unset.",
    )
    parser.add_argument(
        "--cv-split-mode",
        default="random",
        choices=["random", "scaffold"],
        help="CV fold assignment strategy: 'random' (StratifiedKFold) or 'scaffold' (Bemis-Murcko scaffold groups).",
    )
    parser.add_argument("--graph-manifest", default=str(GRAPH_MANIFEST))
    parser.add_argument("--internal-csv", default=str(INTERNAL_CSV),
                        help="Internal metadata CSV to use for training/evaluation.")
    parser.add_argument("--external-csv", default=str(EXTERNAL_CSV),
                        help="External metadata CSV to use for evaluation.")
    parser.add_argument("--label-threshold", type=float, default=DEFAULT_LABEL_THRESHOLD,
                        help="Binary label threshold: active if pActivity > threshold, inactive otherwise.")
    parser.add_argument("--use-existing-labels", action="store_true",
                        help="Use the existing 'label' column from the metadata CSVs instead of deriving labels from pActivity.")
    parser.add_argument("--output-dir", default=str(DEFAULT_MODEL_DIR),
                        help="Directory for checkpoints, metrics, and predictions.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable deterministic training settings for reproducible runs.")
    parser.add_argument(
        "--loss",
        default="bce",
        choices=["bce", "focal"],
        help="Training loss for binary classification.",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Gamma parameter for focal loss.",
    )
    parser.add_argument(
        "--focal-alpha",
        type=float,
        default=None,
        help="Optional alpha weight for focal loss positive class. Leave unset to disable alpha weighting.",
    )
    parser.add_argument(
        "--train-sampling",
        default="none",
        choices=["none", "repeated_pos_undersample"],
        help="Optional training-fold resampling strategy for class imbalance handling.",
    )
    parser.add_argument(
        "--sampling-group",
        default="ligand",
        choices=["ligand", "scaffold"],
        help="Group level used for repeated positive undersampling.",
    )
    parser.add_argument(
        "--sampling-repeats",
        type=int,
        default=5,
        help="Number of repeated training runs per fold. With --train-sampling none, repeats full-data training for seed ensemble; with repeated_pos_undersample, repeats balanced subsets.",
    )
    parser.add_argument(
        "--sampling-target-ratio",
        type=float,
        default=1.0,
        help="Target positive-to-negative count ratio after undersampling within a fold.",
    )
    parser.add_argument(
        "--feature-block",
        default="all",
        choices=["all", "ligand", "contact", "score", "ligand_score", "ligand_contact"],
        help="Use all aggregated features or restrict training to one feature block for ablation.",
    )
    parser.add_argument(
        "--feature-scale",
        default="none",
        choices=["none", "zscore", "robust", "score_zscore"],
        help="Optional per-fold feature scaling fitted on each training subset.",
    )
    args = parser.parse_args()

    if args.n_folds < 2:
        sys.exit("ERROR: --n-folds must be at least 2.")
    if args.focal_alpha is not None and not (0.0 <= args.focal_alpha <= 1.0):
        sys.exit("ERROR: --focal-alpha must be between 0 and 1.")
    if args.focal_gamma < 0:
        sys.exit("ERROR: --focal-gamma must be non-negative.")
    if args.sampling_repeats < 1:
        sys.exit("ERROR: --sampling-repeats must be at least 1.")
    if args.sampling_target_ratio <= 0:
        sys.exit("ERROR: --sampling-target-ratio must be positive.")

    split_seed = args.seed if args.split_seed is None else args.split_seed

    configure_reproducibility(args.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[11] Device: {device}")
    print(f"[11] Deterministic mode: {args.deterministic}")
    if args.loss == "focal":
        print(f"[11] Loss: focal (gamma={args.focal_gamma}, alpha={args.focal_alpha})")
    else:
        print(f"[11] Loss: {args.loss}")

    # ── Load graph manifest ───────────────────────────────────────────────────
    manifest_path = Path(args.graph_manifest)
    if not manifest_path.exists():
        sys.exit(f"ERROR: {manifest_path} not found. Run 10_build_complex_graphs.py first.")
    gdf = pd.read_csv(manifest_path)
    print(f"[11] Graph manifest: {len(gdf)} rows, {gdf['ligand_id'].nunique()} ligands")

    # ── Load feature vectors from .pkl files ──────────────────────────────────
    import pickle
    feat_rows = []
    missing   = 0
    for _, row in gdf.iterrows():
        fpath = ROOT / row["file_path"]
        if not fpath.exists():
            missing += 1
            continue
        with open(fpath, "rb") as f:
            data = pickle.load(f)
        feat = np.nan_to_num(data["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        feat_rows.append({
            "ligand_id":   row["ligand_id"],
            "state_arm":   row["state_arm"],
            "receptor_id": row["receptor_id"],
            "feature_vec": feat,
        })
    print(f"[11] Loaded {len(feat_rows)} feature vectors ({missing} missing pkl files)")
    if not feat_rows:
        sys.exit("ERROR: No feature vectors loaded.")

    feat_df = pd.DataFrame(feat_rows)

    # ── Aggregate per ligand ──────────────────────────────────────────────────
    state_arms = sorted(feat_df["state_arm"].unique())
    print(f"[11] State arms: {state_arms}")
    agg_df     = aggregate_features(feat_df, aggregator=args.aggregator,
                                    state_arms=state_arms)
    if args.feature_block != "all":
        agg_df["feature_vec"] = agg_df["feature_vec"].map(
            lambda vec: select_feature_block(vec, args.feature_block, args.aggregator, state_arms)
        )
    in_dim = agg_df.iloc[0]["feature_vec"].shape[0]
    print(
        f"[11] Aggregated: {len(agg_df)} ligands, feature dim={in_dim} "
        f"(feature block={args.feature_block})"
    )

    # ── Load internal/external metadata ──────────────────────────────────────
    internal_csv = Path(args.internal_csv)
    external_csv = Path(args.external_csv)
    if not internal_csv.exists() and internal_csv == INTERNAL_CSV and LEGACY_INTERNAL_CSV.exists():
        internal_csv = LEGACY_INTERNAL_CSV
    if not internal_csv.exists():
        sys.exit(f"ERROR: {internal_csv} not found.")
    internal = pd.read_csv(internal_csv)
    if args.use_existing_labels:
        if "label" not in internal.columns:
            sys.exit(f"ERROR: {internal_csv} must contain 'label' when --use-existing-labels is set.")
        derived = pd.to_numeric(internal["label"], errors="coerce")
        if derived.isna().any():
            sys.exit(f"ERROR: {internal_csv} contains non-numeric labels.")
        derived = derived.astype(int)
    else:
        if "pActivity" not in internal.columns:
            sys.exit(f"ERROR: {internal_csv} must contain 'pActivity' for threshold-based labeling.")
        derived = (internal["pActivity"].astype(float) > args.label_threshold).astype(int)
    label_map = dict(zip(internal["inchikey"], derived))
    smiles_map = dict(zip(internal["inchikey"], internal["smiles_canon"]))

    external = pd.DataFrame(columns=["inchikey", "smiles_canon", "pActivity"])
    if external_csv.exists():
        external = pd.read_csv(external_csv)
        if args.use_existing_labels:
            if "label" in external.columns:
                ext_derived = pd.to_numeric(external["label"], errors="coerce")
                ext_derived = ext_derived.dropna().astype(int)
                valid_external = external.loc[ext_derived.index, "inchikey"]
                label_map.update(dict(zip(valid_external, ext_derived)))
        elif "pActivity" in external.columns:
            ext_derived = (external["pActivity"].astype(float) > args.label_threshold).astype(int)
            label_map.update(dict(zip(external["inchikey"], ext_derived)))
        if "smiles_canon" in external.columns:
            smiles_map.update(dict(zip(external["inchikey"], external["smiles_canon"])))
    if args.use_existing_labels:
        print(f"[11] Labels loaded from existing label columns in {internal_csv.name} / {external_csv.name}")
    else:
        print(f"[11] Labels derived from pActivity > {args.label_threshold:.3f}")

    agg_df["label"] = agg_df["ligand_id"].map(label_map)
    agg_df = agg_df.dropna(subset=["label"])
    agg_df["label"] = agg_df["label"].astype(int)
    internal_iks = set(internal["inchikey"].astype(str))
    agg_internal = agg_df[agg_df["ligand_id"].isin(internal_iks)].copy()
    if agg_internal.empty:
        sys.exit("ERROR: No internal ligands with graph features found.")
    agg_internal["smiles_canon"] = agg_internal["ligand_id"].map(smiles_map)
    agg_internal["sampling_group"] = agg_internal["ligand_id"]
    if args.sampling_group == "scaffold":
        agg_internal["sampling_group"] = agg_internal["smiles_canon"].map(_bemis_murcko_scaffold).fillna("NO_SCAFFOLD")
    n_pos = int((agg_internal["label"] == 1).sum())
    n_neg = int((agg_internal["label"] == 0).sum())
    print(f"[11] Labels: {n_pos} active, {n_neg} inactive")
    print(
        f"[11] Train sampling: {args.train_sampling} "
        f"(group={args.sampling_group}, repeats={args.sampling_repeats}, ratio={args.sampling_target_ratio:.3f})"
    )
    effective_feature_scale = args.feature_scale
    if args.feature_block == "ligand_score" and args.feature_scale == "none":
        effective_feature_scale = "zscore"
    print(f"[11] Feature scaling: {effective_feature_scale}")
    print(f"[11] CV split mode: {args.cv_split_mode}")
    print(f"[11] CV split seed: {split_seed}")

    X_all = np.stack(agg_internal["feature_vec"].values).astype(np.float32)
    y_all = agg_internal["label"].values.astype(np.float32)
    iks   = agg_internal["ligand_id"].values

    # ── Prepare output dirs ───────────────────────────────────────────────────
    model_dir = Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = model_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    if args.cv_split_mode == "scaffold":
        cv_iter = scaffold_kfold(agg_internal, n_folds=args.n_folds, seed=split_seed)
    else:
        cv_iter = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=split_seed).split(
            X_all, y_all.astype(int)
        )
    fold_metrics: list[dict[str, float]] = []
    fold_sizes: list[dict[str, int]] = []
    fold_repeat_metrics: list[list[dict[str, float]]] = []
    fold_checkpoint_groups: list[list[Path]] = []
    fold_scaler_groups: list[list[object | None]] = []
    oof_preds = np.full(len(X_all), np.nan, dtype=np.float32)
    fold_assignments = np.full(len(X_all), -1, dtype=int)

    for fold_idx, (train_idx, val_idx) in enumerate(cv_iter, start=1):
        print(f"\n{'='*50}")
        print(f"[11] Fold {fold_idx}/{args.n_folds}")
        current_seed = args.seed + fold_idx - 1
        print(f"[11] Fold seed: {current_seed}")

        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_val, y_val = X_all[val_idx], y_all[val_idx]
        iks_val = iks[val_idx]
        print(f"  Train: {len(X_train)}, Val: {len(X_val)}")

        repeat_train_sets = build_resampled_train_sets(
            train_idx=train_idx,
            agg_internal=agg_internal,
            sampling_mode=args.train_sampling,
            group_mode=args.sampling_group,
            repeats=args.sampling_repeats,
            ratio=args.sampling_target_ratio,
            seed=current_seed,
        )
        if len(repeat_train_sets) == 1:
            checkpoint_paths = [ckpt_dir / f"best_fold{fold_idx}.pt"]
        else:
            checkpoint_paths = [
                ckpt_dir / f"best_fold{fold_idx}_repeat{repeat_idx}.pt"
                for repeat_idx in range(1, len(repeat_train_sets) + 1)
            ]

        val_met, val_preds, repeat_metrics, repeat_scalers = train_one_fold(
            X_train, y_train, X_val, y_val,
            in_dim=in_dim, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, device=device,
            loss_name=args.loss, focal_gamma=args.focal_gamma,
            focal_alpha=args.focal_alpha, seed=current_seed,
            deterministic=args.deterministic, checkpoint_paths=checkpoint_paths,
            feature_scale=args.feature_scale,
            feature_block=args.feature_block,
            aggregator=args.aggregator,
            state_arms=state_arms,
            repeat_train_sets=repeat_train_sets,
        )

        oof_preds[val_idx] = val_preds
        fold_assignments[val_idx] = fold_idx
        fold_metrics.append(val_met)
        fold_repeat_metrics.append(repeat_metrics)
        fold_checkpoint_groups.append(checkpoint_paths)
        fold_scaler_groups.append(repeat_scalers)
        fold_sizes.append({"fold": fold_idx, "n_train": int(len(X_train)), "n_val": int(len(X_val))})

        print(f"\n  [fold {fold_idx}] Val — AUC={val_met.get('auc_roc', float('nan')):.4f}  "
              f"PR-AUC={val_met.get('auc_pr', float('nan')):.4f}  "
              f"ACC={val_met.get('acc', float('nan')):.4f}  "
              f"PREC={val_met.get('precision', float('nan')):.4f}  "
              f"REC={val_met.get('recall', float('nan')):.4f}  "
              f"SPEC={val_met.get('specificity', float('nan')):.4f}  "
              f"F1={val_met.get('f1', float('nan')):.4f}  "
              f"EF1%={val_met.get('ef1', float('nan')):.2f}  "
              f"EF5%={val_met.get('ef5', float('nan')):.2f}")

        fold_metrics_path = model_dir / f"metrics_fold{fold_idx}.json"
        with open(fold_metrics_path, "w") as f:
            json.dump({
                "fold": fold_idx,
                "aggregator": args.aggregator,
                "loss": args.loss,
                "focal_gamma": args.focal_gamma,
                "focal_alpha": args.focal_alpha,
                "feature_block": args.feature_block,
                "feature_scale": effective_feature_scale,
                "split_seed": split_seed,
                "label_threshold": args.label_threshold,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "train_sampling": args.train_sampling,
                "sampling_group": args.sampling_group,
                "sampling_repeats": len(repeat_train_sets),
                "sampling_target_ratio": args.sampling_target_ratio,
                "repeat_train_sizes": [int(len(subset)) for subset in repeat_train_sets],
                "repeat_val": [
                    {key: float(value) for key, value in repeat_metric.items()}
                    for repeat_metric in repeat_metrics
                ],
                "val": {k: float(v) for k, v in val_met.items()},
            }, f, indent=2)
        print(f"  Metrics → {fold_metrics_path}")

        fold_pred_path = model_dir / f"predictions_fold{fold_idx}.csv"
        pd.DataFrame({
            "inchikey": iks_val,
            "y_true": y_val.astype(int),
            "y_pred": val_preds,
        }).to_csv(fold_pred_path, index=False)
        print(f"  Predictions → {fold_pred_path}")

    if np.isnan(oof_preds).any() or (fold_assignments < 0).any():
        sys.exit("ERROR: OOF predictions were not populated for all ligands.")

    oof_metrics = compute_metrics_from_scores(y_all, oof_preds)
    cv_summary = summarize_cv_metrics(fold_metrics)
    print(f"\n[11] OOF CV — AUC={oof_metrics.get('auc_roc', float('nan')):.4f}  "
          f"PR-AUC={oof_metrics.get('auc_pr', float('nan')):.4f}  "
          f"ACC={oof_metrics.get('acc', float('nan')):.4f}  "
            f"PREC={oof_metrics.get('precision', float('nan')):.4f}  "
            f"REC={oof_metrics.get('recall', float('nan')):.4f}  "
            f"SPEC={oof_metrics.get('specificity', float('nan')):.4f}  "
            f"F1={oof_metrics.get('f1', float('nan')):.4f}  "
          f"EF1%={oof_metrics.get('ef1', float('nan')):.2f}  "
          f"EF5%={oof_metrics.get('ef5', float('nan')):.2f}")

    metrics_path = model_dir / "metrics_cv.json"
    with open(metrics_path, "w") as f:
        json.dump({
            "cv_type": "stratified_kfold",
            "n_folds": args.n_folds,
            "aggregator": args.aggregator,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma,
            "focal_alpha": args.focal_alpha,
            "feature_block": args.feature_block,
            "feature_scale": effective_feature_scale,
            "split_seed": split_seed,
            "label_threshold": args.label_threshold,
            "train_sampling": args.train_sampling,
            "sampling_group": args.sampling_group,
            "sampling_repeats": args.sampling_repeats,
            "sampling_target_ratio": args.sampling_target_ratio,
            "n_samples": int(len(X_all)),
            "fold_sizes": fold_sizes,
            "fold_metrics": [
                {k: float(v) for k, v in fold_metric.items()}
                for fold_metric in fold_metrics
            ],
            "fold_repeat_metrics": [
                [
                    {key: float(value) for key, value in repeat_metric.items()}
                    for repeat_metric in repeat_list
                ]
                for repeat_list in fold_repeat_metrics
            ],
            "cv_summary": {
                key: {sub_key: float(sub_value) for sub_key, sub_value in value.items()}
                for key, value in cv_summary.items()
            },
            "oof": {k: float(v) for k, v in oof_metrics.items()},
        }, f, indent=2)
    print(f"[11] Metrics → {metrics_path}")

    pred_path = model_dir / "predictions_cv.csv"
    pd.DataFrame({
        "inchikey": iks,
        "y_true": y_all.astype(int),
        "y_pred": oof_preds,
        "fold": fold_assignments,
    }).to_csv(pred_path, index=False)
    print(f"[11] Predictions → {pred_path}")

    # ── External test set ─────────────────────────────────────────────────────
    ext_path = SPLITS_DIR / "external_test.csv"
    if ext_path.exists():
        print(f"\n[11] External test set: {ext_path}")
        ext_iks = set(pd.read_csv(ext_path)["inchikey"].astype(str))
        agg_external = agg_df[agg_df["ligand_id"].isin(ext_iks)].copy()
        if not agg_external.empty:
            X_ext = np.stack(agg_external["feature_vec"].values).astype(np.float32)
            y_ext = agg_external["label"].values.astype(np.float32)
            iks_ext = agg_external["ligand_id"].values
        else:
            X_ext = np.zeros((0, in_dim), dtype=np.float32)
            y_ext = np.zeros((0,), dtype=np.float32)
            iks_ext = np.array([], dtype=object)
        if len(X_ext) > 0:
            ds  = TensorDataset(torch.tensor(X_ext, dtype=torch.float32),
                                torch.tensor(y_ext, dtype=torch.float32))
            ldr = DataLoader(ds, batch_size=args.batch_size)
            fold_ext_preds = []
            for fold_idx, (checkpoint_paths, scaler_group) in enumerate(zip(fold_checkpoint_groups, fold_scaler_groups), start=1):
                repeat_preds = []
                for ckpt_path, scaler in zip(checkpoint_paths, scaler_group):
                    if not ckpt_path.exists():
                        sys.exit(f"ERROR: Missing checkpoint for fold {fold_idx}: {ckpt_path}")
                    X_ext_input = transform_with_scaler(X_ext, scaler)
                    ds  = TensorDataset(torch.tensor(X_ext_input, dtype=torch.float32),
                                        torch.tensor(y_ext, dtype=torch.float32))
                    ldr = DataLoader(ds, batch_size=args.batch_size)
                    model = DNNNet(in_dim=in_dim).to(device)
                    model.load_state_dict(torch.load(ckpt_path, map_location=device))
                    repeat_preds.append(collect_predictions(model, ldr, device))
                fold_ext_preds.append(np.stack(repeat_preds, axis=0).mean(axis=0))

            ext_pred_matrix = np.stack(fold_ext_preds, axis=0)
            ext_pred_mean = ext_pred_matrix.mean(axis=0)
            ext_pred_std = ext_pred_matrix.std(axis=0)
            ext_met = compute_metrics_from_scores(y_ext, ext_pred_mean)
            print(f"  [external/cv] AUC={ext_met.get('auc_roc', float('nan')):.4f}  "
                  f"PR-AUC={ext_met.get('auc_pr', float('nan')):.4f}  "
                  f"ACC={ext_met.get('acc', float('nan')):.4f}  "
                f"PREC={ext_met.get('precision', float('nan')):.4f}  "
                f"REC={ext_met.get('recall', float('nan')):.4f}  "
                f"SPEC={ext_met.get('specificity', float('nan')):.4f}  "
                f"F1={ext_met.get('f1', float('nan')):.4f}  "
                  f"EF1%={ext_met.get('ef1', float('nan')):.2f}  "
                  f"EF5%={ext_met.get('ef5', float('nan')):.2f}")
            metrics_path = model_dir / "metrics_external_cv.json"
            with open(metrics_path, "w") as f:
                json.dump({
                    "split_type": "external_cv_ensemble",
                    "n_folds": args.n_folds,
                    "loss": args.loss,
                    "focal_gamma": args.focal_gamma,
                    "focal_alpha": args.focal_alpha,
                    "feature_block": args.feature_block,
                    "feature_scale": effective_feature_scale,
                    "split_seed": split_seed,
                    "label_threshold": args.label_threshold,
                    "train_sampling": args.train_sampling,
                    "sampling_group": args.sampling_group,
                    "sampling_repeats": args.sampling_repeats,
                    "sampling_target_ratio": args.sampling_target_ratio,
                    "n_test": int(len(X_ext)),
                    "test": {k: float(v) for k, v in ext_met.items()},
                }, f, indent=2)
            pred_path = model_dir / "predictions_external_cv.csv"
            pred_df = pd.DataFrame({
                "inchikey": iks_ext,
                "y_true": y_ext.astype(int),
                "y_pred": ext_pred_mean,
                "y_pred_std": ext_pred_std,
            })
            for fold_idx, fold_preds in enumerate(ext_pred_matrix, start=1):
                pred_df[f"y_pred_fold{fold_idx}"] = fold_preds
            pred_df.to_csv(pred_path, index=False)
            print(f"  Metrics → {metrics_path}")
            print(f"  Predictions → {pred_path}")

    print(f"\n[11] Done. Results in {model_dir}")


if __name__ == "__main__":
    main()
