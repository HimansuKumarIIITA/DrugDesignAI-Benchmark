#!/usr/bin/env python3
"""
dnn.py
------------------------
Train the SAFC engineered-feature DNN (multilayer perceptron).

Architecture:
  input_dim → 64 → 32 → 1 (Sigmoid)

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

Usage:
    python workflow/training/dnn.py [--aggregator mean|concat]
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

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT          = Path(__file__).resolve().parents[2]
CFG_PATH      = ROOT / "configs" / "config.yaml"
with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)

PATHS = CFG.get("paths", {})
GRAPH_MANIFEST = ROOT / "graphs" / "manifests" / "graph_manifest.csv"
SPLITS_DIR    = ROOT / "splits"
DEFAULT_MODEL_DIR = ROOT / "models" / "dnn"
INTERNAL_CSV  = ROOT / PATHS.get("ligand_internal_csv", "data/processed/ligand_internal.csv")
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


def resolve_torch_device(requested: str) -> torch.device:
    """Resolve a usable device, including CUDA architecture compatibility."""
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        return torch.device("cpu")

    capability = torch.cuda.get_device_capability(0)
    required_arch = f"sm_{capability[0]}{capability[1]}"
    compiled_arches = set(torch.cuda.get_arch_list())
    if required_arch not in compiled_arches:
        message = (
            f"CUDA device requires {required_arch}, but this PyTorch build supports "
            f"{sorted(compiled_arches)}"
        )
        if requested == "cuda":
            raise RuntimeError(message)
        print(f"[dnn] {message}; falling back to CPU")
        return torch.device("cpu")
    return torch.device("cuda")


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a generator with a fixed seed for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def split_seed(base_seed: int, split_type: str) -> int:
    """Derive a stable per-split seed so split order does not affect results."""
    return base_seed + SPLIT_SEED_OFFSETS.get(split_type, 0)


# ── DNN ─────────────────────────────────────────────────────────────────────

class DNNNet(nn.Module):
    """input_dim → 64 → 32 → 1, Sigmoid output (binary classification)."""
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


def strict_binary_labels(values: pd.Series, source: str) -> pd.Series:
    """Return integer labels only when every value is exactly 0 or 1."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{source} contains non-numeric or non-finite labels")
    observed = set(numeric.astype(float).unique())
    if not observed.issubset({0.0, 1.0}):
        raise ValueError(
            f"{source} labels must be exactly 0 or 1; observed {sorted(observed)}"
        )
    return numeric.astype(int)


def validate_metadata_identifiers(frame: pd.DataFrame, source: Path) -> None:
    if "inchikey" not in frame.columns:
        raise ValueError(f"{source} must contain an 'inchikey' column")
    identifiers = frame["inchikey"].astype("string")
    if identifiers.isna().any() or identifiers.str.strip().eq("").any():
        raise ValueError(f"{source} contains missing or blank inchikey values")
    if identifiers.duplicated().any():
        duplicates = sorted(identifiers[identifiers.duplicated(keep=False)].unique())
        raise ValueError(f"{source} contains duplicate inchikey values: {duplicates[:5]}")


def resolve_feature_path(manifest_path: Path, value: object) -> Path:
    """Resolve public repo-relative paths and custom manifest-relative paths."""
    path = Path(str(value))
    if path.is_absolute():
        return path
    root_candidate = ROOT / path
    if root_candidate.is_file():
        return root_candidate
    return manifest_path.parent / path


def scaffold_groups(df_lig: pd.DataFrame) -> np.ndarray:
    """Build group IDs without collapsing every acyclic ligand into one group."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError("RDKit is required for scaffold cross-validation") from exc

    groups: list[str] = []
    for row_idx, row in df_lig.reset_index(drop=True).iterrows():
        smiles = str(row.get("smiles_canon", "") or "")
        ligand_id = str(row.get("ligand_id", row.get("inchikey", row_idx)))
        if not smiles.strip() or smiles.lower() == "nan":
            raise ValueError(f"Missing SMILES for ligand {ligand_id}")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES for ligand {ligand_id}: {smiles!r}")
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=molecule, includeChirality=False
        )
        groups.append(
            f"scaffold:{scaffold}" if scaffold else f"acyclic:{canonical}"
        )
    return np.asarray(groups, dtype=object)


def validated_cv_splits(
    df_lig: pd.DataFrame,
    y: np.ndarray,
    n_folds: int,
    seed: int,
    mode: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create CV folds and fail if any fold cannot support binary metrics."""
    y_raw = np.asarray(y, dtype=float)
    if not np.isfinite(y_raw).all() or not set(np.unique(y_raw)).issubset({0.0, 1.0}):
        raise ValueError("Cross-validation labels must be exactly 0 or 1")
    y_int = y_raw.astype(int)
    if len(np.unique(y_int)) != 2:
        raise ValueError("Cross-validation requires labels from both binary classes")
    class_counts = np.bincount(y_int, minlength=2)
    if int(class_counts.min()) < n_folds:
        raise ValueError(
            f"{n_folds}-fold CV requires at least {n_folds} samples in each class; "
            f"observed class counts {class_counts.tolist()}"
        )

    if mode == "random":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y_int)), y_int))
        groups = None
    elif mode == "scaffold":
        groups = scaffold_groups(df_lig)
        if len(np.unique(groups)) < n_folds:
            raise ValueError(
                f"{n_folds}-fold scaffold CV requires at least {n_folds} distinct groups"
            )
        splitter = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=seed
        )
        splits = list(splitter.split(np.zeros(len(y_int)), y_int, groups))
    else:
        raise ValueError(f"Unknown CV split mode: {mode!r}")

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"CV fold {fold_idx} is empty")
        if len(np.unique(y_int[train_idx])) != 2 or len(np.unique(y_int[val_idx])) != 2:
            raise ValueError(
                f"CV fold {fold_idx} does not contain both classes in train and validation"
            )
        if groups is not None:
            overlap = set(groups[train_idx]) & set(groups[val_idx])
            if overlap:
                raise AssertionError(f"CV fold {fold_idx} leaks scaffold groups")
    return splits


def scaffold_kfold(df_lig: pd.DataFrame, n_folds: int = 5, seed: int = 42):
    """
    Stratified, group-disjoint Bemis-Murcko scaffold CV.

    Yields (train_indices, val_indices) as integer index arrays into df_lig.
    """
    if "label" not in df_lig.columns:
        raise ValueError("scaffold_kfold requires a binary 'label' column")
    yield from validated_cv_splits(
        df_lig,
        df_lig["label"].to_numpy(),
        n_folds=n_folds,
        seed=seed,
        mode="scaffold",
    )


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


def sample_balanced_bootstrap_indices(train_df: pd.DataFrame, seed: int) -> np.ndarray:
    """Bootstrap each class to the majority-class size within one training fold."""
    rng = np.random.default_rng(seed)
    class_rows = [
        train_df.loc[train_df["label"].eq(label), "row_idx"].to_numpy(dtype=int)
        for label in (0, 1)
    ]
    if any(len(rows) == 0 for rows in class_rows):
        return train_df["row_idx"].to_numpy(dtype=int)
    target = max(len(rows) for rows in class_rows)
    sampled = [rng.choice(rows, size=target, replace=True) for rows in class_rows]
    combined = np.concatenate(sampled)
    rng.shuffle(combined)
    return combined.astype(int)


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

    The none mode repeats the full fold for a seed ensemble. Balanced bootstrap
    resamples individual ligand rows within each class. Positive undersampling
    can operate at ligand or scaffold level.
    """
    if sampling_mode == "none":
        repeats = max(1, repeats)
        full_subset = np.arange(len(train_idx), dtype=int)
        return [full_subset.copy() for _ in range(repeats)]

    if sampling_mode == "repeated_balanced_bootstrap":
        train_df = agg_internal.iloc[train_idx].copy().reset_index(drop=True)
        train_df["row_idx"] = np.arange(len(train_df), dtype=int)
        return [
            sample_balanced_bootstrap_indices(train_df, seed + repeat_idx * REPEAT_SEED_OFFSET)
            for repeat_idx in range(max(1, repeats))
        ]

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
                    checkpoint_path: Path) -> tuple[dict, np.ndarray, object | None]:
    """Train for a fixed epoch budget and return validation results."""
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
            print(
                f"  epoch {epoch:3d}  val_auc={val_auc:.4f}  "
                f"val_loss={val_loss:.4f}"
            )

    # The outer validation fold is used only for evaluation. It never selects
    # an epoch, so every candidate receives the same fixed training budget.
    final_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
    torch.save(final_state, checkpoint_path)
    joblib.dump(scaler, checkpoint_path.with_suffix(".scaler.joblib"))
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
            raise RuntimeError(
                f"repeat {repeat_idx} produced non-finite validation predictions"
            )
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
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Fixed epoch budget; the outer CV validation fold never selects an epoch.",
    )
    parser.add_argument("--batch-size",  type=int, default=64)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Training device; auto falls back to CPU when the PyTorch build lacks the GPU architecture.",
    )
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
        choices=["none", "repeated_pos_undersample", "repeated_balanced_bootstrap"],
        help="Optional training-fold resampling strategy for class imbalance handling; balanced bootstrap works for either class direction.",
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
    device = resolve_torch_device(args.device)
    print(f"[dnn] Device: {device}")
    print(f"[dnn] Deterministic mode: {args.deterministic}")
    if args.loss == "focal":
        print(f"[dnn] Loss: focal (gamma={args.focal_gamma}, alpha={args.focal_alpha})")
    else:
        print(f"[dnn] Loss: {args.loss}")

    # ── Load graph manifest ───────────────────────────────────────────────────
    manifest_path = Path(args.graph_manifest).resolve()
    if not manifest_path.exists():
        sys.exit(f"ERROR: {manifest_path} not found. Run build_complex_features.py first.")
    gdf = pd.read_csv(manifest_path)
    required_manifest_columns = {"ligand_id", "state_arm", "receptor_id", "file_path"}
    missing_columns = required_manifest_columns - set(gdf.columns)
    if missing_columns:
        sys.exit(
            f"ERROR: {manifest_path} is missing columns: {sorted(missing_columns)}"
        )
    print(f"[dnn] Graph manifest: {len(gdf)} rows, {gdf['ligand_id'].nunique()} ligands")

    # ── Load feature vectors from .pkl files ──────────────────────────────────
    import pickle
    feat_rows = []
    missing_paths = []
    for _, row in gdf.iterrows():
        fpath = resolve_feature_path(manifest_path, row["file_path"])
        if not fpath.exists():
            missing_paths.append(str(row["file_path"]))
            continue
        with open(fpath, "rb") as f:
            data = pickle.load(f)
        feat = np.asarray(data.get("features"), dtype=np.float32)
        if feat.shape != (128,):
            sys.exit(f"ERROR: {fpath} has feature shape {feat.shape}; expected (128,).")
        if not np.isfinite(feat).all():
            sys.exit(f"ERROR: {fpath} contains non-finite feature values.")
        feat_rows.append({
            "ligand_id":   row["ligand_id"],
            "state_arm":   row["state_arm"],
            "receptor_id": row["receptor_id"],
            "feature_vec": feat,
        })
    if missing_paths:
        sys.exit(
            "ERROR: Graph manifest references missing feature files, including: "
            + ", ".join(missing_paths[:5])
        )
    print(f"[dnn] Loaded {len(feat_rows)} feature vectors")
    if not feat_rows:
        sys.exit("ERROR: No feature vectors loaded.")

    feat_df = pd.DataFrame(feat_rows)

    # ── Aggregate per ligand ──────────────────────────────────────────────────
    state_arms = sorted(feat_df["state_arm"].unique())
    print(f"[dnn] State arms: {state_arms}")
    agg_df     = aggregate_features(feat_df, aggregator=args.aggregator,
                                    state_arms=state_arms)
    if args.feature_block != "all":
        agg_df["feature_vec"] = agg_df["feature_vec"].map(
            lambda vec: select_feature_block(vec, args.feature_block, args.aggregator, state_arms)
        )
    in_dim = agg_df.iloc[0]["feature_vec"].shape[0]
    print(
        f"[dnn] Aggregated: {len(agg_df)} ligands, feature dim={in_dim} "
        f"(feature block={args.feature_block})"
    )

    # ── Load internal metadata ────────────────────────────────────────────────
    internal_csv = Path(args.internal_csv).resolve()
    if not internal_csv.exists():
        sys.exit(f"ERROR: {internal_csv} not found.")
    internal = pd.read_csv(internal_csv)
    validate_metadata_identifiers(internal, internal_csv)
    if args.use_existing_labels:
        if "label" not in internal.columns:
            sys.exit(f"ERROR: {internal_csv} must contain 'label' when --use-existing-labels is set.")
        try:
            derived = strict_binary_labels(internal["label"], str(internal_csv))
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
    smiles_column = "smiles_canon" if "smiles_canon" in internal.columns else "smiles"
    if args.cv_split_mode == "scaffold" and smiles_column not in internal.columns:
        sys.exit(
            f"ERROR: {internal_csv} requires smiles_canon or smiles for scaffold CV."
        )
    smiles_map = (
        dict(zip(internal["inchikey"], internal[smiles_column]))
        if smiles_column in internal.columns
        else dict(zip(internal["inchikey"], internal["inchikey"]))
    )
    if args.use_existing_labels:
        print(f"[dnn] Labels loaded from existing label columns in {internal_csv.name}")
    else:
        print(f"[dnn] Labels derived from pActivity > {args.label_threshold:.3f}")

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
        agg_internal["sampling_group"] = scaffold_groups(agg_internal)
    n_pos = int((agg_internal["label"] == 1).sum())
    n_neg = int((agg_internal["label"] == 0).sum())
    print(f"[dnn] Labels: {n_pos} active, {n_neg} inactive")
    print(
        f"[dnn] Train sampling: {args.train_sampling} "
        f"(group={args.sampling_group}, repeats={args.sampling_repeats}, ratio={args.sampling_target_ratio:.3f})"
    )
    effective_feature_scale = args.feature_scale
    if args.feature_block == "ligand_score" and args.feature_scale == "none":
        effective_feature_scale = "zscore"
    print(f"[dnn] Feature scaling: {effective_feature_scale}")
    print(f"[dnn] CV split mode: {args.cv_split_mode}")
    print(f"[dnn] CV split seed: {split_seed}")

    X_all = np.stack(agg_internal["feature_vec"].values).astype(np.float32)
    y_all = agg_internal["label"].values.astype(np.float32)
    iks   = agg_internal["ligand_id"].values

    # ── Prepare output dirs ───────────────────────────────────────────────────
    model_dir = Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = model_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    cv_iter = validated_cv_splits(
        agg_internal,
        y_all,
        n_folds=args.n_folds,
        seed=split_seed,
        mode=args.cv_split_mode,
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
        print(f"[dnn] Fold {fold_idx}/{args.n_folds}")
        current_seed = args.seed + fold_idx - 1
        print(f"[dnn] Fold seed: {current_seed}")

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
            checkpoint_paths = [ckpt_dir / f"fold{fold_idx}.pt"]
        else:
            checkpoint_paths = [
                ckpt_dir / f"fold{fold_idx}_repeat{repeat_idx}.pt"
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
                "sampling_unit": (
                    "ligand"
                    if args.train_sampling == "repeated_balanced_bootstrap"
                    else (
                        "full_training_fold"
                        if args.train_sampling == "none"
                        else args.sampling_group
                    )
                ),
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
    if args.train_sampling == "repeated_balanced_bootstrap":
        sampling_unit = "ligand"
    elif args.train_sampling == "none":
        sampling_unit = "full_training_fold"
    else:
        sampling_unit = args.sampling_group

    inference_members = []
    for fold_idx, checkpoint_paths in enumerate(fold_checkpoint_groups, start=1):
        for repeat_idx, checkpoint_path in enumerate(checkpoint_paths, start=1):
            scaler_path = checkpoint_path.with_suffix(".scaler.joblib")
            if not checkpoint_path.is_file() or not scaler_path.is_file():
                raise RuntimeError(
                    f"Missing checkpoint or scaler for fold {fold_idx}, repeat {repeat_idx}"
                )
            inference_members.append({
                "fold": fold_idx,
                "repeat": repeat_idx,
                "checkpoint": checkpoint_path.relative_to(model_dir).as_posix(),
                "scaler": scaler_path.relative_to(model_dir).as_posix(),
            })

    model_metadata = {
        "schema_version": 1,
        "scorer_backend": "pytorch_mlp",
        "architecture": {
            "class": "DNNNet",
            "input_dim": int(in_dim),
            "hidden_dims": [64, 32],
            "output": "sigmoid_binary_probability",
        },
        "checkpoint_format": "pytorch_state_dict",
        "scaler_format": "joblib",
        "aggregator": args.aggregator,
        "state_arms": state_arms,
        "feature_block": args.feature_block,
        "feature_scale": effective_feature_scale,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "focal_alpha": args.focal_alpha,
        "checkpoint_policy": "fixed_epochs_no_outer_validation_selection",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "training_device": str(device),
        "deterministic": args.deterministic,
        "label_source": "label" if args.use_existing_labels else "pActivity",
        "label_threshold": None if args.use_existing_labels else args.label_threshold,
        "class_mapping": {"inactive": 0, "active": 1},
        "train_sampling": args.train_sampling,
        "sampling_group_requested": args.sampling_group,
        "sampling_group_applied": args.train_sampling == "repeated_pos_undersample",
        "sampling_unit": sampling_unit,
        "ensemble_repeats": args.sampling_repeats,
        "cv_split_mode": args.cv_split_mode,
        "n_folds": args.n_folds,
        "split_seed": split_seed,
    }
    with open(model_dir / "model_meta.json", "w") as handle:
        json.dump(model_metadata, handle, indent=2)
    with open(model_dir / "inference_manifest.json", "w") as handle:
        json.dump({
            **model_metadata,
            "ensemble_policy": "mean_probability_across_all_cv_fold_members",
            "members": inference_members,
        }, handle, indent=2)

    print(f"\n[dnn] OOF CV — AUC={oof_metrics.get('auc_roc', float('nan')):.4f}  "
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
            "cv_type": args.cv_split_mode,
            "n_folds": args.n_folds,
            "aggregator": args.aggregator,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma,
            "focal_alpha": args.focal_alpha,
            "feature_block": args.feature_block,
            "feature_scale": effective_feature_scale,
            "checkpoint_policy": "fixed_epochs_no_outer_validation_selection",
            "epochs": args.epochs,
            "split_seed": split_seed,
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
    print(f"[dnn] Metrics → {metrics_path}")

    pred_path = model_dir / "predictions_cv.csv"
    pd.DataFrame({
        "inchikey": iks,
        "y_true": y_all.astype(int),
        "y_pred": oof_preds,
        "fold": fold_assignments,
    }).to_csv(pred_path, index=False)
    print(f"[dnn] Predictions → {pred_path}")

    print(f"\n[dnn] Done. Results in {model_dir}")


if __name__ == "__main__":
    main()
