#!/usr/bin/env python3
"""Transfer-head definition and deterministic utilities."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
from torch import nn


class TransferHead(nn.Module):
    """Dynamic-GLEP-lineage binary head: 128 -> 64 -> 32 -> 1 logits."""

    def __init__(self, input_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fit_minmax(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    minimum = values.min(axis=0).astype(np.float32)
    maximum = values.max(axis=0).astype(np.float32)
    scale = maximum - minimum
    scale[scale == 0.0] = 1.0
    return minimum, scale


def fit_fold_minmax(
    complex_embeddings: np.ndarray,
    complex_ligand_ids: np.ndarray,
    training_ligand_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit on every complex belonging to training ligands, never validation rows."""
    mask = np.isin(complex_ligand_ids, training_ligand_ids, assume_unique=False)
    if not mask.any():
        raise ValueError("No per-complex embeddings belong to the training fold")
    minimum, scale = fit_minmax(complex_embeddings[mask])
    return minimum, scale, mask


def apply_minmax(
    values: np.ndarray,
    minimum: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    return ((values - minimum) / scale).astype(np.float32)


def safe_load_state_dict(path: str, device: str = "cpu") -> dict[str, Any]:
    try:
        value = torch.load(path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Loading project checkpoints requires PyTorch with weights_only support"
        ) from exc
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and torch.is_tensor(tensor)
        for key, tensor in value.items()
    ):
        raise RuntimeError(f"Checkpoint is not a tensor-only state dict: {path}")
    return value
