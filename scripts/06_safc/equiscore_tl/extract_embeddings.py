#!/usr/bin/env python3
"""Extract the official EquiScore 128-D graph representation for each complex."""

from __future__ import annotations

import argparse
import atexit
import json
import pickle
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

# The upstream checkout is integrity checked before every import. Prevent
# ordinary imports from dirtying that checkout with bytecode caches.
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    adapter_source_sha256,
    atomic_json,
    equiscore_namespace,
    load_config,
    provenance,
    record_path,
    repo_path,
    require_columns,
    require_reference_device,
    require_reference_runtime,
    safe_identifier,
    sha256_file,
    verify_upstream,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--prepared-manifest", required=True)
    parser.add_argument(
        "--dataset-id",
        required=True,
        choices=["training", "candidates"],
    )
    parser.add_argument("--checkpoint-profile", choices=["leadopt", "screen"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--diagnostic-id")
    parser.add_argument("--keep-graph-cache", action="store_true")
    return parser.parse_args()


def _load_checkpoint(torch: Any, path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "The EquiScore adapter requires PyTorch with weights_only loading"
        ) from exc
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model"), dict
    ):
        raise TypeError("Official checkpoint does not contain a model state dictionary")
    return checkpoint


def _install_dgl_compatibility() -> list[str]:
    """Map the one legacy DGL symbol used by pinned EquiScore to its new name."""
    from dgl import function

    installed = []
    if not hasattr(function, "src_mul_edge"):
        if not hasattr(function, "u_mul_e"):
            raise RuntimeError("DGL provides neither src_mul_edge nor u_mul_e")
        function.src_mul_edge = function.u_mul_e
        installed.append("dgl.function.src_mul_edge=dgl.function.u_mul_e")
    return installed


def _load_model(config: dict, upstream: Path, checkpoint_spec: dict, device: str):
    import torch

    _install_dgl_compatibility()
    sys.path.insert(0, str(upstream))
    try:
        from model.equiscore import EquiScore
    finally:
        sys.path.pop(0)
    model = EquiScore(equiscore_namespace(config))
    checkpoint = _load_checkpoint(torch, Path(checkpoint_spec["path"]))
    state = dict(checkpoint["model"])
    permitted_metadata = {"mu", "dev"}
    unexpected = set(state) - set(model.state_dict()) - permitted_metadata
    missing = set(model.state_dict()) - set(state)
    shape_mismatch = {
        key
        for key in set(model.state_dict()) & set(state)
        if tuple(model.state_dict()[key].shape) != tuple(state[key].shape)
    }
    if unexpected or missing or shape_mismatch:
        raise RuntimeError(
            "Official checkpoint/model contract mismatch: "
            f"unexpected={sorted(unexpected)}, missing={sorted(missing)}, "
            f"shape_mismatch={sorted(shape_mismatch)}"
        )
    model.load_state_dict(
        {key: value for key, value in state.items() if key not in permitted_metadata},
        strict=True,
    )
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("EquiScore backbone was not fully frozen")
    return model


def _load_dataset_class(upstream: Path):
    sys.path.insert(0, str(upstream))
    try:
        # Upstream's utils.utils imports ESDataset, while dataset.py imports
        # utils.utils. Its own entry points import utils first; preserve that
        # order here to avoid the otherwise exposed circular import.
        import utils.utils  # noqa: F401
        from dataset.dataset import ESDataset
    finally:
        sys.path.pop(0)
    return ESDataset


def _load_ifp_function(upstream: Path):
    sys.path.insert(0, str(upstream))
    try:
        from utils.ifp_construct import get_nonBond_pair
    finally:
        sys.path.pop(0)
    return get_nonBond_pair


def _write_official_ifp_cache(
    path: Path,
    get_nonbond_pair: Any,
    zero_ifp_policy: str,
) -> tuple[int, int]:
    """Run upstream IFP construction explicitly so its dataset cannot hide errors."""
    if zero_ifp_policy not in {"allow_and_record", "fail"}:
        raise ValueError(f"Unsupported zero-IFP policy: {zero_ifp_policy!r}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, tuple) or len(payload) not in {2, 4}:
        raise TypeError("Prepared EquiScore input must contain a ligand/pocket tuple")
    ligand, pocket = payload[:2]
    with warnings.catch_warnings():
        # ProLIF 1.0 calls a pandas API that is deprecated in newer pandas.
        # Restrict suppression to that one known warning and this one call.
        warnings.filterwarnings(
            "ignore",
            message=r"DataFrame\.groupby with axis=1 is deprecated.*",
            category=FutureWarning,
        )
        atom_pairs, interaction_types = get_nonbond_pair(ligand, pocket)
    if len(atom_pairs) != len(interaction_types):
        raise RuntimeError("EquiScore IFP atom-pair/type counts differ")
    normalized_pairs = [tuple(int(value) for value in pair) for pair in atom_pairs]
    if any(
        len(pair) != 2
        or pair[0] < 0
        or pair[0] >= ligand.GetNumAtoms()
        or pair[1] < 0
        or pair[1] >= pocket.GetNumAtoms()
        for pair in normalized_pairs
    ):
        raise RuntimeError("EquiScore IFP contains an out-of-range atom index")
    if zero_ifp_policy == "fail" and not normalized_pairs:
        raise RuntimeError("EquiScore IFP produced no protein-ligand interactions")
    with path.open("wb") as handle:
        pickle.dump(
            (ligand, pocket, normalized_pairs, list(interaction_types)),
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return len(normalized_pairs), len(set(normalized_pairs))


def _geometric_contact_qc(path: Path, cutoff: float) -> tuple[float, int]:
    """Measure raw ligand-pocket contacts under the official distance cutoff."""
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, tuple) or len(payload) not in {2, 4}:
        raise TypeError("Prepared EquiScore input must contain a ligand/pocket tuple")
    ligand, pocket = payload[:2]
    ligand_xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=float)
    pocket_xyz = np.asarray(pocket.GetConformer().GetPositions(), dtype=float)
    distances = np.linalg.norm(ligand_xyz[:, None, :] - pocket_xyz[None, :, :], axis=2)
    if distances.size == 0 or not np.isfinite(distances).all():
        raise ValueError("Prepared complex has invalid ligand-pocket coordinates")
    return float(distances.min()), int((distances < cutoff).sum())


def _trusted_runtime_path(value: object, trusted_root: Path) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        raise ValueError("Prepared-input manifests must not contain absolute paths")
    resolved = (REPO_ROOT / path).resolve()
    try:
        resolved.relative_to(trusted_root)
    except ValueError as exc:
        raise ValueError(
            "Prepared-input path escapes its generated cache directory"
        ) from exc
    return resolved


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    config, config_path = load_config(args.config)
    adapter_hash = adapter_source_sha256()
    diagnostic_id = (
        safe_identifier(args.diagnostic_id, "diagnostic_id")
        if args.diagnostic_id
        else None
    )
    if args.allow_partial and diagnostic_id is None:
        raise ValueError("Partial extraction requires --diagnostic-id")
    require_reference_device(config, args.device)
    versions = require_reference_runtime(config)
    upstream, checkpoint_spec = verify_upstream(config, args.checkpoint_profile)
    compatibility_aliases = _install_dgl_compatibility()
    manifest_path = Path(args.prepared_manifest).expanduser().resolve()
    runtime_root = repo_path(config["runtime"]["data_dir"])
    if diagnostic_id is not None:
        runtime_root = runtime_root / "diagnostics" / diagnostic_id
    expected_manifest_path = (
        runtime_root / "pockets" / args.dataset_id / "prepared_complexes.csv"
    )
    if manifest_path != expected_manifest_path:
        raise ValueError(
            f"Canonical extraction requires prepared manifest {expected_manifest_path}"
        )
    manifest = pd.read_csv(manifest_path)
    require_columns(
        manifest.columns,
        {
            "complex_id",
            "ligand_id",
            "receptor_id",
            "state_arm",
            "equiscore_input",
            "status",
            "input_sha256",
        },
        manifest_path,
    )
    if manifest["complex_id"].astype(str).duplicated().any():
        raise ValueError("Prepared manifest contains duplicate complex_id values")
    for column in ["complex_id", "ligand_id", "receptor_id", "state_arm"]:
        if (
            manifest[column].isna().any()
            or manifest[column].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Prepared manifest contains empty {column} values")
    n_requested = len(manifest)
    preparation_summary_path = manifest_path.parent / "preparation_summary.json"
    if not preparation_summary_path.is_file():
        raise FileNotFoundError("Complex-preparation provenance is required")
    preparation_summary = json.loads(
        preparation_summary_path.read_text(encoding="utf-8")
    )
    expected_preparation_values = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "dataset_id": args.dataset_id,
        "diagnostic_id": diagnostic_id,
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_hash,
        "report": record_path(manifest_path),
        "report_sha256": sha256_file(manifest_path),
        "n_requested": n_requested,
        "receptor_ensemble_sha256": sha256_file(
            repo_path(config["inputs"]["receptor_ensemble"])
        ),
    }
    for key, expected_value in expected_preparation_values.items():
        if preparation_summary.get(key) != expected_value:
            raise ValueError(f"Complex-preparation provenance mismatch for {key}")
    if preparation_summary.get("runtime_versions") != versions:
        raise ValueError("Prepared complexes were built under a different runtime")
    if (
        preparation_summary.get("n_ready") + preparation_summary.get("n_error")
        != n_requested
    ):
        raise ValueError(
            "Complex-preparation provenance row accounting is inconsistent"
        )
    prepared_input_dir_value = preparation_summary.get("prepared_input_dir")
    if (
        not isinstance(prepared_input_dir_value, str)
        or Path(prepared_input_dir_value).is_absolute()
    ):
        raise ValueError(
            "Prepared-input directory provenance must be repository-relative"
        )
    trusted_input_root = (REPO_ROOT / prepared_input_dir_value).resolve()
    try:
        trusted_input_root.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError("Prepared-input directory escapes the repository") from exc
    not_ready = manifest["status"].astype(str) != "ready"
    if not_ready.any() and not args.allow_partial:
        raise RuntimeError(
            f"{int(not_ready.sum())} manifest rows are not ready; refusing silent filtering"
        )
    preparation_failures = [
        {
            "complex_id": str(row.complex_id),
            "stage": "prepared_manifest_status",
            "error_type": str(getattr(row, "error_type", "NotReady")) or "NotReady",
            "error_message": str(getattr(row, "error_message", "not ready"))[:1000],
        }
        for row in manifest.loc[not_ready].itertuples(index=False)
    ]
    manifest = manifest.loc[~not_ready].reset_index(drop=True)
    if manifest.empty:
        raise ValueError("Prepared manifest has no ready complexes")

    output = (
        runtime_root
        / "embeddings"
        / args.dataset_id
        / checkpoint_spec["profile"]
        / "complex_embeddings.npz"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    graph_cache = Path(
        tempfile.mkdtemp(prefix="graph_cache.", dir=output.parent)
    ).resolve()

    def cleanup_graph_cache() -> None:
        shutil.rmtree(graph_cache, ignore_errors=True)

    if not args.keep_graph_cache:
        atexit.register(cleanup_graph_cache)

    cache_paths: list[str] = []
    cache_ifp_counts: list[int] = []
    cache_ifp_unique_counts: list[int] = []
    cache_minimum_distances: list[float] = []
    cache_cross_edge_counts: list[int] = []
    usable_rows: list[int] = []
    get_nonbond_pair = _load_ifp_function(upstream)
    for index, row in manifest.iterrows():
        source = _trusted_runtime_path(row["equiscore_input"], trusted_input_root)
        try:
            if not source.is_file():
                raise FileNotFoundError(source)
            observed = sha256_file(source)
            if observed != str(row["input_sha256"]):
                raise RuntimeError(
                    f"prepared input hash mismatch: expected {row['input_sha256']}, "
                    f"found {observed}"
                )
            # The source ID remains metadata; a row number, not user-controlled
            # text, names the disposable graph cache.
            destination = graph_cache / f"{index:08d}.pkl"
            shutil.copyfile(source, destination)
            minimum_distance, cross_edge_count = _geometric_contact_qc(
                destination,
                float(config["encoder"]["geometric_cutoff_angstrom"]),
            )
            ifp_count, ifp_unique_count = _write_official_ifp_cache(
                destination,
                get_nonbond_pair,
                str(config["preprocessing"]["zero_ifp_policy"]),
            )
            cache_paths.append(str(destination))
            cache_ifp_counts.append(ifp_count)
            cache_ifp_unique_counts.append(ifp_unique_count)
            cache_minimum_distances.append(minimum_distance)
            cache_cross_edge_counts.append(cross_edge_count)
            usable_rows.append(index)
        except Exception as exc:  # noqa: BLE001 - preserve a row-level failure record
            preparation_failures.append(
                {
                    "complex_id": str(row["complex_id"]),
                    "stage": "cache_copy_or_official_ifp_construction",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc).replace("\n", " ")[:1000],
                }
            )
    manifest = manifest.iloc[usable_rows].reset_index(drop=True)

    import torch

    model = _load_model(config, upstream, checkpoint_spec, args.device)
    dataset_class = _load_dataset_class(upstream)
    dataset = dataset_class(
        cache_paths,
        equiscore_namespace(config),
        data_dir="",
        debug=False,
    )
    captured: dict[str, Any] = {}

    def capture_embedding(_module: Any, inputs: tuple[Any, ...]) -> None:
        captured["value"] = inputs[0].detach()

    hook = model.MLP_layer.register_forward_pre_hook(capture_embedding)
    embeddings: list[np.ndarray] = []
    official_scores: list[np.ndarray] = []
    accepted_indices: list[int] = []
    graph_failures: list[dict[str, str]] = []
    try:
        for start in range(0, len(dataset), args.batch_size):
            samples = []
            row_indices = []
            for index in range(start, min(start + args.batch_size, len(dataset))):
                try:
                    sample = dataset[index]
                except Exception as exc:  # noqa: BLE001 - preserve row-level failure
                    graph_failures.append(
                        {
                            "complex_id": str(manifest.iloc[index]["complex_id"]),
                            "stage": "official_graph_construction",
                            "error_type": type(exc).__name__,
                            "error_message": str(exc).replace("\n", " ")[:1000],
                        }
                    )
                    continue
                if sample is None:
                    graph_failures.append(
                        {
                            "complex_id": str(manifest.iloc[index]["complex_id"]),
                            "stage": "official_graph_construction",
                            "error_type": "GraphConstructionError",
                            "error_message": "ESDataset returned None",
                        }
                    )
                else:
                    samples.append(sample)
                    row_indices.append(index)
            if not samples:
                continue
            graph, full_graph, _ = dataset.collate(samples)
            graph = graph.to(args.device)
            full_graph = full_graph.to(args.device)
            captured.clear()
            with torch.inference_mode():
                logits = model(graph, full_graph)
            if "value" not in captured:
                raise RuntimeError(
                    "EquiScore MLP pre-hook did not capture an embedding"
                )
            batch_embedding = captured["value"]
            expected_dim = int(config["encoder"]["embedding_dimension"])
            if batch_embedding.ndim != 2 or batch_embedding.shape != (
                len(samples),
                expected_dim,
            ):
                raise RuntimeError(
                    f"Expected EquiScore embedding {(len(samples), expected_dim)}, "
                    f"found {tuple(batch_embedding.shape)}"
                )
            if logits.ndim != 2 or logits.shape[1] != 2:
                raise RuntimeError(
                    f"Expected official two-class logits, found {logits.shape}"
                )
            batch_values = batch_embedding.cpu().numpy().astype(np.float32)
            batch_scores = (
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(np.float32)
            )
            if (
                not np.isfinite(batch_values).all()
                or not np.isfinite(batch_scores).all()
            ):
                raise RuntimeError("Official EquiScore produced non-finite output")
            embeddings.append(batch_values)
            official_scores.append(batch_scores)
            accepted_indices.extend(row_indices)
    finally:
        hook.remove()

    failures = preparation_failures + graph_failures
    failure_path = output.with_suffix(".failures.csv")
    pd.DataFrame(
        failures,
        columns=["complex_id", "stage", "error_type", "error_message"],
    ).to_csv(failure_path, index=False)
    if not embeddings:
        raise RuntimeError(f"No EquiScore embeddings were produced; see {failure_path}")

    accepted = manifest.iloc[accepted_indices].reset_index(drop=True)
    matrix = np.concatenate(embeddings, axis=0)
    scores = np.concatenate(official_scores, axis=0)
    accepted_ifp_counts = np.asarray(cache_ifp_counts, dtype=np.int32)[accepted_indices]
    accepted_ifp_unique_counts = np.asarray(cache_ifp_unique_counts, dtype=np.int32)[
        accepted_indices
    ]
    accepted_minimum_distances = np.asarray(cache_minimum_distances, dtype=np.float32)[
        accepted_indices
    ]
    accepted_cross_edge_counts = np.asarray(cache_cross_edge_counts, dtype=np.int32)[
        accepted_indices
    ]
    np.savez_compressed(
        output,
        complex_ids=accepted["complex_id"].astype(str).to_numpy(dtype="U"),
        ligand_ids=accepted["ligand_id"].astype(str).to_numpy(dtype="U"),
        receptor_ids=accepted["receptor_id"].astype(str).to_numpy(dtype="U"),
        state_arms=accepted["state_arm"].astype(str).to_numpy(dtype="U"),
        embeddings=matrix,
        official_equiscore_probability=scores,
        ifp_interaction_counts=accepted_ifp_counts,
        ifp_unique_atom_pair_counts=accepted_ifp_unique_counts,
        minimum_ligand_pocket_distances=accepted_minimum_distances,
        geometric_cross_edge_counts=accepted_cross_edge_counts,
    )
    metadata = provenance(config, config_path, checkpoint_spec)
    metadata.update(
        {
            "source_manifest": record_path(manifest_path),
            "dataset_id": args.dataset_id,
            "diagnostic_id": diagnostic_id,
            "source_manifest_sha256": sha256_file(manifest_path),
            "source_preparation_sha256": sha256_file(preparation_summary_path),
            "source_complex_manifest": preparation_summary["source_manifest"],
            "source_complex_manifest_sha256": preparation_summary[
                "source_manifest_sha256"
            ],
            "receptor_ensemble_sha256": preparation_summary["receptor_ensemble_sha256"],
            "output": str(output.relative_to(REPO_ROOT)),
            "output_sha256": sha256_file(output),
            "n_requested": int(n_requested),
            "n_embedded": int(matrix.shape[0]),
            "n_failed": len(failures),
            "adapter_source_sha256": adapter_hash,
            "ifp_interaction_count_min": int(accepted_ifp_counts.min()),
            "ifp_interaction_count_max": int(accepted_ifp_counts.max()),
            "ifp_interaction_count_total": int(accepted_ifp_counts.sum()),
            "ifp_zero_interaction_complexes": int((accepted_ifp_counts == 0).sum()),
            "geometric_contact_cutoff_angstrom": float(
                config["encoder"]["geometric_cutoff_angstrom"]
            ),
            "minimum_ligand_pocket_distance_angstrom": float(
                accepted_minimum_distances.min()
            ),
            "maximum_ligand_pocket_distance_angstrom": float(
                accepted_minimum_distances.max()
            ),
            "geometric_cross_edge_count_min": int(accepted_cross_edge_counts.min()),
            "geometric_cross_edge_count_max": int(accepted_cross_edge_counts.max()),
            "geometric_cross_edge_count_total": int(accepted_cross_edge_counts.sum()),
            "zero_geometric_cross_edge_complexes": int(
                (accepted_cross_edge_counts == 0).sum()
            ),
            "ifp_error_policy": config["preprocessing"]["ifp_error_policy"],
            "zero_ifp_policy": config["preprocessing"]["zero_ifp_policy"],
            "device": args.device,
            "embedding_hook": "EquiScore.MLP_layer.forward_pre_hook",
            "compatibility_aliases": compatibility_aliases,
            "official_classifier_probability_is_diagnostic_only": True,
            "graph_cache": record_path(graph_cache) if args.keep_graph_cache else None,
            "runtime_versions": versions,
        }
    )
    atomic_json(output.with_suffix(".provenance.json"), metadata)
    if not args.keep_graph_cache:
        cleanup_graph_cache()
        atexit.unregister(cleanup_graph_cache)
    print(json.dumps(metadata, indent=2))
    if failures and not args.allow_partial:
        raise RuntimeError(
            f"{len(failures)} complexes failed; see {failure_path}. "
            "The partial embedding file is not eligible for complete-ensemble training."
        )


if __name__ == "__main__":
    main()
