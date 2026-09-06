#!/usr/bin/env python3
"""Run one real official EquiScore graph/model forward pass on upstream sample data."""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    adapter_source_sha256,
    atomic_json,
    equiscore_namespace,
    load_config,
    repo_path,
    require_reference_device,
    runtime_versions,
    set_status,
    sha256_file,
    verify_upstream,
)
from extract_embeddings import (
    _install_dgl_compatibility,
    _load_dataset_class,
    _load_ifp_function,
    _load_model,
    _write_official_ifp_cache,
)
from prepare_complexes import _extract_pocket
from rdkit import Chem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint-profile", choices=["leadopt", "screen"])
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    require_reference_device(config, args.device)
    upstream, checkpoint = verify_upstream(config, args.checkpoint_profile)
    compatibility_aliases = _install_dgl_compatibility()
    receptor_path = upstream / "data/sample_data/sample_protein.pdb"
    ligand_path = upstream / "data/sample_data/sample_compounds.sdf"
    supplier = Chem.SDMolSupplier(str(ligand_path), sanitize=True, removeHs=True)
    ligand = next((molecule for molecule in supplier if molecule is not None), None)
    if ligand is None or ligand.GetNumConformers() != 1:
        raise RuntimeError("Official sample SDF has no usable 3D ligand")
    pocket = _extract_pocket(
        receptor_path,
        ligand,
        float(config["preprocessing"]["pocket_cutoff_angstrom"]),
    )
    ligand_hydrogens = sum(atom.GetAtomicNum() == 1 for atom in ligand.GetAtoms())
    pocket_hydrogens = sum(atom.GetAtomicNum() == 1 for atom in pocket.GetAtoms())
    if ligand_hydrogens or pocket_hydrogens:
        raise RuntimeError(
            "Official-style preprocessing must remove explicit hydrogens"
        )

    import torch

    with tempfile.TemporaryDirectory(prefix="safc-equiscore-smoke-") as directory:
        graph_input = Path(directory) / "official_sample.pkl"
        with graph_input.open("wb") as handle:
            pickle.dump((ligand, pocket), handle, protocol=pickle.HIGHEST_PROTOCOL)
        ifp_count, ifp_unique_count = _write_official_ifp_cache(
            graph_input,
            _load_ifp_function(upstream),
            zero_ifp_policy=config["preprocessing"]["zero_ifp_policy"],
        )
        dataset_class = _load_dataset_class(upstream)
        dataset = dataset_class(
            [str(graph_input)],
            equiscore_namespace(config),
            data_dir="",
            debug=False,
        )
        sample = dataset[0]
        if sample is None:
            raise RuntimeError("Official ESDataset rejected its bundled sample complex")
        graph, full_graph, _ = dataset.collate([sample])
        graph_contract = {
            "graph_nodes": int(graph.num_nodes()),
            "graph_edges": int(graph.num_edges()),
            "full_graph_nodes": int(full_graph.num_nodes()),
            "full_graph_edges": int(full_graph.num_edges()),
        }
        graph = graph.to(args.device)
        full_graph = full_graph.to(args.device)
        model = _load_model(config, upstream, checkpoint, args.device)
        captured = {}

        def hook(_module, inputs):
            captured["embedding"] = inputs[0].detach()

        handle = model.MLP_layer.register_forward_pre_hook(hook)
        try:
            with torch.inference_mode():
                logits = model(graph, full_graph)
        finally:
            handle.remove()
        embedding = captured.get("embedding")
        if embedding is None or tuple(embedding.shape) != (1, 128):
            raise RuntimeError(
                f"Official encoder did not produce one 128-D embedding: "
                f"{None if embedding is None else tuple(embedding.shape)}"
            )
        values = embedding.cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Official embedding contains non-finite values")
        probability = float(torch.softmax(logits, dim=1)[0, 1].cpu())
        embedding_contract = {
            "embedding_mean": float(values.mean()),
            "embedding_std": float(values.std()),
            "embedding_l2": float(np.linalg.norm(values)),
            "embedding_prefix": values[0, :8].astype(float).tolist(),
            "embedding_values": values[0].astype(float).tolist(),
        }

    reference = config["smoke_reference"]
    versions = runtime_versions()
    if versions != reference["runtime_versions"]:
        raise RuntimeError(
            "Runtime versions differ from the pinned CPU smoke reference: "
            f"expected={reference['runtime_versions']}, found={versions}"
        )
    exact_contract = {
        "ligand_atoms": ligand.GetNumAtoms(),
        "ligand_explicit_hydrogens": ligand_hydrogens,
        "pocket_atoms": pocket.GetNumAtoms(),
        "pocket_explicit_hydrogens": pocket_hydrogens,
        "ifp_interaction_count": ifp_count,
        "ifp_unique_atom_pair_count": ifp_unique_count,
        **graph_contract,
    }
    for key, observed in exact_contract.items():
        if observed != reference[key]:
            raise RuntimeError(
                f"Official-sample contract mismatch for {key}: "
                f"expected {reference[key]}, found {observed}"
            )
    profile_reference = reference["profiles"][checkpoint["profile"]]
    numeric_contract = {
        "official_probability": probability,
        "embedding_mean": embedding_contract["embedding_mean"],
        "embedding_std": embedding_contract["embedding_std"],
        "embedding_l2": embedding_contract["embedding_l2"],
    }
    numeric_mismatches = {}
    for key, observed in numeric_contract.items():
        if not np.isclose(
            observed,
            profile_reference[key],
            rtol=float(reference["relative_tolerance"]),
            atol=float(reference["absolute_tolerance"]),
        ):
            numeric_mismatches[key] = {
                "expected": profile_reference[key],
                "observed": observed,
            }
    reference_embedding = np.asarray(
        profile_reference["embedding_values"], dtype=np.float32
    )
    if reference_embedding.shape != (int(config["encoder"]["embedding_dimension"]),):
        raise RuntimeError(
            "Configured golden embedding must contain exactly 128 values"
        )
    if not np.allclose(
        embedding_contract["embedding_values"],
        reference_embedding,
        rtol=float(reference["relative_tolerance"]),
        atol=float(reference["absolute_tolerance"]),
    ):
        observed_embedding = np.asarray(
            embedding_contract["embedding_values"], dtype=np.float32
        )
        numeric_mismatches["embedding_values"] = {
            "maximum_absolute_difference": float(
                np.max(np.abs(observed_embedding - reference_embedding))
            ),
            "mismatched_dimensions": int(
                (
                    ~np.isclose(
                        observed_embedding,
                        reference_embedding,
                        rtol=float(reference["relative_tolerance"]),
                        atol=float(reference["absolute_tolerance"]),
                    )
                ).sum()
            ),
        }
    if numeric_mismatches:
        raise RuntimeError(
            "Official-sample numeric contract mismatch: "
            + json.dumps(numeric_mismatches, sort_keys=True)
        )

    output_dir = repo_path(config["runtime"]["result_dir"]) / "smoke"
    output_path = output_dir / f"{checkpoint['profile']}.json"
    result = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "status": "smoke_validated",
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_source_sha256(),
        "upstream_revision": config["upstream"]["revision"],
        "checkpoint_profile": checkpoint["profile"],
        "checkpoint_sha256": checkpoint["sha256"],
        "upstream_sample_receptor_sha256": sha256_file(receptor_path),
        "upstream_sample_ligand_sha256": sha256_file(ligand_path),
        "ligand_atoms": ligand.GetNumAtoms(),
        "ligand_explicit_hydrogens": ligand_hydrogens,
        "pocket_atoms": pocket.GetNumAtoms(),
        "pocket_explicit_hydrogens": pocket_hydrogens,
        "ifp_interaction_count": ifp_count,
        "ifp_unique_atom_pair_count": ifp_unique_count,
        "embedding_shape": [1, 128],
        "embedding_finite": True,
        **graph_contract,
        **embedding_contract,
        "official_probability_diagnostic": probability,
        "compatibility_aliases": compatibility_aliases,
        "device": args.device,
        "runtime_versions": versions,
        "golden_reference_validated": True,
    }
    atomic_json(output_path, result)
    set_status(
        repo_path(config["runtime"]["result_dir"])
        / "status"
        / f"{checkpoint['profile']}.json",
        "smoke_validated",
        result,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
