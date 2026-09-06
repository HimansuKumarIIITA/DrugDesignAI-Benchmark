from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

SCRIPT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    ADAPTER_SOURCE_FILES,
    BYTECODE_STATUS,
    STATUS_ORDER,
    adapter_source_sha256,
    load_config,
    record_path,
    require_reference_device,
    set_status,
)


def test_config_isolated_and_threshold_free() -> None:
    config = yaml.safe_load(
        (REPO_ROOT / "config/06_safc/equiscore_tl.yaml").read_text()
    )
    assert config["backend"]["id"] == "equiscore_tl_v1"
    assert config["backend"]["historical_backend_id"] == "engineered_extra_trees_v1"
    assert config["backend"]["score_column"] == "safc_equiscore_tl_score"
    assert config["inputs"]["label_source"] == "retained_binary_label"
    assert config["inputs"]["label_threshold"] is None
    assert config["encoder"]["embedding_dimension"] == 128
    assert config["backend"]["frozen_backbone"] is True
    assert config["preprocessing"]["ifp_error_policy"] == "fail"
    assert config["preprocessing"]["zero_ifp_policy"] == "allow_and_record"
    assert config["smoke_reference"]["runtime_versions"]["prolif"] == "1.0.0"
    assert config["runtime"]["device"] == "cpu"
    assert all(
        len(profile["embedding_values"]) == 128
        for profile in config["smoke_reference"]["profiles"].values()
    )
    evidence = config["upstream"]["checkpoint_environment"]
    assert (
        evidence["repository"] == "https://github.com/TeletcheaLab/CADD-EquiScore.git"
    )
    assert evidence["revision"] == "15a13585cb650c2d0288e4e51fb100a5076b5f8c"
    assert evidence["path"] == "environment.yaml"
    assert evidence["sha256"] == (
        "b2fa97a75f8b82b555e9da2a7d9555a4df7892ffae5d3b15ed89c3694e81a507"
    )
    assert evidence["prolif"] == "1.0.0"
    assert evidence["evidence"] == "exact_checkpoint_sha256_pair"
    assert {
        profile: value["sha256"] for profile, value in evidence["checkpoints"].items()
    } == {
        "leadopt": "c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba",
        "screen": "d4367bb73686b2363e238abb778fab55e2924458ec1ced561072bd82f711695d",
    }
    assert (
        config["transfer_head"]["scaler"] == "minmax_over_training_complexes_fold_only"
    )


def test_extractor_uses_official_graph_path_not_historical_features() -> None:
    source = (SCRIPT_DIR / "extract_embeddings.py").read_text()
    assert "from model.equiscore import EquiScore" in source
    assert "from dataset.dataset import ESDataset" in source
    assert "register_forward_pre_hook" in source
    assert "requires_grad_(False)" in source
    assert "build_complex_graphs" not in source
    assert "aggregated_mean.npz" not in source


def test_runtime_provenance_hides_external_absolute_path(tmp_path: Path) -> None:
    value = record_path(tmp_path / "private" / "poses.csv")
    assert value == "external:poses.csv"
    assert not value.startswith("/")


def test_adapter_fingerprint_covers_every_scientific_stage() -> None:
    assert {
        "aggregate_embeddings.py",
        "build_complex_manifest.py",
        "common.py",
        "extract_embeddings.py",
        "head_model.py",
        "predict_transfer_head.py",
        "prepare_complexes.py",
        "smoke_test_official.py",
        "train_transfer_head.py",
    } <= set(ADAPTER_SOURCE_FILES)
    assert len(adapter_source_sha256()) == 64


def test_generated_bytecode_recognizer_is_narrow() -> None:
    assert BYTECODE_STATUS.fullmatch("?? model/__pycache__/equiscore.cpython-310.pyc")
    assert not BYTECODE_STATUS.fullmatch("?? model/untracked.py")
    assert not BYTECODE_STATUS.fullmatch(" M model/equiscore.py")


def test_upstream_integrity_check_has_no_bytecode_exemption() -> None:
    source = (SCRIPT_DIR / "common.py").read_text()
    assert "if status_lines:" in source
    assert "if not BYTECODE_STATUS.fullmatch" not in source


def test_status_order_is_monotonic() -> None:
    assert STATUS_ORDER == (
        "implementation_only",
        "smoke_validated",
        "cv_recomputed",
        "candidate_scoring_recomputed",
        "paper_result",
    )


def test_status_arguments_cannot_be_overridden(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    set_status(
        path,
        "smoke_validated",
        {"schema_version": 999, "status": "paper_result", "detail": "kept"},
    )
    import json

    value = json.loads(path.read_text())
    assert value["schema_version"] == 1
    assert value["status"] == "smoke_validated"
    assert value["detail"] == "kept"


def test_status_resets_for_changed_config_and_invalidated_models(
    tmp_path: Path,
) -> None:
    import json

    path = tmp_path / "status.json"
    set_status(path, "candidate_scoring_recomputed", {"config_sha256": "old"})
    set_status(path, "smoke_validated", {"config_sha256": "new"})
    assert json.loads(path.read_text())["status"] == "smoke_validated"
    set_status(path, "candidate_scoring_recomputed", {"config_sha256": "new"})
    set_status(
        path,
        "cv_recomputed",
        {"config_sha256": "new"},
        invalidate_downstream=True,
    )
    value = json.loads(path.read_text())
    assert value["status"] == "cv_recomputed"
    assert value["downstream_stale"] is True


def test_unsupported_declarative_config_is_rejected(tmp_path: Path) -> None:
    config_path = REPO_ROOT / "config/06_safc/equiscore_tl.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["aggregation"]["method"] = "median"
    changed = tmp_path / "bad.yaml"
    changed.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="aggregation.method"):
        load_config(changed)


def test_nonreference_device_is_rejected() -> None:
    config, _ = load_config(REPO_ROOT / "config/06_safc/equiscore_tl.yaml")
    assert require_reference_device(config, "cpu") == "cpu"
    with pytest.raises(RuntimeError, match="GPU run requires"):
        require_reference_device(config, "cuda:0")


def test_checkpoint_hashes_are_full_sha256() -> None:
    config = yaml.safe_load(
        (REPO_ROOT / "config/06_safc/equiscore_tl.yaml").read_text()
    )
    hashes = {
        name: value["sha256"]
        for name, value in config["upstream"]["checkpoints"].items()
    }
    assert hashes == {
        "leadopt": "c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba",
        "screen": "d4367bb73686b2363e238abb778fab55e2924458ec1ced561072bd82f711695d",
    }


def test_head_and_topology_contracts_when_scientific_stack_available() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    from head_model import TransferHead, apply_minmax, fit_minmax
    from prepare_complexes import _templated_pose
    from rdkit import Chem
    from rdkit.Chem import AllChem

    values = np.arange(4 * 128, dtype=np.float32).reshape(4, 128)
    minimum, scale = fit_minmax(values[:3])
    transformed = apply_minmax(values, minimum, scale)
    assert transformed.shape == (4, 128)
    assert np.allclose(transformed[0], 0.0)
    assert tuple(TransferHead(128)(torch.from_numpy(transformed)).shape) == (4,)

    template = Chem.MolFromSmiles("CCO")
    coordinate_molecule = Chem.AddHs(template)
    assert AllChem.EmbedMolecule(coordinate_molecule, randomSeed=42) == 0
    output = _templated_pose("CCO", coordinate_molecule, Chem.MolToInchiKey(template))
    assert output.GetNumConformers() == 1
    assert Chem.MolToInchiKey(output) == Chem.MolToInchiKey(template)


def test_complex_level_minmax_commutes_with_conformation_mean() -> None:
    pytest.importorskip("torch")
    from head_model import apply_minmax, fit_fold_minmax

    complexes = np.asarray(
        [[0.0], [100.0], [50.0], [60.0], [10000.0]], dtype=np.float32
    )
    complex_ligands = np.asarray(
        ["train-a", "train-a", "train-b", "train-b", "validation"]
    )
    minimum, scale, mask = fit_fold_minmax(
        complexes,
        complex_ligands,
        np.asarray(["train-a", "train-b"]),
    )
    assert minimum.tolist() == [0.0]
    assert scale.tolist() == [100.0]
    assert mask.tolist() == [True, True, True, True, False]
    grouped = complexes[:4].reshape(2, 2, 1)
    transformed_then_mean = (
        apply_minmax(grouped.reshape(-1, 1), minimum, scale)
        .reshape(2, 2, 1)
        .mean(axis=1)
    )
    mean_then_transformed = apply_minmax(grouped.mean(axis=1), minimum, scale)
    assert np.allclose(transformed_then_mean, mean_then_transformed)


def test_official_ifp_errors_fail_but_empty_interactions_are_recordable(
    tmp_path: Path,
) -> None:
    pytest.importorskip("rdkit")
    import pickle

    from extract_embeddings import _write_official_ifp_cache
    from rdkit import Chem

    path = tmp_path / "complex.pkl"
    ligand = Chem.MolFromSmiles("CC")
    pocket = Chem.MolFromSmiles("O")
    with path.open("wb") as handle:
        pickle.dump((ligand, pocket), handle)

    assert _write_official_ifp_cache(
        path, lambda _ligand, _pocket: ([], []), "allow_and_record"
    ) == (0, 0)
    with path.open("rb") as handle:
        assert len(pickle.load(handle)) == 4

    with pytest.raises(RuntimeError, match="no protein-ligand interactions"):
        _write_official_ifp_cache(path, lambda _ligand, _pocket: ([], []), "fail")

    def broken_ifp(_ligand, _pocket):
        raise ValueError("upstream failure")

    with pytest.raises(ValueError, match="upstream failure"):
        _write_official_ifp_cache(path, broken_ifp, "allow_and_record")


def test_geometric_contact_qc_uses_official_strict_cutoff(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    import pickle

    from extract_embeddings import _geometric_contact_qc
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    ligand = Chem.MolFromSmiles("C")
    pocket = Chem.MolFromSmiles("O")
    ligand_conformer = Chem.Conformer(ligand.GetNumAtoms())
    pocket_conformer = Chem.Conformer(pocket.GetNumAtoms())
    ligand_conformer.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
    pocket_conformer.SetAtomPosition(0, Point3D(5.5, 0.0, 0.0))
    ligand.AddConformer(ligand_conformer)
    pocket.AddConformer(pocket_conformer)
    path = tmp_path / "geometry.pkl"
    with path.open("wb") as handle:
        pickle.dump((ligand, pocket), handle)
    minimum, count = _geometric_contact_qc(path, 5.5)
    assert minimum == pytest.approx(5.5)
    assert count == 0


def test_prepared_cache_is_bound_to_inputs(tmp_path: Path) -> None:
    import hashlib
    import json

    from prepare_complexes import _cache_is_current

    output = tmp_path / "complex.pkl"
    cache = tmp_path / "complex.cache.json"
    output.write_bytes(b"first")
    fingerprint = {"source_pose_sha256": "pose-a", "pocket_cutoff_angstrom": 8.0}
    cache.write_text(
        json.dumps(
            {
                **fingerprint,
                "output_sha256": hashlib.sha256(b"first").hexdigest(),
            }
        )
    )
    assert _cache_is_current(output, cache, fingerprint)
    assert not _cache_is_current(
        output, cache, {**fingerprint, "source_pose_sha256": "pose-b"}
    )
    output.write_bytes(b"tampered")
    assert not _cache_is_current(output, cache, fingerprint)


def test_receptor_coverage_requires_exact_ids_and_paths() -> None:
    pd = pytest.importorskip("pandas")
    from build_complex_manifest import _check_coverage

    expected = {
        ("state-a", "r1"): "receptors/r1.pdb",
        ("state-b", "r2"): "receptors/r2.pdb",
    }
    rows = pd.DataFrame(
        [
            {
                "ligand_id": ligand,
                "complex_id": f"{ligand}-{receptor}",
                "state_arm": state,
                "receptor_id": receptor,
                "receptor_pdb": path,
            }
            for ligand in ["lig-a", "lig-b"]
            for (state, receptor), path in expected.items()
        ]
    )
    _check_coverage(rows, 2, expected)
    rows.loc[0, "receptor_pdb"] = "receptors/wrong.pdb"
    with pytest.raises(ValueError, match="exact selected receptor ensemble"):
        _check_coverage(rows, 2, expected)


def test_manifest_builder_rejects_empty_missing_and_escaping_inputs(
    tmp_path: Path,
) -> None:
    pd = pytest.importorskip("pandas")
    from build_complex_manifest import (
        _assert_relative,
        _require_nonempty,
        _require_same_ligand_ids,
    )

    with pytest.raises(ValueError, match="no rows"):
        _require_nonempty(pd.DataFrame(columns=["id"]), {"id"}, tmp_path / "empty.csv")
    with pytest.raises(ValueError, match="escaping"):
        _assert_relative(pd.DataFrame({"pose": ["../escape.pdbqt"]}), ["pose"])

    docking = pd.DataFrame(
        {
            "inchikey": ["A"],
            "receptor": ["r1"],
            "state_arm": ["s1"],
            "receptor_pdb": ["r1.pdb"],
            "pose_pdbqt": ["A.pdbqt"],
        }
    )
    labels = pd.DataFrame(
        {
            "inchikey": ["A", "B"],
            "smiles_canon": ["C", "N"],
            "label": [0, 1],
        }
    )
    with pytest.raises(ValueError, match="exactly the same ligands"):
        _require_same_ligand_ids(docking, labels)


def test_prepare_path_resolution_cannot_escape_supplied_root(tmp_path: Path) -> None:
    from prepare_complexes import _resolve

    assert _resolve(tmp_path, "nested/input.pdb") == tmp_path / "nested/input.pdb"
    with pytest.raises(ValueError, match="relative"):
        _resolve(tmp_path, "/tmp/input.pdb")
    with pytest.raises(ValueError, match="escapes"):
        _resolve(tmp_path, "../input.pdb")


def test_aggregate_identity_mapping_rejects_swapped_ligands() -> None:
    pd = pytest.importorskip("pandas")
    from aggregate_embeddings import _validate_complex_identity_mapping

    prepared = pd.DataFrame(
        {
            "complex_id": ["c1", "c2"],
            "ligand_id": ["l1", "l2"],
            "receptor_id": ["r1", "r2"],
            "state_arm": ["s1", "s2"],
            "status": ["ready", "ready"],
        }
    )
    observed = prepared.drop(columns="status").copy()
    _validate_complex_identity_mapping(observed, prepared, require_exact=True)
    observed["ligand_id"] = ["l2", "l1"]
    with pytest.raises(ValueError, match="ligand_id mapping"):
        _validate_complex_identity_mapping(observed, prepared, require_exact=True)


def test_model_artifact_paths_cannot_escape_repository() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("torch")
    from predict_transfer_head import _model_artifact_paths, _resolve_record_path

    assert _resolve_record_path("data/model.pt").is_relative_to(REPO_ROOT)
    with pytest.raises(ValueError, match="absolute"):
        _resolve_record_path("/tmp/model.pt")
    with pytest.raises(ValueError, match="escapes"):
        _resolve_record_path("../model.pt")
    duplicated = pd.DataFrame(
        {
            "checkpoint": ["data/model.pt", "data/model.pt"],
            "scaler": ["data/a.npz", "data/b.npz"],
        }
    )
    with pytest.raises(ValueError, match="reuses a checkpoint"):
        _model_artifact_paths(duplicated)


def test_model_member_indices_must_be_integral() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("torch")
    from predict_transfer_head import _normalize_model_member_columns

    valid = pd.DataFrame({"repeat": [0], "fold": [1], "model_seed": [43]})
    normalized = _normalize_model_member_columns(valid)
    assert normalized.iloc[0].to_dict() == {"repeat": 0, "fold": 1, "model_seed": 43}
    fractional = pd.DataFrame({"repeat": [0.25], "fold": [1.25], "model_seed": [43.25]})
    with pytest.raises(ValueError, match="finite integers"):
        _normalize_model_member_columns(fractional)


def test_model_artifacts_publish_as_one_directory(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from train_transfer_head import _publish_staged_directory

    destination = tmp_path / "transfer_head"
    destination.mkdir()
    (destination / "old.txt").write_text("old")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "new.txt").write_text("new")
    _publish_staged_directory(staging, destination)
    assert not staging.exists()
    assert not (destination / "old.txt").exists()
    assert (destination / "new.txt").read_text() == "new"


def test_candidate_aggregate_must_equal_complex_means() -> None:
    pytest.importorskip("torch")
    from predict_transfer_head import _validate_complex_aggregate

    ligand_ids = np.asarray(["a", "b"])
    complex_ids = np.asarray(["a1", "a2", "b1", "b2"])
    complex_ligand_ids = np.asarray(["a", "a", "b", "b"])
    complex_embeddings = np.zeros((4, 128), dtype=np.float32)
    complex_embeddings[2:] = 2.0
    means = np.vstack([np.zeros(128), np.full(128, 2.0)]).astype(np.float32)
    _validate_complex_aggregate(
        ligand_ids,
        means,
        complex_ids,
        complex_ligand_ids,
        complex_embeddings,
        expected_dim=128,
        expected_count=2,
    )
    tampered = means.copy()
    tampered[0, 0] = 1.0
    with pytest.raises(ValueError, match="not the mean"):
        _validate_complex_aggregate(
            ligand_ids,
            tampered,
            complex_ids,
            complex_ligand_ids,
            complex_embeddings,
            expected_dim=128,
            expected_count=2,
        )


def test_actual_braf_scaffold_folds_are_complete_and_leakage_free() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("rdkit")
    from train_transfer_head import _scaffold, scaffold_folds

    labels = pd.read_csv(
        REPO_ROOT
        / "data/06_safc/model_development/labeled_data/"
        / "braf_chembl5145_binary_labels.csv"
    )
    ligand_ids = labels["inchikey"].astype(str).to_numpy()
    smiles = labels["smiles_canon"].astype(str).to_numpy()
    outcomes = labels["label"].to_numpy(dtype=int)
    for seed in range(42, 47):
        folds = scaffold_folds(ligand_ids, smiles, outcomes, 5, seed)
        assert sorted(np.concatenate(folds).tolist()) == list(range(len(labels)))
        validation_scaffolds = []
        for fold in folds:
            assert len(fold) > 0
            assert set(outcomes[fold]) == {0, 1}
            validation_scaffolds.append(
                {_scaffold(smiles[index], ligand_ids[index]) for index in fold}
            )
        for left in range(5):
            for right in range(left + 1, 5):
                assert validation_scaffolds[left].isdisjoint(
                    validation_scaffolds[right]
                )
