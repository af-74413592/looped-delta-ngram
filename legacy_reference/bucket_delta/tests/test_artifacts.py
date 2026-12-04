import copy
import json

import pytest
import torch

from bucket_delta.artifacts import (ATTENTION_PRECISION, CAPTURE_GEOMETRY, TOKENIZER_FILES,
    baseline_hash, canonical_hash, file_hash, load_validated_pool, validate_artifacts)
from bucket_delta.text import ENCODING_PREFIX


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def artifacts(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    geometry = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36,
                "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
                "architectures": ["Qwen3ForCausalLM"], "vocab_size": 64}
    dump(model / "config.json", geometry)
    for name in TOKENIZER_FILES:
        (model / name).write_text("{}" if name.endswith("json") else "#version 0.2\na b\n", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"fixture bytes, never loaded as a real model")
    metadata = {name: file_hash(model / name) for name in (*TOKENIZER_FILES, "config.json")}
    records = {name: {"sha256": sha, "bytes": (model / name).stat().st_size} for name, sha in metadata.items()}
    weights = {"model.safetensors": {"sha256": file_hash(model / "model.safetensors"),
                                   "bytes": (model / "model.safetensors").stat().st_size}}
    manifest = {"repo_id": "Qwen/Qwen3-8B", "revision": "a" * 40, "tokenizer_status": "passed",
                "metadata": records, "weights": weights}
    verified = {"status": "passed", "all_files_identical": True,
                "files": {name: {"equal": True, "reference_sha256": metadata[name],
                                   "candidate_sha256": metadata[name]} for name in TOKENIZER_FILES}}
    manifest_path, verified_path = tmp_path / "manifest.json", tmp_path / "tokenizer_verification.json"
    dump(manifest_path, manifest)
    dump(verified_path, verified)
    identity = {"model_manifest_sha256": file_hash(manifest_path),
                "tokenizer_verification_sha256": file_hash(verified_path),
                "model": {"repo_id": manifest["repo_id"], "revision": manifest["revision"],
                          "config_sha256": metadata["config.json"], "weight_files": weights,
                          "dtype": "torch.bfloat16", "attention_backend": "sdpa"},
                "tokenizer_files": {name: metadata[name] for name in TOKENIZER_FILES}}
    baseline = torch.zeros(130, 130)
    prefix = [10, 11]
    contract = {"schema": "v6_bidirectional_excess_calibration_v1", **copy.deepcopy(identity),
                "capture": dict(CAPTURE_GEOMETRY), "precision_contract": dict(ATTENTION_PRECISION),
                "prefix_text": ENCODING_PREFIX, "prefix_ids": prefix,
                "prefix_ids_sha256": canonical_hash(prefix), "absolute_position_start": 0,
                "max_body_tokens": 128, "full_sequence_tokens": 130,
                "baseline_tensor_sha256": baseline_hash(baseline),
                "kappa_forward_init": .1, "kappa_backward_init": .2,
                "optimizer_steps": 0, "validation_or_test_used": False}
    pool = {"schema": contract["schema"], "baseline": baseline, "contract": contract,
            "contract_sha256": canonical_hash(contract), "prefix_ids": prefix,
            "max_body_tokens": 128, "kappa_forward_init": .1, "kappa_backward_init": .2}
    pool_path = tmp_path / "pool.pt"
    torch.save(pool, pool_path)
    cap = {**copy.deepcopy(identity), "status": "complete", "c_max": 32., "epsilon": .32,
           "prefix_text": ENCODING_PREFIX, "prefix_ids": prefix, "prefix_ids_sha256": canonical_hash(prefix),
           "optimizer_steps": 0, "validation_or_test_used": False}
    cap["contract_sha256"] = canonical_hash(cap)
    cap_path = tmp_path / "cap.json"
    dump(cap_path, cap)
    config = {"require_8b": True, "model_path": str(model), "model_dtype": "bfloat16",
              "model_manifest": str(manifest_path), "tokenizer_verification": str(verified_path),
              "pool_calibration": str(pool_path), "cap_calibration": str(cap_path),
              "memory": {"cap_max": 32., "cap_frequency_scale": .32}}
    return config, metadata, weights, pool, manifest, verified, cap


def save_pool(config, pool, rehash=False):
    if rehash:
        pool["contract_sha256"] = canonical_hash(pool["contract"])
    torch.save(pool, config["pool_calibration"])


def test_complete_formal_binding(artifacts):
    config, metadata, weights, pool, *_ = artifacts
    validate_artifacts(config, metadata, weights)
    actual = load_validated_pool(config)
    assert actual["contract_sha256"] == pool["contract_sha256"]


def test_toy_requires_explicit_schema_and_numerical_validation(tmp_path):
    path = tmp_path / "toy.pt"
    pool = {"schema": "bucket_delta_pool_v1", "baseline": torch.zeros(4, 4),
            "prefix_ids": [], "kappa_forward_init": .1, "kappa_backward_init": .2}
    config = {"require_8b": False, "pool_calibration": str(path), "source_prefix": "", "write_block_tokens": 4}
    torch.save(pool, path)
    validate_artifacts(config, {}, {})
    del pool["schema"]
    torch.save(pool, path)
    with pytest.raises(ValueError, match="schema"):
        load_validated_pool(config)


@pytest.mark.parametrize("name", ["model_manifest", "tokenizer_verification", "cap_calibration"])
def test_formal_inputs_cannot_be_omitted(artifacts, name):
    config, metadata, weights, *_ = artifacts
    del config[name]
    with pytest.raises(ValueError, match="requires"):
        validate_artifacts(config, metadata, weights)


def test_formal_pool_contract_cannot_be_omitted(artifacts):
    config, _, _, pool, *_ = artifacts
    del pool["contract"]
    save_pool(config, pool)
    with pytest.raises(ValueError, match="complete contract"):
        load_validated_pool(config)


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p["baseline"].__setitem__((3, 0), 1.), "tensor hash"),
    (lambda p: p["baseline"].__setitem__((0, 3), 1.), "causal"),
    (lambda p: p.update(kappa_forward_init=float("nan")), "positive"),
    (lambda p: p.update(prefix_ids=[1, 2]), "prefix identity"),
])
def test_pool_payload_tampering(artifacts, mutation, match):
    config, _, _, pool, *_ = artifacts
    mutation(pool)
    save_pool(config, pool)
    with pytest.raises(ValueError, match=match):
        load_validated_pool(config)


def test_self_hash_is_checked(artifacts):
    config, _, _, pool, *_ = artifacts
    pool["contract"]["capture"]["layers"] = 1
    save_pool(config, pool)
    with pytest.raises(ValueError, match="contract hash"):
        load_validated_pool(config)


@pytest.mark.parametrize("mutation", [
    lambda c: c["capture"].update(query_heads=16),
    lambda c: c["precision_contract"].update(qk_matmul_scaling_mask="float32"),
])
def test_rehashed_wrong_capture_rejected(artifacts, mutation):
    config, _, _, pool, *_ = artifacts
    mutation(pool["contract"])
    save_pool(config, pool, rehash=True)
    with pytest.raises(ValueError, match="geometry or precision"):
        load_validated_pool(config)


def test_float32_model_cannot_use_bf16_baseline(artifacts):
    config, *_ = artifacts
    config["model_dtype"] = "float32"
    with pytest.raises(ValueError, match="BF16"):
        load_validated_pool(config)


def test_actual_metadata_change_rejected(artifacts):
    from pathlib import Path
    config, metadata, weights, *_ = artifacts
    (Path(config["model_path"]) / "tokenizer.json").write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_artifacts(config, metadata, weights)


def test_unbound_chat_template_rejected(artifacts):
    from pathlib import Path
    config, metadata, weights, *_ = artifacts
    (Path(config["model_path"]) / "chat_template.jinja").write_text("different prompt", encoding="utf-8")
    with pytest.raises(ValueError, match="missing from manifest"):
        validate_artifacts(config, metadata, weights)


def test_weight_digest_and_coverage_match_loaded_files(artifacts):
    config, metadata, weights, *_ = artifacts
    altered = copy.deepcopy(weights)
    altered["model.safetensors"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="weight identity"):
        validate_artifacts(config, metadata, altered)
    with pytest.raises(ValueError, match="coverage"):
        validate_artifacts(config, metadata, {})


def test_ambiguous_weight_loader_precedence_rejected(artifacts):
    from pathlib import Path
    config, metadata, weights, *_ = artifacts
    dump(Path(config["model_path"]) / "model.safetensors.index.json", {"weight_map": {}})
    with pytest.raises(ValueError, match="ambiguous"):
        validate_artifacts(config, metadata, weights)


def test_tokenizer_receipt_must_match_actual_bytes(artifacts):
    from pathlib import Path
    config, metadata, weights, _, _, verified, _ = artifacts
    verified["files"]["tokenizer.json"]["candidate_sha256"] = "0" * 64
    dump(Path(config["tokenizer_verification"]), verified)
    with pytest.raises(ValueError, match="tokenizer verification differs"):
        validate_artifacts(config, metadata, weights)


def test_rehashed_calibration_cannot_bind_different_model(artifacts):
    config, metadata, weights, pool, *_ = artifacts
    pool["contract"]["model"]["config_sha256"] = "0" * 64
    save_pool(config, pool, rehash=True)
    with pytest.raises(ValueError, match="actual model"):
        validate_artifacts(config, metadata, weights)


def test_rehashed_cap_must_match_memory_settings(artifacts):
    from pathlib import Path
    config, metadata, weights, _, _, _, cap = artifacts
    cap["epsilon"] = .64
    cap["contract_sha256"] = canonical_hash({k: v for k, v in cap.items() if k != "contract_sha256"})
    dump(Path(config["cap_calibration"]), cap)
    with pytest.raises(ValueError, match="memory configuration"):
        validate_artifacts(config, metadata, weights)


def test_formal_cap_ratio_cannot_be_changed_with_matching_config(artifacts):
    from pathlib import Path
    config, metadata, weights, _, _, _, cap = artifacts
    cap["epsilon"] = .01
    config["memory"]["cap_frequency_scale"] = .01
    cap["contract_sha256"] = canonical_hash({k: v for k, v in cap.items() if k != "contract_sha256"})
    dump(Path(config["cap_calibration"]), cap)
    with pytest.raises(ValueError, match="epsilon = 0.01"):
        validate_artifacts(config, metadata, weights)


def test_optional_pool_receipt_is_enforced_if_present(artifacts):
    from pathlib import Path
    config, metadata, weights, pool, *_ = artifacts
    path = Path(config["pool_calibration"])
    receipt = {"schema": pool["schema"], "status": "complete", "calibration_sha256": file_hash(path),
               "contract": pool["contract"], "contract_sha256": pool["contract_sha256"],
               "baseline_tensor_sha256": baseline_hash(pool["baseline"])}
    dump(path.with_suffix(".receipt.json"), receipt)
    validate_artifacts(config, metadata, weights)
    receipt["calibration_sha256"] = "0" * 64
    dump(path.with_suffix(".receipt.json"), receipt)
    with pytest.raises(ValueError, match="receipt"):
        load_validated_pool(config)
