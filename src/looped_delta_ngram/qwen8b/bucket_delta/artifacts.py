"""Local calibration/data identity validation, independent of legacy runtimes.

Legacy calibration envelopes are supported as immutable data formats. No
historical Python module is imported or executed. Large weight digests supplied
by preparation are reused; small metadata files are checked against disk.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import torch

from ...common.text import ENCODING_PREFIX


CAPTURE_GEOMETRY = {"layers": 36, "query_heads": 32, "kv_heads": 8, "attention_terms": 1152}
ATTENTION_PRECISION = {
    "qk_source": "native normalized Q/K and native RoPE, without projection or norm recomputation",
    "qk_matmul_scaling_mask": "native tensor dtypes and native causal mask semantics",
    "softmax_dtype": "torch.float32",
    "probability_dtype_before_sum": "torch.float32; no cast back to the native query dtype",
    "head_and_layer_sum_dtype": "torch.float32",
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
_RUNTIME_METADATA = (*TOKENIZER_FILES, "config.json", "generation_config.json", "model.safetensors.index.json",
                     "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "tokenizer.model",
                     "spiece.model", "sentencepiece.bpe.model")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_hash(baseline):
    """Stable tensor byte envelope shared with the calibration data format."""
    value = baseline.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(json.dumps(["baseline", str(value.dtype), list(value.shape)]).encode("utf-8"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("artifact JSON must contain an object")
    return value


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")


def _formal(config):
    value = config.get("require_8b", True)
    if type(value) is not bool:
        raise ValueError("require_8b must be boolean")
    return value


def _prefix(config, payload, contract, *, formal):
    prefix = payload.get("prefix_ids")
    if not isinstance(prefix, list) or any(type(token) is not int or token < 0 for token in prefix):
        raise ValueError("pool prefix_ids must explicitly list valid token ids")
    if formal and not prefix:
        raise ValueError("formal pool calibration requires a nonempty source prefix")
    if contract is not None:
        if contract.get("prefix_ids") != prefix or contract.get("prefix_ids_sha256") != canonical_hash(prefix):
            raise ValueError("pool prefix identity differs from its contract")
        if contract.get("prefix_text") != config.get("source_prefix", ENCODING_PREFIX):
            raise ValueError("pool source prefix text differs from configuration")
    return prefix


def load_validated_pool(config: dict) -> dict:
    """Load a local weights-only pool payload and verify its numerical contract."""
    formal = _formal(config)
    path = Path(config["pool_calibration"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("pool calibration must contain an object")
    schema = payload.get("schema")
    from ...compat.bucket_checkpoint import accepts_pool_schema, is_toy_pool_schema
    if not accepts_pool_schema(schema):
        raise ValueError("unsupported pool calibration data schema")
    contract = payload.get("contract")
    if formal and not isinstance(contract, dict):
        raise ValueError("formal pool calibration requires a complete contract")
    if not formal and not is_toy_pool_schema(schema) and contract is None:
        raise ValueError("toy pool calibration must explicitly use bucket_delta_pool")
    if contract is not None:
        if not isinstance(contract, dict) or contract.get("schema") != schema:
            raise ValueError("pool payload and contract schema differ")
        if payload.get("contract_sha256") != canonical_hash(contract):
            raise ValueError("pool contract hash differs")
    baseline = payload.get("baseline")
    if (not isinstance(baseline, torch.Tensor) or not baseline.is_floating_point()
            or baseline.ndim != 2 or baseline.shape[0] != baseline.shape[1] or baseline.numel() == 0
            or not bool(torch.isfinite(baseline).all()) or bool((baseline < 0).any())
            or bool(baseline.triu(1).count_nonzero())):
        raise ValueError("pool baseline must be finite, nonnegative, square and causal")
    if formal and baseline.dtype != torch.float32:
        raise ValueError("formal pool baseline must preserve FP32 probabilities")
    if contract is not None and contract.get("baseline_tensor_sha256") != baseline_hash(baseline):
        raise ValueError("pool baseline tensor hash differs")
    prefix = _prefix(config, payload, contract, formal=formal)
    block_length = config.get("write_block_tokens", 128)
    if type(block_length) is not int or not 1 <= block_length <= 128:
        raise ValueError("write_block_tokens must lie in 1..128")
    if len(baseline) < len(prefix) + block_length:
        raise ValueError("pool baseline does not cover prefix plus source block")
    for name in ("kappa_forward_init", "kappa_backward_init"):
        _positive(payload.get(name), name)
        if contract is not None and contract.get(name) != payload[name]:
            raise ValueError("pool kappa differs from its contract")
    if formal:
        if (contract.get("capture") != CAPTURE_GEOMETRY or contract.get("precision_contract") != ATTENTION_PRECISION
                or contract.get("absolute_position_start") != 0
                or contract.get("max_body_tokens") != 128 or payload.get("max_body_tokens") != 128
                or contract.get("full_sequence_tokens") != len(prefix) + 128
                or len(baseline) != len(prefix) + 128):
            raise ValueError("formal pool capture geometry or precision differs")
        model = contract.get("model", {})
        if (config.get("model_dtype", "bfloat16") != "bfloat16"
                or model.get("dtype") != "torch.bfloat16" or model.get("attention_backend") != "sdpa"):
            raise ValueError("formal calibration requires native BF16 QK with SDPA")
        if contract.get("validation_or_test_used") is not False or contract.get("optimizer_steps") != 0:
            raise ValueError("formal pool calibration must be a frozen training-data calibration")
    receipt_path = Path(config["pool_receipt"]) if config.get("pool_receipt") else path.with_suffix(".receipt.json")
    if config.get("pool_receipt") or receipt_path.exists():
        receipt = _json(receipt_path)
        if (receipt.get("status") != "complete" or receipt.get("schema") != schema
                or receipt.get("calibration_sha256") != file_hash(path)
                or receipt.get("contract") != contract
                or receipt.get("contract_sha256") != payload.get("contract_sha256")
                or receipt.get("baseline_tensor_sha256") != baseline_hash(baseline)):
            raise ValueError("pool receipt does not match the payload")
    return payload


def _model_file(root, name):
    if (not isinstance(name, str) or not name or "\\" in name or Path(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("model artifact names must be safe relative paths")
    path = root / name
    if not path.is_file():
        raise ValueError("missing model artifact: " + name)
    return path


def _file_record(record, name):
    if (not isinstance(record, dict) or type(record.get("bytes")) is not int or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
        raise ValueError("invalid model file identity: " + name)
    return {"bytes": record["bytes"], "sha256": record["sha256"]}


def _identity_matches(identity, config, manifest, metadata, weights):
    model = identity.get("model", {})
    if (identity.get("model_manifest_sha256") != file_hash(config["model_manifest"])
            or identity.get("tokenizer_verification_sha256") != file_hash(config["tokenizer_verification"])
            or model.get("repo_id") != manifest.get("repo_id")
            or model.get("revision") != manifest.get("revision")
            or model.get("config_sha256") != metadata.get("config.json")
            or model.get("dtype") != "torch.bfloat16" or model.get("attention_backend") != "sdpa"):
        raise ValueError("calibration model/tokenizer identity differs from the actual model")
    bound_weights = model.get("weight_files")
    if not isinstance(bound_weights, dict) or set(bound_weights) != set(weights):
        raise ValueError("calibration weight-file coverage differs")
    if any(_file_record(bound_weights[name], name) != weights[name] for name in weights):
        raise ValueError("calibration weight identity differs")
    if any(identity.get("tokenizer_files", {}).get(name) != metadata.get(name) for name in TOKENIZER_FILES):
        raise ValueError("calibration tokenizer file identity differs")


def validate_artifacts(config: dict, model_metadata: dict, model_weights: dict) -> None:
    """Bind calibration to the exact local metadata and already-hashed weights."""
    formal = _formal(config)
    payload = load_validated_pool(config)
    if not formal:
        return
    for name in ("model_manifest", "tokenizer_verification", "cap_calibration"):
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError("formal run requires " + name)
    root = Path(config["model_path"])
    if (root / "model.safetensors").exists() and (root / "model.safetensors.index.json").exists():
        raise ValueError("ambiguous single-file and sharded model weights")
    manifest = _json(config["model_manifest"])
    if (manifest.get("repo_id") != "Qwen/Qwen3-8B"
            or re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("revision", ""))) is None
            or manifest.get("tokenizer_status") != "passed"):
        raise ValueError("formal model manifest requires pinned original Qwen3-8B identity")
    records = manifest.get("metadata")
    if not isinstance(records, dict) or not set((*TOKENIZER_FILES, "config.json")).issubset(records):
        raise ValueError("model manifest metadata is incomplete")
    actual_metadata = dict(model_metadata)
    for name, record in records.items():
        expected = _file_record(record, name)
        path = _model_file(root, name)
        actual = file_hash(path)
        if path.stat().st_size != expected["bytes"] or actual != expected["sha256"]:
            raise ValueError("model manifest metadata mismatch: " + name)
        if name in model_metadata and model_metadata[name] != actual:
            raise ValueError("model metadata changed after hashing: " + name)
        actual_metadata[name] = actual
    active_metadata = {name for name in _RUNTIME_METADATA if (root / name).is_file()}
    active_metadata.update(path.relative_to(root).as_posix() for path in (root / "chat_templates").glob("*.jinja"))
    if not active_metadata.issubset(records):
        raise ValueError("runtime tokenizer/model metadata missing from manifest: " + ", ".join(sorted(active_metadata - set(records))))
    weights = {name: _file_record(record, name) for name, record in model_weights.items()}
    expected_weights = manifest.get("weights")
    if not weights or not isinstance(expected_weights, dict) or set(expected_weights) != set(weights):
        raise ValueError("model manifest weight-file coverage differs from loaded weights")
    for name, actual in weights.items():
        if _file_record(expected_weights[name], name) != actual or _model_file(root, name).stat().st_size != actual["bytes"]:
            raise ValueError("model manifest weight identity differs: " + name)
    verified = _json(config["tokenizer_verification"])
    if verified.get("status") != "passed" or verified.get("all_files_identical") is not True:
        raise ValueError("tokenizer byte verification has not passed")
    verification = verified.get("files", {})
    if not isinstance(verification, dict) or not set(TOKENIZER_FILES).issubset(verification):
        raise ValueError("tokenizer byte verification is incomplete")
    for name, row in verification.items():
        actual = actual_metadata.get(name)
        if (actual is None or not isinstance(row, dict) or row.get("equal") is not True
                or row.get("reference_sha256") != actual or row.get("candidate_sha256") != actual):
            raise ValueError("tokenizer verification differs from actual files: " + name)
    _identity_matches(payload["contract"], config, manifest, actual_metadata, weights)
    model_config = _json(root / "config.json")
    expected_geometry = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36,
                         "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    if (any(model_config.get(name) != value for name, value in expected_geometry.items())
            or model_config.get("quantization_config") or model_config.get("use_sliding_window")
            or model_config.get("architectures") != ["Qwen3ForCausalLM"]):
        raise ValueError("actual model geometry differs from calibration")
    cap = _json(config["cap_calibration"])
    body = {name: value for name, value in cap.items() if name != "contract_sha256"}
    if cap.get("status") != "complete" or cap.get("contract_sha256") != canonical_hash(body):
        raise ValueError("cap calibration status or self-hash differs")
    _identity_matches(cap, config, manifest, actual_metadata, weights)
    for name, setting in (("c_max", "cap_max"), ("epsilon", "cap_frequency_scale")):
        _positive(cap.get(name), name)
        if cap[name] != config["memory"].get(setting):
            raise ValueError("cap calibration differs from memory configuration")
    if not math.isclose(cap["epsilon"], 0.01 * cap["c_max"], rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("formal cap calibration requires epsilon = 0.01 * c_max")
    if (cap.get("prefix_ids") != payload["prefix_ids"]
            or cap.get("prefix_ids_sha256") != canonical_hash(payload["prefix_ids"])
            or cap.get("prefix_text") != config.get("source_prefix", ENCODING_PREFIX)
            or cap.get("validation_or_test_used") is not False or cap.get("optimizer_steps") != 0):
        raise ValueError("cap calibration source-prefix or training-data contract differs")
