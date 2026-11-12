"""Frozen Qwen3-8B calibration using exactly the V5 source selections.

This command never downloads a model or constructs a writer. Attention B and
both kappa initial values use the same natural TRAIN pool/indices as V5. The
row cap uses the same 32 source worlds as the original V4 cap receipt.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from calibrate_v4_excess_attention import (
    canonical_json, evenly_spaced_indices, validate_training_pool,
)
from looped_delta_ngram.memory.bidirectional_attention import calibrate_bidirectional_two_pass
from looped_delta_ngram.memory.excess_attention import AttentionSumCapture, PRECISION_CONTRACT
from looped_delta_ngram.memory.v4 import TokenNormalizer
from prepare_v6_model_manifest import TOKENIZER_FILES, file_sha, verify_model_files
from tiny_native_binding_probe import tensor_hash
from v4_e01_data import load_families

POOL_SCHEMA = "v6_bidirectional_excess_calibration_v1"
CAP_SCHEMA = "v6_train_source_cap_calibration_v1"
PREVIOUS_POOL_SCHEMA = "v4_excess_attention_calibration_v1"
BODY_TOKENS = 128
ENCODING_PREFIX = "<|im_start|>user\n"
GEOMETRY = {"layers": 36, "query_heads": 32, "kv_heads": 8, "attention_terms": 1152}
CAP_RULE = "median L2 norm at actual decoder block1 input on training-source body positions; epsilon=0.01*c_max"
POOL_IDENTITY_FIELDS = ("sha256", "manifest_sha256", "bytes", "segments", "tokens",
                        "segment_tokens", "role", "manifest_tokenizer_identity", "validation_or_test_used")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def validate_model_inputs(model, manifest_path, tokenizer_verification_path):
    """Bind already-local official weights and the prior byte-identical tokenizer check."""
    manifest, verified = read_json(manifest_path), read_json(tokenizer_verification_path)
    verify_model_files(model, manifest)
    if (manifest.get("tokenizer_status") != "passed"
            or verified.get("schema") != "v6_tokenizer_byte_identity_v1"
            or verified.get("status") != "passed" or verified.get("all_files_identical") is not True):
        raise ValueError("calibration requires the completed byte-identical tokenizer verification")
    for name in TOKENIZER_FILES:
        row = verified.get("files", {}).get(name, {})
        expected = manifest["metadata"][name]["sha256"]
        if (row.get("equal") is not True or row.get("reference_sha256") != expected
                or row.get("candidate_sha256") != expected):
            raise ValueError("tokenizer verification and official manifest differ: " + name)
    revision = manifest.get("revision", "")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("calibration requires a pinned original model revision")
    return {
        "model_manifest_sha256": file_sha(manifest_path),
        "tokenizer_verification_sha256": file_sha(tokenizer_verification_path),
        "model": {"repo_id": manifest["repo_id"], "revision": revision,
                  "config_sha256": manifest["metadata"]["config.json"]["sha256"],
                  "weight_files": manifest["weights"], "dtype": "torch.bfloat16",
                  "attention_backend": "sdpa"},
        "tokenizer_files": {name: manifest["metadata"][name]["sha256"] for name in TOKENIZER_FILES},
    }


def load_previous_pool_selection(pool_path, manifest_path, previous_receipt_path):
    """Preserve the prior train pool bytes and every selected index, regardless of paths."""
    previous = read_json(previous_receipt_path)
    contract = previous.get("contract", {})
    if (previous.get("schema") != PREVIOUS_POOL_SCHEMA or previous.get("status") != "complete"
            or contract.get("schema") != PREVIOUS_POOL_SCHEMA
            or canonical_json(contract) != previous.get("contract_sha256")):
        raise ValueError("previous pool calibration receipt is incomplete or its contract hash differs")
    pool, receipt = validate_training_pool(pool_path, manifest_path)
    if any(receipt.get(key) != contract.get("pool", {}).get(key) for key in POOL_IDENTITY_FIELDS):
        raise ValueError("calibration must reuse the identical previous natural training pool")
    indices = contract.get("segment_indices")
    samples = contract.get("samples")
    if (type(samples) is not int or samples < 2
            or indices != evenly_spaced_indices(len(pool), samples)
            or canonical_json(indices) != contract.get("segment_indices_sha256")
            or contract.get("max_body_tokens") != BODY_TOKENS
            or contract.get("prefix_text") != ENCODING_PREFIX
            or contract.get("validation_or_test_used") is not False
            or contract.get("optimizer_steps") != 0):
        raise ValueError("previous natural training selection is not the fixed V5 contract")
    return pool, {
        "pool": receipt, "segment_indices": list(indices), "samples": samples,
        "segment_indices_sha256": canonical_json(indices),
        "previous_pool_calibration_receipt_sha256": file_sha(previous_receipt_path),
        "previous_pool_contract_sha256": previous["contract_sha256"],
        "previous_prefix_ids": contract["prefix_ids"],
        "previous_normalizer_vocabulary_sha256": contract.get("normalizer_vocabulary_sha256"),
        "selection_reused_exactly": True,
    }


def select_cap_sources(dataset_path, previous_cap_path):
    previous = read_json(previous_cap_path)
    selected_ids = previous.get("world_ids")
    if (previous.get("status") != "passed" or previous.get("epsilon_fraction") != .01
            or previous.get("rule") != CAP_RULE or not isinstance(selected_ids, list)
            or len(selected_ids) != 32 or len(set(selected_ids)) != 32
            or type(previous.get("body_positions")) is not int or previous["body_positions"] < 1):
        raise ValueError("previous cap receipt must identify the original 32 training worlds and rule")
    if file_sha(dataset_path) != previous.get("dataset_sha256"):
        raise ValueError("cap dataset differs from the original receipt's source bytes")
    # All original train families are available for identity lookup. The
    # receipt's exact IDs, not this loader's default holdout, choose the 32.
    train, _, manifest = load_families(dataset_path, holdout_worlds=0, eval_worlds=0)
    indexed = {family["base"]["world_id"]: family for family in train}
    if any(world_id not in indexed for world_id in selected_ids):
        raise ValueError("a selected cap world is absent from the training source split")
    selected = [indexed[world_id] for world_id in selected_ids]
    if sum(len(family["base"]["ids"]) for family in selected) != previous["body_positions"]:
        raise ValueError("selected cap source token count differs from the original receipt")
    return selected, {
        "dataset_sha256": manifest["dataset_sha256"], "world_ids": list(selected_ids),
        "world_ids_sha256": canonical_json(selected_ids),
        "previous_cap_calibration_sha256": file_sha(previous_cap_path),
        "body_positions": previous["body_positions"], "selection_reused_exactly": True,
        "source_split": "train", "validation_or_test_used": False,
    }


def _require_frozen(pilot):
    if pilot.base.training or any(parameter.requires_grad for parameter in pilot.base.parameters()):
        raise ValueError("calibration requires an eval-mode entirely frozen backbone")
    return {name: value._version for name, value in pilot.base.named_parameters()}


def _assert_unchanged(pilot, versions):
    if versions != {name: value._version for name, value in pilot.base.named_parameters()}:
        raise RuntimeError("calibration changed a frozen backbone parameter version")
    if any(parameter.grad is not None for parameter in pilot.base.parameters()):
        raise RuntimeError("calibration produced backbone gradients")


@torch.no_grad()
def calibrate_cap_sources(pilot, selected, source_identity, identity, *, prefix_ids):
    versions = _require_frozen(pilot)
    norms, empty_hidden_exact = [], False
    for index, family in enumerate(selected):
        body = family["base"]["ids"]
        if pilot.ids(family["base"]["text"]) != body:
            raise ValueError("cap source token IDs differ under the verified tokenizer")
        ids = list(prefix_ids) + body
        entry = {}
        embeddings = pilot.embeddings(ids)
        native, _ = pilot.run_base(embeddings, capture_entry=entry)
        if entry.get("base") is None or tuple(entry["base"].shape) != tuple(embeddings.shape):
            raise RuntimeError("missing actual decoder block1 entry capture")
        norms.append(entry["base"][len(prefix_ids):].float().norm(dim=-1).cpu())
        if index == 0:
            empty, _ = pilot.run_base(embeddings, residual=torch.zeros_like(embeddings))
            empty_hidden_exact = torch.equal(native, empty)
            if not empty_hidden_exact:
                raise RuntimeError("zero memory injection differs from the frozen native forward")
    _assert_unchanged(pilot, versions)
    values = torch.cat(norms)
    if len(values) != source_identity["body_positions"] or not bool(torch.isfinite(values).all()):
        raise ValueError("cap calibration positions or norms are invalid")
    c_max = float(values.median())
    if not math.isfinite(c_max) or c_max <= 0:
        raise ValueError("cap calibration median must be finite and positive")
    receipt = {"schema": CAP_SCHEMA, "status": "complete", **identity, **source_identity,
        "c_max": c_max, "epsilon": .01*c_max, "epsilon_fraction": .01, "rule": CAP_RULE,
        "rule_status": "fixed engineering rule, not a derived global drift bound",
        "prefix_text": ENCODING_PREFIX, "prefix_ids": list(prefix_ids),
        "prefix_ids_sha256": canonical_json(list(prefix_ids)),
        "norm_min": float(values.min()), "norm_max": float(values.max()),
        "empty_hidden_exact": empty_hidden_exact, "base_parameter_versions_unchanged": True,
        "gradients_unchanged": True, "optimizer_steps": 0, "memory_state": "empty; no writes",
        "calibration_source_sha256": file_sha(Path(__file__)),
    }
    receipt["contract_sha256"] = canonical_json(receipt)
    _validate_cap(receipt)
    return receipt


def make_pool_payload(baseline, kappa_forward_init, kappa_backward_init, *,
                      prefix_ids, selection, identity, statistics):
    baseline = baseline.detach().cpu().float().contiguous()
    if list(prefix_ids) != selection["previous_prefix_ids"]:
        raise ValueError("encoding prefix differs from the unchanged V5 tokenizer contract")
    contract = {
        "schema": POOL_SCHEMA, **identity, **selection,
        "capture": dict(GEOMETRY), "precision_contract": dict(PRECISION_CONTRACT),
        "operator": "one ReLU(S-B) strict body lower triangle; column and row pooling with separate n*kappa denominators",
        "prefix_text": ENCODING_PREFIX, "prefix_ids": list(prefix_ids),
        "prefix_ids_sha256": canonical_json(list(prefix_ids)), "absolute_position_start": 0,
        "max_body_tokens": BODY_TOKENS, "full_sequence_tokens": len(prefix_ids)+BODY_TOKENS,
        "attention_denominator": "full causal prefix-plus-body keys including self; no body-only renormalization",
        "segment_selection": "exact V5 receipt indices; no new sampling",
        "memory_state": "empty; no reads or writes", "two_pass": statistics,
        "kappa_forward_init": kappa_forward_init, "kappa_backward_init": kappa_backward_init,
        "baseline_tensor_sha256": tensor_hash([("baseline", baseline)]),
        "optimizer_steps": 0, "validation_or_test_used": False,
        "base_parameter_versions_unchanged": True, "gradients_unchanged": True,
        "calibration_source_sha256": file_sha(Path(__file__)),
        "capture_source_sha256": file_sha(ROOT/"src/looped_delta_ngram/memory/excess_attention.py"),
        "pool_source_sha256": file_sha(ROOT/"src/looped_delta_ngram/memory/bidirectional_attention.py"),
    }
    payload = {"schema": POOL_SCHEMA, "baseline": baseline,
        "kappa_forward_init": float(kappa_forward_init), "kappa_backward_init": float(kappa_backward_init),
        "prefix_ids": list(prefix_ids), "max_body_tokens": BODY_TOKENS,
        "contract": contract, "contract_sha256": canonical_json(contract)}
    _validate_pool_payload(payload)
    return payload


def _validate_identity(contract):
    model = contract.get("model", {})
    if (not _sha256(contract.get("model_manifest_sha256"))
            or not _sha256(contract.get("tokenizer_verification_sha256"))
            or model.get("repo_id") != "Qwen/Qwen3-8B"
            or re.fullmatch(r"[0-9a-f]{40}", model.get("revision", "")) is None
            or model.get("dtype") != "torch.bfloat16" or model.get("attention_backend") != "sdpa"
            or not _sha256(model.get("config_sha256"))):
        raise ValueError("calibration original model identity is incomplete")
    if any(not _sha256(contract.get("tokenizer_files", {}).get(name)) for name in TOKENIZER_FILES):
        raise ValueError("calibration tokenizer file identities are incomplete")


def _validate_pool_payload(payload):
    contract = payload.get("contract", {})
    if (payload.get("schema") != POOL_SCHEMA or contract.get("schema") != POOL_SCHEMA
            or canonical_json(contract) != payload.get("contract_sha256")):
        raise ValueError("calibration pool schema or contract hash differs")
    _validate_identity(contract)
    prefix = payload.get("prefix_ids")
    if (not isinstance(prefix, list) or not prefix or any(type(x) is not int or x < 0 for x in prefix)
            or prefix != contract.get("prefix_ids") or prefix != contract.get("previous_prefix_ids")
            or canonical_json(prefix) != contract.get("prefix_ids_sha256")):
        raise ValueError("calibration prefix contract differs")
    expected = (len(prefix)+BODY_TOKENS,) * 2
    baseline = payload.get("baseline")
    if (not isinstance(baseline, torch.Tensor) or baseline.dtype != torch.float32
            or tuple(baseline.shape) != expected or not bool(torch.isfinite(baseline).all())
            or bool(torch.any(baseline < 0)) or bool(torch.count_nonzero(baseline.triu(diagonal=1)))
            or tensor_hash([("baseline", baseline)]) != contract.get("baseline_tensor_sha256")):
        raise ValueError("calibration baseline tensor or identity is invalid")
    if (payload.get("max_body_tokens") != BODY_TOKENS or contract.get("max_body_tokens") != BODY_TOKENS
            or contract.get("capture") != GEOMETRY or contract.get("precision_contract") != PRECISION_CONTRACT
            or contract.get("prefix_text") != ENCODING_PREFIX or contract.get("absolute_position_start") != 0
            or contract.get("full_sequence_tokens") != expected[0]):
        raise ValueError("calibration geometry or precision contract differs")
    indices, samples, pool = contract.get("segment_indices"), contract.get("samples"), contract.get("pool", {})
    if (type(samples) is not int or samples < 2 or type(pool.get("segments")) is not int
            or samples > pool["segments"] or indices != evenly_spaced_indices(pool["segments"], samples)
            or canonical_json(indices) != contract.get("segment_indices_sha256")
            or not _sha256(contract.get("previous_pool_calibration_receipt_sha256"))
            or not _sha256(contract.get("previous_pool_contract_sha256"))
            or contract.get("selection_reused_exactly") is not True
            or pool.get("role") != "natural_training_pool" or pool.get("segment_tokens") != BODY_TOKENS
            or pool.get("tokens") != pool["segments"]*BODY_TOKENS
            or not _sha256(pool.get("sha256")) or not _sha256(pool.get("manifest_sha256"))
            or pool.get("validation_or_test_used") is not False
            or contract.get("validation_or_test_used") is not False):
        raise ValueError("calibration natural training selection contract differs")
    stats = contract.get("two_pass", {})
    count = samples*BODY_TOKENS*(BODY_TOKENS-1)//2
    if (stats.get("passes") != 2 or stats.get("samples_per_pass") != samples
            or stats.get("body_pairs_per_segment") != BODY_TOKENS*(BODY_TOKENS-1)//2
            or stats.get("pair_count") != count or stats.get("zero_pairs_in_denominator") is not True
            or stats.get("prefix_and_self_pairs_excluded_from_kappa") is not True
            or stats.get("direction_pair_sets_identical") is not True
            or stats.get("learned_parameters_tied") is not False
            or stats.get("two_pass_attention_bitexact") is not True
            or stats.get("pass1_attention_stream_sha256") != stats.get("pass2_attention_stream_sha256")):
        raise ValueError("calibration two-pass averaging or repeatability differs")
    for name in ("kappa_forward_init", "kappa_backward_init"):
        value = payload.get(name)
        if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                or value != contract.get(name) or value != stats.get(name)
                or stats.get("positive_excess_sum_fp64", -1)/count != value):
            raise ValueError("calibration directional kappa differs from the all-pair mean")
    if (contract.get("optimizer_steps") != 0 or contract.get("base_parameter_versions_unchanged") is not True
            or contract.get("gradients_unchanged") is not True):
        raise ValueError("calibration must be frozen and read-only")


def save_pool_calibration(path, payload):
    _validate_pool_payload(payload)
    path = Path(path)
    receipt_path, temporary = path.with_suffix(".receipt.json"), path.with_suffix(path.suffix+".tmp")
    if path.exists() or receipt_path.exists() or temporary.exists():
        raise FileExistsError("refusing to replace a calibration or its receipt")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
    temporary.replace(path)
    receipt = {"schema": POOL_SCHEMA, "status": "complete", "path": str(path.resolve()),
        "calibration_sha256": file_sha(path), "contract": payload["contract"],
        "contract_sha256": payload["contract_sha256"],
        "baseline_tensor_sha256": payload["contract"]["baseline_tensor_sha256"]}
    _write_json_new(receipt_path, receipt)
    return receipt


def load_pool_calibration(path):
    path = Path(path)
    receipt = read_json(path.with_suffix(".receipt.json"))
    if (receipt.get("schema") != POOL_SCHEMA or receipt.get("status") != "complete"
            or receipt.get("calibration_sha256") != file_sha(path)):
        raise ValueError("calibration file does not match its completed receipt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_pool_payload(payload)
    if (receipt.get("contract") != payload["contract"]
            or receipt.get("contract_sha256") != payload["contract_sha256"]
            or receipt.get("baseline_tensor_sha256") != payload["contract"]["baseline_tensor_sha256"]):
        raise ValueError("calibration receipt and payload differ")
    return payload


def _validate_cap(receipt):
    body = {key: value for key, value in receipt.items() if key != "contract_sha256"}
    if (receipt.get("schema") != CAP_SCHEMA or receipt.get("status") != "complete"
            or canonical_json(body) != receipt.get("contract_sha256")):
        raise ValueError("cap calibration schema, status or contract hash differs")
    _validate_identity(receipt)
    cap, epsilon = receipt.get("c_max"), receipt.get("epsilon")
    ids = receipt.get("world_ids")
    if (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0
            or type(epsilon) not in (int, float) or epsilon != .01*cap
            or receipt.get("epsilon_fraction") != .01 or receipt.get("rule") != CAP_RULE
            or not isinstance(ids, list) or len(ids) != 32 or len(set(ids)) != 32
            or receipt.get("world_ids_sha256") != canonical_json(ids)
            or not _sha256(receipt.get("dataset_sha256"))
            or not _sha256(receipt.get("previous_cap_calibration_sha256"))
            or type(receipt.get("body_positions")) is not int or receipt["body_positions"] < 1
            or receipt.get("source_split") != "train" or receipt.get("selection_reused_exactly") is not True
            or receipt.get("validation_or_test_used") is not False):
        raise ValueError("cap calibration must preserve the original training sources and fixed median rule")
    if (receipt.get("prefix_text") != ENCODING_PREFIX
            or not isinstance(receipt.get("prefix_ids"), list) or not receipt["prefix_ids"]
            or receipt.get("prefix_ids_sha256") != canonical_json(receipt["prefix_ids"])
            or receipt.get("optimizer_steps") != 0 or receipt.get("empty_hidden_exact") is not True
            or receipt.get("base_parameter_versions_unchanged") is not True
            or receipt.get("gradients_unchanged") is not True):
        raise ValueError("cap calibration empty-memory or frozen execution check failed")


def save_cap_calibration(path, receipt):
    _validate_cap(receipt)
    _write_json_new(path, receipt)


def load_cap_calibration(path):
    receipt = read_json(path)
    _validate_cap(receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "model-manifest", "tokenizer-verification", "pool", "pool-manifest",
                 "previous-pool-calibration", "cap-dataset", "previous-cap-calibration", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("calibration output directory must be new or empty")
    started = time.monotonic()
    identity = validate_model_inputs(args.model, args.model_manifest, args.tokenizer_verification)
    pool, selection = load_previous_pool_selection(args.pool, args.pool_manifest, args.previous_pool_calibration)
    selected, source_identity = select_cap_sources(args.cap_dataset, args.previous_cap_calibration)
    from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
    pilot = FrozenQwenPilot.from_pretrained(str(args.model), args.device, qa_checkpointing=False)
    versions = _require_frozen(pilot)
    prefix = pilot.ids(ENCODING_PREFIX)
    vocabulary = TokenNormalizer(pilot.tokenizer).vocabulary_fingerprint()
    if (prefix != selection["previous_prefix_ids"]
            or vocabulary != selection["previous_normalizer_vocabulary_sha256"]):
        raise ValueError("runtime tokenizer normalization or prefix differs from V5")
    identity["normalizer_vocabulary_sha256"] = vocabulary
    identity["software"] = {"torch": str(torch.__version__),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
    cap = calibrate_cap_sources(pilot, selected, source_identity, identity, prefix_ids=prefix)
    capture = AttentionSumCapture(pilot.base, expected_layers=36,
                                   expected_query_heads=32, expected_kv_heads=8)
    try:
        @torch.no_grad()
        def sample(index):
            ids = prefix + pool[index].tolist()
            with capture:
                pilot.run_base(pilot.embeddings(ids))
            return capture.sum

        def progress(pass_index, completed, total):
            if completed == 1 or completed % 128 == 0 or completed == total:
                print(json.dumps({"pass": pass_index, "completed": completed, "total": total,
                                  "elapsed_seconds": time.monotonic()-started}), flush=True)

        baseline, kf, kb, statistics = calibrate_bidirectional_two_pass(
            sample, selection["segment_indices"], prefix_length=len(prefix), progress=progress)
    finally:
        capture.close()
    _assert_unchanged(pilot, versions)
    payload = make_pool_payload(baseline, kf, kb, prefix_ids=prefix, selection=selection,
                                identity=identity, statistics=statistics)
    receipt = save_pool_calibration(args.out/"pool_calibration.pt", payload)
    save_cap_calibration(args.out/"cap_calibration.json", cap)
    print(json.dumps({"status": "complete", "pool": receipt["path"],
        "cap": str((args.out/"cap_calibration.json").resolve()), "c_max": cap["c_max"],
        "epsilon": cap["epsilon"], "kappa_forward": kf, "kappa_backward": kb,
        "samples": selection["samples"], "elapsed_seconds": time.monotonic()-started}), flush=True)


if __name__ == "__main__":
    main()
