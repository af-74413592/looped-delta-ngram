"""Two-pass excess-attention calibration on locked natural TRAIN segments only.

Pass 1 averages S=sum(28 layers x 16 query heads) in FP64 and stores FP32 B.
Pass 2 subtracts that exact saved-precision B, then averages ReLU(S-B) over ALL
body pairs j>t, including zero excess pairs. No validation/test texts, labels,
memory writes, optimizer, or outcome-dependent selection enter calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from looped_delta_ngram.memory.excess_attention import AttentionSumCapture, PRECISION_CONTRACT
from looped_delta_ngram.memory.v4 import TokenNormalizer
from looped_delta_ngram.model import Pilot
from tiny_native_binding_probe import tensor_hash
from train_v4_e01 import ENCODING_PREFIX

SCHEMA = "v4_excess_attention_calibration_v1"
BODY_TOKENS = 128
DEFAULT_SAMPLES = 4096
GEOMETRY = {"layers": 28, "query_heads": 16, "kv_heads": 8, "attention_terms": 448}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def m1_release_tensor_hash(items):
    """Exact memory/m1.py release digest, distinct from runtime tensor_hash.

    Release bundles hash canonical metadata dictionaries, NUL, tensor bytes,
    NUL. Historical runtime receipts hash JSON lists without these separators.
    The two hashes identify the same tensors but are deliberately not compared.
    """
    digest = hashlib.sha256()
    for name, value in sorted(items):
        value = value.detach().cpu().contiguous()
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError("M1 release identity requires finite FP32 tensors")
        metadata = {"name": name, "dtype": str(value.dtype), "shape": list(value.shape)}
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_training_pool(pool_path, manifest_path):
    """Bind only manifest.outputs['pool.npy']; validation artifacts are rejected."""
    pool_path, manifest_path = Path(pool_path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("outputs", {}).get("pool.npy")
    if not expected or pool_path.name == "validation.npy":
        raise ValueError("calibration requires the manifest's natural TRAIN pool.npy")
    digest = sha(pool_path)
    validation = manifest.get("outputs", {}).get("validation.npy", {})
    if digest == validation.get("sha256"):
        raise ValueError("validation text cannot calibrate excess attention")
    if digest != expected["sha256"] or pool_path.stat().st_size != expected["bytes"]:
        raise ValueError("natural training pool bytes differ from its locked manifest")
    pool = np.load(pool_path, mmap_mode="r", allow_pickle=False)
    if pool.ndim != 2 or pool.shape[1] != BODY_TOKENS or pool.dtype != np.int32:
        raise ValueError("expected int32 natural training segments of exactly 128 tokens")
    if len(pool) != manifest["total_segments"] or pool.size != manifest["total_tokens"]:
        raise ValueError("natural training pool dimensions differ from the manifest")
    return pool, {"path": str(pool_path.resolve()), "sha256": digest,
        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": sha(manifest_path),
        "bytes": pool_path.stat().st_size, "segments": len(pool), "tokens": int(pool.size),
        "segment_tokens": BODY_TOKENS, "role": "natural_training_pool",
        "manifest_tokenizer_identity": manifest.get("tokenizer_identity"),
        "validation_or_test_used": False}


def evenly_spaced_indices(pool_size, samples=DEFAULT_SAMPLES):
    if type(samples) is not int or samples < 2 or pool_size < samples:
        raise ValueError("at least two distinct calibration segments and a sufficiently large pool are required")
    result = [index * (pool_size - 1) // (samples - 1) for index in range(samples)]
    if len(set(result)) != samples:
        raise RuntimeError("evenly spaced calibration selection repeated an index")
    return result


@torch.no_grad()
def calibrate_two_pass(sample, indices, *, prefix_length, body_tokens=BODY_TOKENS, progress=None):
    """Small streaming core; sample(index) returns the full detached S matrix."""
    if len(indices) < 2 or len(set(indices)) != len(indices) or prefix_length < 0 or body_tokens < 2:
        raise ValueError("invalid two-pass geometry or repeated sample indices")
    full_length = prefix_length + body_tokens
    accumulator = torch.zeros(full_length, full_length, dtype=torch.float64)
    streams = [hashlib.sha256(), hashlib.sha256()]

    def capture(index, pass_index):
        summed = sample(index).detach()
        if summed.ndim == 3 and summed.shape[0] == 1:
            summed = summed[0]
        if tuple(summed.shape) != (full_length, full_length):
            raise ValueError("captured attention does not include exactly prefix plus body")
        summed = summed.to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(summed).all()) or bool(torch.any(summed < 0)):
            raise ValueError("captured attention sums must be finite and nonnegative")
        if torch.count_nonzero(summed.triu(diagonal=1)):
            raise ValueError("captured attention is not causal")
        streams[pass_index].update(summed.numpy().tobytes())
        return summed

    for offset, index in enumerate(indices, 1):
        accumulator.add_(capture(index, 0).double())
        if progress is not None:
            progress(1, offset, len(indices))
    baseline = (accumulator / len(indices)).float().contiguous()
    total_excess, positive_pairs = 0.0, 0
    pairs_per_segment = body_tokens * (body_tokens - 1) // 2
    for offset, index in enumerate(indices, 1):
        summed = capture(index, 1)
        weights = (summed[prefix_length:, prefix_length:] -
                   baseline[prefix_length:, prefix_length:]).relu().tril(diagonal=-1)
        total_excess += float(weights.double().sum())
        positive_pairs += int(torch.count_nonzero(weights))
        if progress is not None:
            progress(2, offset, len(indices))
    pair_count = len(indices) * pairs_per_segment
    kappa_init = total_excess / pair_count
    if not math.isfinite(kappa_init) or kappa_init <= 0:
        raise ValueError("calibrated mean positive excess is not strictly positive; no kappa floor is applied")
    return baseline, kappa_init, {
        "passes": 2, "samples_per_pass": len(indices), "body_pairs_per_segment": pairs_per_segment,
        "pair_count": pair_count, "positive_pair_count": positive_pairs,
        "positive_pair_fraction": positive_pairs / pair_count,
        "positive_excess_sum_fp64": total_excess,
        "baseline_accumulation": "FP64 arithmetic mean of full S over all selected segments, then cast to FP32",
        "kappa_definition": "sum over all samples and body j>t of ReLU(S_jt - saved_FP32_B_jt) / (samples * body_tokens * (body_tokens-1)/2)",
        "zero_pairs_in_denominator": True, "prefix_and_self_pairs_excluded_from_kappa": True,
        "not_an_average_over_tokens_or_only_positive_pairs": True,
        "pass1_attention_stream_sha256": streams[0].hexdigest(),
        "pass2_attention_stream_sha256": streams[1].hexdigest(),
        "two_pass_attention_bitexact": streams[0].digest() == streams[1].digest(),
    }


def runtime_identity(pilot, model_path):
    """Record local model/tokenizer bytes and the already-validated M1 bundle."""
    import transformers
    model_path = Path(model_path)
    weights = sorted(set(model_path.glob("*.safetensors")) | set(model_path.glob("pytorch_model*.bin")))
    if not weights:
        raise ValueError("model directory has no identifiable local weight files")
    tokenizer_files = {name: sha(model_path / name) for name in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt") if (model_path / name).is_file()}
    if "tokenizer.json" not in tokenizer_files:
        raise ValueError("runtime tokenizer.json is required for calibration identity")
    m1_tensors = pilot.mem.W1.state_dict()
    migrated = dict(m1_tensors)
    heads = migrated["head_embedding.weight"]
    if heads.shape[0] != 2:
        raise ValueError("expected the original two-head M1 writer")
    migrated["head_embedding.weight"] = torch.cat((heads.mean(dim=0, keepdim=True), heads), dim=0)
    m1_hash = m1_release_tensor_hash(m1_tensors.items())
    if m1_hash != pilot.writer_receipt["writer_tensor_sha256"]:
        raise ValueError("loaded M1 writer differs from its verified bundle")
    return {"model": {"declared_model": pilot.writer_receipt["model"],
                       "config_sha256": sha(model_path / "config.json"),
                       "weight_files": {path.name: sha(path) for path in weights},
                       "dtype": str(next(pilot.base.parameters()).dtype),
                       "attention_backend": pilot.base.config._attn_implementation},
        "tokenizer_files": tokenizer_files,
        "normalizer_vocabulary_sha256": TokenNormalizer(pilot.tokenizer).vocabulary_fingerprint(),
        "M1_writer_tensor_sha256": m1_hash,
        "runtime_M1_writer_tensor_sha256": tensor_hash(m1_tensors.items()),
        "initial_migrated_writer_sha256": tensor_hash(migrated.items()),
        "writer_hash_formats": {
            "M1_writer_tensor_sha256": "M1 release canonical metadata dictionary + NUL + tensor bytes + NUL",
            "runtime_M1_writer_tensor_sha256": "runtime JSON metadata list + tensor bytes",
            "initial_migrated_writer_sha256": "runtime JSON metadata list + tensor bytes after three-head migration"},
        "software": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                     "float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}}


def make_payload(baseline, kappa_init, *, prefix_ids, indices, pool_receipt, identity, statistics):
    baseline = baseline.detach().cpu().float().contiguous()
    if tuple(baseline.shape) != (len(prefix_ids) + BODY_TOKENS,) * 2:
        raise ValueError("production calibration must cover the prefix plus exactly 128 body tokens")
    contract = {"schema": SCHEMA, "capture": dict(GEOMETRY), "precision_contract": dict(PRECISION_CONTRACT),
        "operator": "ReLU(sum over all layer/query-head attention minus fixed mean sum); then n_t*kappa shrinkage",
        "prefix_text": ENCODING_PREFIX, "prefix_ids": list(prefix_ids),
        "prefix_ids_sha256": canonical_json(list(prefix_ids)), "absolute_position_start": 0,
        "max_body_tokens": BODY_TOKENS, "full_sequence_tokens": len(prefix_ids) + BODY_TOKENS,
        "attention_denominator": "full causal prefix-plus-body keys including self; no body-only renormalization",
        "memory_state": "empty; no reads or writes", "samples": len(indices),
        "segment_indices": list(indices), "segment_indices_sha256": canonical_json(list(indices)),
        "segment_selection": "i * (pool_segments-1) // (samples-1), i=0..samples-1; distinct endpoints included",
        "pool": pool_receipt, "two_pass": statistics, "kappa_init": kappa_init,
        "baseline_tensor_sha256": tensor_hash([("baseline", baseline)]),
        "optimizer_steps": 0, "validation_or_test_used": False,
        "calibration_source_sha256": sha(Path(__file__)),
        "capture_source_sha256": sha(ROOT / "src/looped_delta_ngram/memory/excess_attention.py"),
        "known_limit": "n_t*kappa depends on remaining block length; noise-level W near n_t*kappa is attenuated about one half",
        **identity}
    return {"schema": SCHEMA, "baseline": baseline.detach().cpu().float().contiguous(),
        "kappa_init": float(kappa_init), "prefix_ids": list(prefix_ids), "max_body_tokens": BODY_TOKENS,
        "contract": contract, "contract_sha256": canonical_json(contract)}


def save_calibration(path, payload, *, extra_receipt=None):
    path = Path(path)
    receipt_path = path.with_suffix(".receipt.json")
    if path.exists() or receipt_path.exists():
        raise FileExistsError("refusing to replace a calibration or its receipt")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    torch.save(payload, temporary)
    temporary.replace(path)
    receipt = {"schema": SCHEMA, "status": "complete", "path": str(path.resolve()),
        "calibration_sha256": sha(path), "contract_sha256": payload["contract_sha256"],
        "baseline_tensor_sha256": payload["contract"]["baseline_tensor_sha256"],
        "kappa_init": payload["kappa_init"], "samples": payload["contract"]["samples"],
        "contract": payload["contract"], **(extra_receipt or {})}
    dump(receipt_path, receipt)
    return receipt


def load_calibration(path):
    """Validate internal hashes and the external file receipt; no model load."""
    path = Path(path)
    receipt = json.loads(path.with_suffix(".receipt.json").read_text(encoding="utf-8"))
    if receipt.get("schema") != SCHEMA or receipt.get("status") != "complete" or receipt.get("calibration_sha256") != sha(path):
        raise ValueError("calibration file does not match its completed receipt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload.get("contract", {})
    if payload.get("schema") != SCHEMA or contract.get("schema") != SCHEMA:
        raise ValueError("unsupported excess-attention calibration schema")
    if canonical_json(contract) != payload.get("contract_sha256") or receipt.get("contract_sha256") != payload["contract_sha256"]:
        raise ValueError("calibration contract hash differs")
    if receipt.get("contract") != contract:
        raise ValueError("calibration receipt and saved contract differ")
    baseline = payload.get("baseline")
    prefix_ids = payload.get("prefix_ids")
    if not isinstance(prefix_ids, list) or prefix_ids != contract.get("prefix_ids") or contract.get("prefix_ids_sha256") != canonical_json(prefix_ids):
        raise ValueError("calibration prefix contract differs")
    expected_shape = (len(prefix_ids) + BODY_TOKENS,) * 2
    if (not isinstance(baseline, torch.Tensor) or baseline.dtype != torch.float32 or
            tuple(baseline.shape) != expected_shape or not bool(torch.isfinite(baseline).all()) or
            bool(torch.any(baseline < 0)) or bool(torch.count_nonzero(baseline.triu(diagonal=1)))):
        raise ValueError("calibration baseline tensor has invalid shape, dtype or values")
    if tensor_hash([("baseline", baseline)]) != contract.get("baseline_tensor_sha256"):
        raise ValueError("calibration baseline tensor hash differs")
    kappa = payload.get("kappa_init")
    if type(kappa) not in (int, float) or not math.isfinite(kappa) or kappa <= 0 or kappa != contract.get("kappa_init"):
        raise ValueError("calibration kappa is invalid or differs from its contract")
    if (payload.get("max_body_tokens") != BODY_TOKENS or contract.get("max_body_tokens") != BODY_TOKENS
            or contract.get("capture") != GEOMETRY or contract.get("prefix_text") != ENCODING_PREFIX
            or contract.get("precision_contract") != PRECISION_CONTRACT
            or contract.get("absolute_position_start") != 0
            or contract.get("full_sequence_tokens") != expected_shape[0]):
        raise ValueError("calibration attention geometry differs")
    indices = contract.get("segment_indices")
    pool = contract.get("pool", {})
    if (indices != evenly_spaced_indices(pool.get("segments", 0), contract.get("samples", 0)) or
            canonical_json(indices) != contract.get("segment_indices_sha256") or
            pool.get("role") != "natural_training_pool" or pool.get("segment_tokens") != BODY_TOKENS
            or pool.get("validation_or_test_used") is not False or contract.get("validation_or_test_used") is not False):
        raise ValueError("calibration training-pool selection contract differs")
    statistics = contract.get("two_pass", {})
    pair_count = len(indices) * BODY_TOKENS * (BODY_TOKENS - 1) // 2
    if (statistics.get("passes") != 2 or statistics.get("samples_per_pass") != len(indices)
            or statistics.get("pair_count") != pair_count or statistics.get("body_pairs_per_segment") != BODY_TOKENS * (BODY_TOKENS - 1) // 2
            or statistics.get("zero_pairs_in_denominator") is not True
            or statistics.get("prefix_and_self_pairs_excluded_from_kappa") is not True
            or statistics.get("positive_excess_sum_fp64", -1) / pair_count != kappa):
        raise ValueError("calibration all-pair kappa averaging contract differs")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--writer-bundle", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parser.parse_args()
    if args.out.suffix != ".pt" or args.out.exists() or args.out.with_suffix(".receipt.json").exists():
        raise ValueError("--out must be a new .pt calibration file")
    started = time.monotonic()
    pool, pool_receipt = validate_training_pool(args.pool, args.pool_manifest)
    indices = evenly_spaced_indices(len(pool), args.samples)
    pilot = Pilot(str(args.model), args.device, "recompose", 17, str(args.writer_bundle),
                  score_mode="cosine", temperature=.2, gate_policy="question_only")
    pilot.requires_grad_(False).eval()
    pilot.no_recall = pilot.no_d2 = pilot.no_d3 = True
    versions = {name: value._version for name, value in pilot.named_parameters()}
    identity = runtime_identity(pilot, args.model)
    prefix = pilot.ids(ENCODING_PREFIX)
    capture = AttentionSumCapture(pilot.base.model)

    @torch.no_grad()
    def sample(index):
        ids = prefix + pool[index].tolist()
        with capture:
            pilot.run_base(pilot.embeddings(ids))
        return capture.sum

    def progress(pass_number, completed, total):
        if completed == 1 or completed % 128 == 0 or completed == total:
            print(json.dumps({"event": "calibration_progress", "pass": pass_number,
                "completed": completed, "total": total, "elapsed_seconds": time.monotonic() - started}), flush=True)

    try:
        baseline, kappa_init, statistics = calibrate_two_pass(sample, indices, prefix_length=len(prefix), progress=progress)
    finally:
        capture.close()
    if versions != {name: value._version for name, value in pilot.named_parameters()}:
        raise RuntimeError("calibration changed frozen model or M1 parameters")
    if any(parameter.grad is not None for parameter in pilot.parameters()):
        raise RuntimeError("calibration populated parameter gradients")
    payload = make_payload(baseline, kappa_init, prefix_ids=prefix, indices=indices,
                           pool_receipt=pool_receipt, identity=identity, statistics=statistics)
    receipt = save_calibration(args.out, payload, extra_receipt={"parameter_versions_unchanged": True,
        "gradients_absent": True, "device": str(pilot.device), "elapsed_seconds": time.monotonic() - started})
    load_calibration(args.out)
    print(json.dumps({key: value for key, value in receipt.items() if key != "contract"}), flush=True)


if __name__ == "__main__":
    main()
