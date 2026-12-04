"""CPU tensor census for Qwen3.8 additions; never loads a model or starts a run.

Analytic byte counts are logical tensor payload, not process RSS or CUDA peak.
--probe checks real CPU tensors and autograd saved storage at source-block size.
No memory bound follows from the weighted budget alone: fractional positive
masks may retain many rows, and a writer window retains its graphs and distinct
snapshot cotangents until its final joint VJP.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parameter_census(native_hidden=256, unigram_hidden=128, *, unigram_direct_bypass=True):
    """Count the current compact-bypass recipe, or an explicitly chosen control."""
    if type(unigram_direct_bypass) is not bool:
        raise ValueError("unigram_direct_bypass must be a boolean")
    feature_dim, head_dim, code_dim, score_hidden = 10240, 32, 64, 128
    result = {}
    for name, hidden, width in (("native", native_hidden, 160), ("unigram", unigram_hidden, 2560)):
        result[name] = {
            "target_input_with_bias": (feature_dim + head_dim + 1) * hidden,
            "target_output_with_bias": (hidden + 1) * width,
            "successor_projection": 2561 * hidden,
            "score_with_bias": (feature_dim + head_dim + 2 * width + 2) * score_hidden + score_hidden + 1,
        }
    result["unigram"]["direct_scalar"] = int(unigram_direct_bypass)
    result["head_embeddings"] = (16 + 1) * head_dim
    # Each gamma-free router has bias_mixed, bias_occurrence and b_null.
    result["readouts"] = 2 * ((feature_dim + head_dim + 2560) * code_dim + 3)
    result["source_pool"] = 2
    result["total"] = sum(sum(value.values()) if isinstance(value, dict) else value for value in result.values())
    result["fp32_parameter_gradient_adam_bytes"] = result["total"] * 4 * 4
    return result


def row_census(width, code_dim=64):
    # Complete persistent tensors: active rows + scores/masks + K=2 retrieval.
    # Reader payload omits base_rows/scores/active address copies. Cotangents
    # omit all constant fields, including the code EMA weight sum.
    return {
        "persistent_tensor_bytes_per_row": 16 * width + 12 * code_dim + 84,
        "reader_payload_bytes_per_row": 12 * width + 12 * code_dim + 48,
        "differentiable_reader_bytes_per_row": 12 * width + 12 * code_dim + 4,
    }


def persistent_row_components(width, code_dim=64):
    return {"mixed_delta_fp32": 4 * width, "base_rows_fp32_including_dense_unigram_zero_base": 4 * width,
        "active_owner_row_count_int64": 24, "score_fp32": 4, "mask_fp32": 4,
        "cached_prior_fp64": 8, "retrieval_owner_row_count_int64": 24,
        "mixed_code_fp32": 4 * code_dim, "code_weight_sum_fp32": 4,
        "two_occurrence_values_fp32": 8 * width, "two_occurrence_codes_fp32": 8 * code_dim,
        "two_occurrence_block_ids_int64": 16}


def expert_code_census(layers=48, units=512, top_k=10, *, rows=1_000_000):
    """Separate frozen-address payload from memory values and search caches.

    This is an analytic storage census, never a CUDA peak-memory claim. The
    main row census above contains learned 64D retrieval codes, not these
    frozen per-layer expert IDs. Posting-list examples are explicitly a
    payload model: cache metadata and its implementation are additional.
    """
    if (any(type(value) is not int or value < 1 for value in (layers, units, top_k))
            or type(rows) is not int or rows < 0 or top_k > units or units > 65_536):
        raise ValueError("expert census requires positive dimensions, uint16 IDs and nonnegative rows")
    entries = layers * top_k
    return {
        "layers": layers, "units": units, "top_k": top_k, "active_rows": rows,
        "entries_per_row": entries,
        "int64_code_bytes_per_row": entries * 8,
        "uint16_code_bytes_per_row": entries * 2,
        "int64_code_bytes": rows * entries * 8,
        "uint16_code_bytes": rows * entries * 2,
        "code_payload_reduction_factor": 4,
        "owner_and_row_int64_bytes": rows * 16,
        "uint16_codes_with_address_bytes": rows * (entries * 2 + 16),
        "posting_payload_examples_not_total_cache_bytes": {
            "one_uint16_group_local_row_number_per_entry_when_each_group_fits_65536": rows * entries * 2,
            "one_int32_row_number_per_code_entry": rows * entries * 4,
            "one_int64_row_number_per_code_entry": rows * entries * 8,
        },
        "excluded": [
            "All mixed/occurrence values and learned routing codes counted separately by row_census.",
            "Inverted-index keys, offsets, allocator/object overhead and any duplicate posting data.",
            "Index rebuild, sorting, event codes and temporary query buffers; measure runtime peaks separately.",
            "Snapshots/checkpoints and simultaneously live old/new states can duplicate the main code payload.",
        ],
    }


def analytic_report(tokens=128, native_rows=100_000, unigram_rows=100_000):
    old = parameter_census(128, 128, unigram_direct_bypass=False)
    compact = parameter_census(unigram_direct_bypass=False)
    wide = parameter_census(256, 2560, unigram_direct_bypass=False)
    current = parameter_census()
    native, unigram = row_census(160), row_census(2560)
    return {
        "schema": "qwen38_scaling_census_v3",
        "readout": "gamma_free_null_v6; all 3.8 width comparisons use the same current readout",
        "units": "bytes are binary bytes; MiB = bytes / 1048576",
        "historical_native128_unigram128": old,
        "main_native256_unigram128_bypass": current,
        "compact_native256_unigram128": compact,
        "wide_control_native256_unigram2560": wide,
        "main_parameter_saving_vs_wide": wide["total"] - current["total"],
        "main_fp32_parameter_gradient_adam_byte_saving_vs_wide": wide["fp32_parameter_gradient_adam_bytes"] - current["fp32_parameter_gradient_adam_bytes"],
        "historical_width_expansion_parameter_increase": wide["total"] - old["total"],
        "row_payloads": {"native": native, "unigram": unigram},
        "persistent_row_components": {"native": persistent_row_components(160), "unigram": persistent_row_components(2560)},
        "frozen_expert_codes_optional": expert_code_census(rows=native_rows + unigram_rows),
        "frozen_expert_codes_million_row_example": expert_code_census(),
        "example_active_rows": {"native": native_rows, "unigram": unigram_rows,
            "persistent_tensor_bytes": native_rows * native["persistent_tensor_bytes_per_row"] + unigram_rows * unigram["persistent_tensor_bytes_per_row"]},
        "source_block": {"tokens": tokens, "native_heads": 16,
            "dense_routing_linear_input_bytes": tokens * 16 * 10272 * 4,
            "factorized_routing_linear_input_bytes": (tokens * 10240 + tokens * 16 * 32) * 4,
            "dense_successor_linear_input_bytes": tokens * 16 * 2561 * 4,
            "factorized_successor_linear_input_bytes": 2 * tokens * 2561 * 4,
            "source_feature_bytes": tokens * 10240 * 4,
            "summed_attention_bytes": tokens * tokens * 4},
        "limits": [
            "FP32 optimizer estimate excludes scalar steps, optimizer workspaces, backbone, and activations.",
            "Row payload excludes allocator overhead, exposure/prior indexes, autograd metadata, and transient copies.",
            "Frozen expert addresses are optional and reported separately; uint16 compresses code payload fourfold, not total table or index memory.",
            "Persistent row payload includes the cached FP64 prior and a dense base_rows tensor, including all-zero unigram base rows.",
            "Sorted pair lookup avoids full-bank sorting; functional union/update/pruning still allocates or copies full table tensors.",
            "Weighted budget B bounds weighted occupancy, not the number of positive-mask rows.",
            "Streaming adjoint releases reader graphs, but retains writer graphs and one dense cotangent per distinct source tensor until final VJP.",
            "Source attention additionally materializes per-layer head logits/probabilities; the summed T*T tensor is not its peak.",
            "Fixed 128-token source blocks bound source attention; query batches still need an explicit token-length bound.",
        ],
    }


def actual_parameter_count(native_hidden=256, unigram_hidden=128, *, unigram_direct_bypass=True):
    """Construct the real writer and gates on meta, allocating no full weights."""
    import torch
    from looped_delta_ngram.train.qwen38.retrieval import V75NullReadout
    from looped_delta_ngram.train.qwen38.source_features import V75SourceFeatures
    from looped_delta_ngram.train.qwen38.successor import SuccessorConfig
    from looped_delta_ngram.train.qwen38.writer import BankWriterConfig, TwoBankWriter
    with torch.device("meta"):
        writer = TwoBankWriter(feature_dim=10240, native_head_dim=32, unigram_head_dim=32, vocab_size=4,
            native=BankWriterConfig(native_hidden, 128, .001, .001, -3., "none"),
            unigram=BankWriterConfig(unigram_hidden, 128, .001, .001, -3., "complete_target"),
            successor=SuccessorConfig("v75_hidden", unigram_direct_bypass=unigram_direct_bypass))
        gates = [V75NullReadout(10272) for _ in range(2)]
    features = V75SourceFeatures(torch.zeros(16, 16), .2, .3,
        calibration_identity_sha256="b" * 64, capture_identity_sha256="a" * 64)
    return sum(parameter.numel() for module in [writer, *gates, features] for parameter in module.parameters())


def actual_row_census(width, *, rows=3, code_dim=64):
    """Measure validated native-shaped objects with independent CPU storages."""
    import torch
    from looped_delta_ngram.train.qwen38.retrieval import RetrievalState
    from looped_delta_ngram.train.qwen38.online import ScoredBank
    from looped_delta_ngram.train.qwen38.state import ActiveRowBank
    owner_ids = torch.zeros(rows, dtype=torch.int64)
    row_ids = torch.arange(1, rows + 1, dtype=torch.int64)
    counts = torch.full((rows,), 2, dtype=torch.int64)
    bank = ActiveRowBank(owner_ids, row_ids, torch.zeros(rows, width, requires_grad=True),
        counts, torch.zeros(rows, width))
    retrieval = RetrievalState("native", owner_ids.clone(), row_ids.clone(), counts.clone(),
        torch.zeros(rows, code_dim, requires_grad=True), torch.ones(rows),
        torch.zeros(rows, 2, width, requires_grad=True), torch.zeros(rows, 2, code_dim, requires_grad=True),
        torch.tensor([0, 1], dtype=torch.int64).repeat(rows, 1))
    scores, masks = torch.zeros(rows, requires_grad=True), torch.ones(rows, requires_grad=True)
    scored = ScoredBank(bank, scores, masks, torch.full((rows,), .01, dtype=torch.float64))
    persistent = [getattr(bank, field.name) for field in fields(bank)]
    persistent += [getattr(scored, field.name) for field in fields(scored) if field.name != "rows"]
    persistent += list(retrieval.reader_payload().values())
    reader = [bank.delta, masks, *retrieval.reader_payload().values()]
    byte_count = lambda tensors: sum(value.numel() * value.element_size() for value in tensors)
    return {"persistent_tensor_bytes_per_row": byte_count(persistent) // rows,
        "reader_payload_bytes_per_row": byte_count(reader) // rows,
        "differentiable_reader_bytes_per_row": byte_count([value for value in reader if value.requires_grad]) // rows}


def _saved_census(function, parameters):
    import torch
    parameter_storages = {value.untyped_storage().data_ptr() for value in parameters}
    saved, unique = [], {}
    def pack(value):
        storage = value.untyped_storage()
        address = storage.data_ptr()
        saved.append({"shape": list(value.shape), "logical_bytes": value.numel() * value.element_size(),
            "parameter_storage": address in parameter_storages})
        if address not in parameter_storages:
            unique[address] = storage.nbytes()
        return value
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        result = function()
    # A real backward verifies the tensors are valid; only the forward's
    # saved inputs belong in this census, not new backward workspaces.
    result.sum().backward()
    return {"saved_tensors": saved, "unique_nonparameter_saved_storage_bytes": sum(unique.values())}


def saved_tensor_probe(tokens=128, *, feature_dim=10240, heads=16, head_dim=32, successor_hidden=256):
    """Run serial CPU backward probes; no model, GPU, or large active tables."""
    import torch
    from looped_delta_ngram.train.qwen38.retrieval import V75NullReadout
    from looped_delta_ngram.train.qwen38.successor import (
        SourceSuccessorObservation, event_successor_features, project_headed_successors,
    )
    if min(tokens, feature_dim, heads, successor_hidden) < 1 or head_dim < 0:
        raise ValueError("probe dimensions must be positive, and head_dim nonnegative")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    result = {}
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(901)
            batch = torch.zeros(tokens * heads, dtype=torch.int64)
            positions = torch.arange(tokens).repeat_interleave(heads)
            for factorized in (False, True):
                gate = V75NullReadout(feature_dim + head_dim, hidden_size=8)
                features = torch.randn(1, tokens, feature_dim, requires_grad=True)
                headed = torch.randn(tokens * heads, head_dim, requires_grad=True)
                run = (lambda: gate.encode_events(features, batch, positions, headed)) if factorized else (
                    lambda: gate.encode(torch.cat((features[batch, positions], headed), -1)))
                result["routing_factorized" if factorized else "routing_dense"] = _saved_census(run, gate.parameters())
            observation = SourceSuccessorObservation(torch.randn(1, tokens, 2560),
                torch.randn(1, tokens, 2560), torch.ones(1, tokens, dtype=torch.bool))
            counts = torch.arange(tokens * heads, dtype=torch.int64) % 2
            for factorized in (False, True):
                projection = torch.nn.Linear(2561, successor_hidden, bias=False)
                run = (lambda: project_headed_successors(observation, projection, batch, positions, counts)) if factorized else (
                    lambda: projection(event_successor_features(observation, batch, positions, counts)))
                result["successor_factorized" if factorized else "successor_dense"] = _saved_census(run, projection.parameters())
    finally:
        torch.set_num_threads(old_threads)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--native-rows", type=int, default=100_000)
    parser.add_argument("--unigram-rows", type=int, default=100_000)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.tokens < 1 or min(args.native_rows, args.unigram_rows) < 0:
        parser.error("tokens must be positive and active-row examples nonnegative")
    report = analytic_report(args.tokens, args.native_rows, args.unigram_rows)
    if args.probe:
        report["cpu_verification"] = {"parameter_count": actual_parameter_count(),
            "native_row_bytes": actual_row_census(160), "unigram_row_bytes": actual_row_census(2560),
            "saved_tensor_probe": saved_tensor_probe(args.tokens)}
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return report


if __name__ == "__main__":
    main()
