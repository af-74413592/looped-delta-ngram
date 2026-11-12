"""Reproducible CPU-only synthetic external-prior build/batched-lookup benchmark.

This creates recorded-address fixtures, not tokenizer/model/corpus evidence.
No weights, GPU, full 40M-token corpus, or whole-address Python dict are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looped_delta_ngram.train.qwen38.array_priors import ExternalBlockFrequencyBuilder
from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.priors import PriorContract


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except ImportError:
        return None


def benchmark(out, *, blocks=128, block_tokens=128, head_rows=None,
              chunk_events=262_144, merge_chunk_rows=65_536,
              queries=262_144, query_batch=16_384, seed=17):
    if (any(type(n) is not int or n < 1 for n in
            (blocks, block_tokens, chunk_events, merge_chunk_rows, queries, query_batch))
            or block_tokens > 128):
        raise ValueError("counts/chunks must be positive and block_tokens must lie in 1..128")
    total_tokens = blocks * block_tokens
    head_rows = total_tokens + 1 if head_rows is None else head_rows
    if type(head_rows) is not int or head_rows < block_tokens:
        raise ValueError("head_rows must be at least block_tokens to keep each block's fixture keys distinct")
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to overwrite benchmark evidence")
    specification = {"schema": "qwen38_synthetic_physical_address_stream_v1", "blocks": blocks,
        "block_tokens": block_tokens, "head_rows": head_rows,
        "ids": "sequential source positions modulo head_rows; 16 disjoint native offset regions",
        "model_or_tokenizer_used": False}
    contract = PriorContract(model_sha256=_sha("no model: CPU address fixture"),
        tokenizer_sha256=_sha("no tokenizer: integer fixture"), corpus_sha256=_sha(specification),
        framing_sha256=_sha("no framing"), address_layout_sha256=_sha([head_rows] * 16),
        write_mask_sha256=_sha("every fixture token is source"), block_size=block_tokens,
        tail_policy="include", empty_policy="include", native_capacity=16 * head_rows,
        head_offsets=tuple(head * head_rows for head in range(16)), head_vocab_sizes=(head_rows,) * 16,
        vocab_size=head_rows + 1, padding_token_id=None, alpha=1., beta=1.)
    out.mkdir(parents=True)
    before_rss = _rss()
    tracemalloc.start()
    started = time.perf_counter()
    builder = ExternalBlockFrequencyBuilder(contract, out / "scratch", chunk_events=chunk_events,
                                            merge_chunk_rows=merge_chunk_rows)
    base = torch.zeros((1, block_tokens, 16, 1))
    mask, owner, real = torch.ones((1, block_tokens), dtype=torch.bool), torch.zeros(1, dtype=torch.int64), torch.ones(1, dtype=torch.bool)
    offsets = torch.tensor(contract.head_offsets, dtype=torch.int64)[None, None]
    try:
        for number in range(blocks):
            ids = ((torch.arange(block_tokens, dtype=torch.int64) + number * block_tokens) % head_rows)[None]
            native = ids[..., None] + offsets
            observed = NativeBaseObservation(base, native, native + 1, owner, mask, mask,
                torch.float32, "synthetic-address-benchmark", "no model or tokenizer")
            builder.observe(observed, ids, contract_sha256=contract.sha256, real_lanes=real)
        with builder.finish(out / "artifact") as artifact:
            build_seconds = time.perf_counter() - started
            _, build_peak = tracemalloc.get_traced_memory()
            rss_after_build = _rss()
            tracemalloc.reset_peak()
            rng = np.random.default_rng(seed)
            lookup_started, max_error = time.perf_counter(), 0.0
            for start in range(0, queries, query_batch):
                count = min(query_batch, queries - start)
                banks = rng.integers(0, 2, size=count, dtype=np.int8)
                rows = np.empty(count, dtype=np.int64)
                selected = banks == 0
                rows[selected] = rng.integers(1, contract.native_capacity + 1, size=int(selected.sum()), dtype=np.int64)
                rows[~selected] = rng.integers(0, contract.vocab_size, size=int((~selected).sum()), dtype=np.int64)
                local = np.where(selected, (rows - 1) % head_rows, rows)
                expected_counts = np.where(local < head_rows,
                    total_tokens // head_rows + (local < total_tokens % head_rows), 0)
                expected = (expected_counts + 1.) / (blocks + 2.)
                actual = artifact.priors.lookup_batch(torch.from_numpy(banks), torch.from_numpy(rows))
                error = float(np.max(np.abs(actual.numpy() - expected))) if count else 0.
                max_error = max(max_error, error)
                if actual.dtype != torch.float64 or actual.device.type != "cpu" or error > 1e-14:
                    raise AssertionError("batched lookup differs from the analytic synthetic DF")
            lookup_seconds = time.perf_counter() - lookup_started
            _, lookup_peak = tracemalloc.get_traced_memory()
            manifest = artifact.state_dict()
            expected_addresses = 17 * min(total_tokens, head_rows)
            if artifact.observed_addresses != expected_addresses:
                raise AssertionError("external aggregation differs from synthetic distinct-address count")
            result = {"schema": "qwen38_array_prior_cpu_benchmark_v1", "status": "complete",
                "synthetic_not_real_corpus_measurement": True, "model_loaded": False, "gpu_used": False,
                "specification": specification, "artifact_path": str(artifact.path), "artifact_sha256": artifact.sha256,
                "observed_addresses": artifact.observed_addresses,
                "array_bytes": sum(item["bytes"] for table in manifest["arrays"].values() for item in table.values()),
                "manifest_bytes": (artifact.path / "manifest.json").stat().st_size,
                "build_seconds": build_seconds, "builder": builder.diagnostics,
                "queries": queries, "query_batch": query_batch, "lookup_seconds": lookup_seconds,
                "queries_per_second": queries / lookup_seconds, "analytic_max_absolute_error": max_error,
                "tracemalloc_build_peak_bytes": build_peak, "tracemalloc_lookup_peak_bytes": lookup_peak,
                "rss_before_bytes": before_rss, "rss_after_build_bytes": rss_after_build,
                "rss_after_lookup_bytes": _rss(),
                "memory_measurement_scope": "tracemalloc tracks Python and supported NumPy allocations; RSS includes libraries and touched mmap pages. Filesystem page cache and total virtual mapping are OS-managed, not a constant-RSS guarantee.",
                "complexity": "bounded external chunks, logarithmic run descriptors; merges rewrite sorted runs. Batch lookup O(Q log A) with O(Q) scratch.",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return result
    finally:
        builder.close()
        tracemalloc.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--block-tokens", type=int, default=128)
    parser.add_argument("--head-rows", type=int)
    parser.add_argument("--chunk-events", type=int, default=262_144)
    parser.add_argument("--merge-chunk-rows", type=int, default=65_536)
    parser.add_argument("--queries", type=int, default=262_144)
    parser.add_argument("--query-batch", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    result = benchmark(**vars(args))
    print(json.dumps({key: result[key] for key in ("status", "observed_addresses", "array_bytes",
        "build_seconds", "queries_per_second", "analytic_max_absolute_error", "artifact_path")}))


if __name__ == "__main__":
    main()
