"""CPU metadata scaling evidence; no model load, CUDA use, or training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
import tracemalloc

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looped_delta_ngram.train.qwen38.frequency import ExposureLedger


def measure(blocks: int, per_block: int):
    ledger = ExposureLedger.empty("a" * 64)
    codes = np.zeros(per_block, dtype=np.int8)
    tracemalloc.start()
    started = time.perf_counter()
    for block in range(blocks):
        rows = np.arange(block * per_block, (block + 1) * per_block, dtype=np.int64)
        ledger = ledger.observe_batch(codes, rows, block_index=block)
    update_seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    records = blocks * per_block
    query_codes, query_rows = np.zeros(records, dtype=np.int8), np.arange(records, dtype=np.int64)
    started = time.perf_counter()
    counts = ledger.lookup_counts_batch(query_codes, query_rows)
    query_seconds = time.perf_counter() - started
    if not bool(counts.eq(1).all()):
        raise AssertionError("disjoint source records must have exactly one block exposure")
    started = time.perf_counter()
    snapshot = ledger.tensor_state_dict()
    export_seconds = time.perf_counter() - started
    started = time.perf_counter()
    restored = ExposureLedger.from_tensor_state_dict(snapshot, expected_contract_sha256="a" * 64)
    restore_seconds = time.perf_counter() - started
    if not torch.equal(restored.lookup_counts_batch(query_codes, query_rows), counts):
        raise AssertionError("typed checkpoint changed counts")
    return {"blocks": blocks, "unique_records_per_block": per_block, "distinct_addresses": records,
        "update_seconds": update_seconds, "tracemalloc_update_peak_bytes": peak,
        "one_full_active_cpu_query_seconds": query_seconds,
        "typed_boundary_export_seconds": export_seconds, "typed_boundary_restore_seconds": restore_seconds,
        "typed_count_tensor_bytes": sum(t.numel() * t.element_size() for t in snapshot["counts"].values()),
        "old_full_history_rebuild_records_lower_bound": per_block * blocks * (blocks + 1) // 2,
        "index": ledger.storage_statistics(),
        "hypothetical_cuda_query_transfer_bytes": {"current_ids_gpu_to_cpu": 9 * records,
            "counts_cpu_to_gpu": 8 * records, "historical_runs_transferred": 0},
        "cuda_measured": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--blocks", default="128,256,512,1024")
    parser.add_argument("--records-per-block", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    blocks = [int(value) for value in args.blocks.split(",")]
    if not blocks or any(value < 1 for value in blocks) or args.records_per_block < 1:
        parser.error("block counts and records per block must be positive")
    if args.out.exists():
        parser.error("output already exists")
    torch.set_num_threads(1)
    result = {"schema": "qwen38_exposure_growth_cpu_v1", "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__, "device": "cpu",
        "scope": "independent exposure metadata only; no active-row tensors, autograd history, model, prior mmap or GPU timing",
        "memory_measurement": "tracemalloc during updates; not process RSS or GPU allocation",
        "complexity": {"record_rewrites": "O(total unique block exposures * log blocks)",
            "vector_binary_search_merge_work": "additional logarithmic sorted-run search factor",
            "query": "batch lookup over at most log2(blocks)+1 immutable runs; full active query is not constant work",
            "checkpoint": "one typed compact snapshot at a boundary, no Python count-record list"},
        "measurements": [measure(count, args.records_per_block) for count in blocks]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.out.resolve()), "measurements": len(result["measurements"])}))


if __name__ == "__main__":
    main()
