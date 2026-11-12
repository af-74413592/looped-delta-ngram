"""Measure the existing active-row lookup path; no model or training is loaded.

Timings include Python dispatch and device synchronization, not just kernels.
This synthetic microbenchmark is a companion to full-update profiling, not a
prediction of training throughput. Use --device cuda on the intended GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(operation, *, device, warmup, repeats):
    for _ in range(warmup):
        operation()
    synchronize(device)
    baseline_bytes = None
    if device.type == "cuda":
        baseline_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        operation()
        synchronize(device)
        elapsed.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": statistics.median(elapsed),
        "min_ms": min(elapsed), "max_ms": max(elapsed),
        "samples_ms": elapsed,
        "baseline_allocated_bytes": baseline_bytes,
        "peak_extra_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) - baseline_bytes
            if device.type == "cuda" else None),
    }


def benchmark_case(*, device, owners, rows_per_owner, width, queries,
                   warmup, repeats, seed):
    # Consecutive sorted addresses satisfy the real bank constructor contract.
    # Queries include repeated hits and absent rows; setup is outside timing.
    generator = torch.Generator().manual_seed(seed)
    size = owners * rows_per_owner
    owner_ids = torch.arange(owners).repeat_interleave(rows_per_owner).to(device)
    row_ids = torch.arange(rows_per_owner).repeat(owners).to(device)
    # Draw addresses before values so width comparisons use identical queries.
    query_owners = torch.randint(owners, (queries,), generator=generator).to(device)
    query_rows = torch.randint(rows_per_owner * 2, (queries,), generator=generator).to(device)
    values = torch.randn(size, width, generator=generator).to(device)
    bank = ActiveRowBank(owner_ids, row_ids, values,
                         torch.ones(size, dtype=torch.int64, device=device),
                         torch.zeros_like(values))
    keys = torch.stack((query_owners, query_rows), dim=1)
    bases = torch.zeros(queries, width, device=device)
    hits = query_rows < rows_per_owner
    expected = query_owners * rows_per_owner + query_rows
    positions = bank._positions(keys)
    torch.testing.assert_close(positions, torch.where(hits, expected, -1), rtol=0, atol=0)
    found = bank.lookup(query_owners, query_rows)
    torch.testing.assert_close(found.present, hits, rtol=0, atol=0)
    safe = expected.clamp(max=size - 1)
    wanted = torch.where(hits[:, None], values[safe], torch.zeros_like(bases))
    torch.testing.assert_close(found.delta, wanted, rtol=0, atol=0)
    torch.testing.assert_close(bank.read(query_owners, query_rows, bases), wanted, rtol=0, atol=0)
    del found, positions, wanted, safe
    operations = {
        "positions": lambda: bank._positions(keys),
        "lookup": lambda: bank.lookup(query_owners, query_rows),
        "read": lambda: bank.read(query_owners, query_rows, bases),
    }
    return {
        "owners": owners, "rows_per_owner": rows_per_owner,
        "active_rows": size, "width": width, "queries": queries,
        "query_hits": int(hits.sum()),
        "timings": {name: measure(operation, device=device, warmup=warmup,
                                   repeats=repeats)
                    for name, operation in operations.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--owners", type=positive, default=4)
    parser.add_argument("--rows-per-owner", type=positive, nargs="+", default=[256, 1024])
    parser.add_argument("--widths", type=positive, nargs="+", default=[160, 2560])
    parser.add_argument("--queries", type=positive, default=512)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--repeats", type=positive, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("supported devices are cpu and cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no CPU fallback is substituted")
    if args.out is not None and args.out.exists():
        parser.error("--out must be a new file")
    report = {
        "schema": "qwen38_row_lookup_microbenchmark_v1",
        "torch": torch.__version__, "python": platform.python_version(),
        "device": str(device), "cuda_runtime": torch.version.cuda,
        "device_name": (torch.cuda.get_device_name(device)
                        if device.type == "cuda" else platform.processor()),
        "cpu_threads": torch.get_num_threads(),
        "seed": args.seed, "warmup": args.warmup, "repeats": args.repeats,
        "source_sha256": {relative: hashlib.sha256(
            (Path(__file__).resolve().parents[1] / relative).read_bytes()).hexdigest()
            for relative in ("scripts/benchmark_qwen38_row_lookup.py",
                             "src/looped_delta_ngram/train/qwen38/state.py")},
        "scope": "synthetic lookup wall latency, including synchronization; no full-model throughput",
        "paths": {
            "positions": "concatenate active/query pairs, 2D unique/sort, index mapping",
            "lookup": "positions plus value/count gathers and missing-row handling",
            "read": "query grouping, base validation, lookup and masked delta addition",
        },
    }
    with torch.no_grad():
        report["cases"] = [benchmark_case(device=device, owners=args.owners,
            rows_per_owner=rows, width=width, queries=args.queries,
            warmup=args.warmup, repeats=args.repeats, seed=args.seed)
            for rows in args.rows_per_owner for width in args.widths]
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(content, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        print(args.out)


if __name__ == "__main__":
    main()
