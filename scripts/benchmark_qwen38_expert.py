"""Measure expert-address work without loading a model or starting training.

The CLI is a synthetic address-only microbenchmark of the production index
update and selection functions. CPU is the default; CUDA requires --device.
It is not a substitute for a full mixed training cycle on the real model.

For that later preflight, BackendForwardProfiler can attach to each newly
constructed backend. It records actual source/query/code-forward calls and
processed tokens while preserving the returned tensors and their graphs:

    with BackendForwardProfiler(cuda_devices=("cuda:0",)) as profile:
        profile.attach(backend)
        with profile.measure("full_mixed_cycle"):
            run_the_registered_cycle()
        receipt = profile.report()

Run the same frozen cycle both with and without expert addressing, and also
time uninstrumented cycles: per-phase CUDA synchronization changes overlap.
No model, data, training configuration or CUDA device is inferred here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def real_model_measurement_contract():
    return {
        "status": "requires_real_model_preflight; not established by the address microbenchmark",
        "comparison": "same frozen mixed cycle, expert addressing disabled versus enabled",
        "required_metadata": [
            "backbone/checkpoint, tokenizer, data-prefix and method identities",
            "GPU model/count, execution topology, dtype and backward mode",
            "warmup cycles, measured cycles, source/query frame lengths and optimizer updates",
            "active rows per owner/head and exact-hit/fallback rates",
        ],
        "required_measurements": [
            "source_memory and expert_source calls, processed tokens and elapsed time",
            "query_memory and expert_query calls, processed tokens and elapsed time",
            "index update/build, lookup, reader backward, writer backward and optimizer time",
            "uninstrumented full-cycle wall time and per-device peak allocated/reserved bytes",
        ],
        "cost_equation": "T_on = T_off + F_code_source + F_code_query + index/lookup/other changes",
        "limitations": [
            "The separate code forward has no backward and stops before the vocabulary head.",
            "Query training already includes backward; doubling forward count does not prove doubling total training time.",
            "The current provider processes the complete causal prefix without a KV cache.",
            "The current qwen38 backend has no free-generation/cache integration to benchmark.",
        ],
    }


class BackendForwardProfiler:
    """Scoped instance wrappers for an explicit backend, not global patches.

    Only integer counters and elapsed seconds are retained, never outputs or
    autograd graphs. CUDA devices must be declared, including every device in
    a sharded runtime. Timings include synchronization and wrapper overhead;
    enclosing intervals must not be added to their child intervals.
    """

    def __init__(self, *, cuda_devices=()):
        import torch
        self.cuda_devices = tuple(torch.device(device) for device in cuda_devices)
        if (any(device.type != "cuda" or device.index is None for device in self.cuda_devices)
                or len(set(self.cuda_devices)) != len(self.cuda_devices)):
            raise ValueError("declare distinct indexed CUDA devices, or none for CPU")
        self._active, self._used, self._records, self._patches, self._backends = False, False, {}, [], set()
        self._cuda_baselines = {}
        self._final_peak = None

    def _sync(self):
        import torch
        for device in self.cuda_devices:
            torch.cuda.synchronize(device)

    def __enter__(self):
        import torch
        if self._used:
            raise RuntimeError("use a fresh profiler for each measurement scope")
        self._active = self._used = True
        try:
            self._sync()
            for device in self.cuda_devices:
                self._cuda_baselines[str(device)] = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
        except BaseException:
            self._active = False
            raise
        return self

    @contextmanager
    def measure(self, label, *, frame=None, expected_exceptions=()):
        if not self._active or not isinstance(label, str) or not label:
            raise RuntimeError("measurement requires an active profiler and a label")
        self._sync()
        start = time.perf_counter()
        failed = expected_exit = False
        try:
            yield
        except BaseException as error:
            expected_exit = isinstance(error, expected_exceptions)
            failed = not expected_exit
            raise
        finally:
            self._sync()
            elapsed = time.perf_counter() - start
            entry = self._records.setdefault(label, {
                "calls": 0, "failed_calls": 0, "expected_control_exits": 0,
                "processed_tokens": 0, "elapsed_seconds": 0.,
            })
            entry["calls"] += 1
            entry["failed_calls"] += int(failed)
            entry["expected_control_exits"] += int(expected_exit)
            entry["processed_tokens"] += 0 if frame is None else frame.input_ids.numel()
            entry["elapsed_seconds"] += elapsed

    def attach(self, backend):
        import torch
        from looped_delta_ngram.train.qwen38.native_bridge import _HeadReached
        if not self._active:
            raise RuntimeError("attach requires an active profiler")
        if id(backend) in self._backends:
            return backend
        if getattr(backend, "device", None) is not None:
            device = torch.device(backend.device)
            if device.type == "cuda" and device not in self.cuda_devices:
                raise ValueError("the backend CUDA device must be declared for synchronized timing")
        names = ("_expert_codes", "source_forward", "query_forward")
        if any(not callable(getattr(backend, name, None)) for name in names):
            raise TypeError("backend must expose native source/query/code-forward callbacks")
        for name in names:
            original = getattr(backend, name)
            present = name in backend.__dict__
            previous = backend.__dict__.get(name)

            @wraps(original)
            def wrapped(frame, *args, _name=name, _original=original, **kwargs):
                if _name == "_expert_codes":
                    if backend.expert_provider is None:
                        return _original(frame, *args, **kwargs)
                    label = "expert_source" if frame.labels is None else "expert_query"
                else:
                    label = "source_memory" if _name == "source_forward" else "query_memory"
                expected = (_HeadReached,) if _name == "source_forward" else ()
                with self.measure(label, frame=frame, expected_exceptions=expected):
                    return _original(frame, *args, **kwargs)

            setattr(backend, name, wrapped)
            self._patches.append((backend, name, wrapped, present, previous))
        self._backends.add(id(backend))
        return backend

    def _memory_report(self):
        import torch
        peak = {}
        for device in self.cuda_devices:
            peak[str(device)] = {
                "allocated_at_entry": self._cuda_baselines[str(device)],
                "peak_allocated": torch.cuda.max_memory_allocated(device),
                "peak_reserved": torch.cuda.max_memory_reserved(device),
            }
        return peak

    def report(self):
        return {
            "schema": "qwen38_expert_forward_profile_v1",
            "timing": "wall clock with explicit CUDA synchronization; nested intervals overlap",
            "phases": {name: dict(value) for name, value in sorted(self._records.items())},
            "cuda_memory_bytes": self._memory_report() if self._final_peak is None else self._final_peak,
            "real_model_measurement_contract": real_model_measurement_contract(),
        }

    def __exit__(self, exc_type, exc, traceback):
        displaced = []
        for backend, name, wrapped, present, previous in reversed(self._patches):
            if backend.__dict__.get(name) is not wrapped:
                displaced.append(name)
            elif present:
                setattr(backend, name, previous)
            else:
                delattr(backend, name)
        self._patches.clear()
        self._backends.clear()
        self._active = False
        self._final_peak = self._memory_report()
        if displaced and exc is None:
            raise RuntimeError("profiled callbacks were replaced: " + ", ".join(displaced))
        return False


def address_microbenchmark(*, rows=1_000, queries=16, layers=48, units=512, top_k=10,
                          repeats=3, warmup=1, device="cpu", seed=17, pattern="uniform"):
    """Benchmark production address alignment and exact-first selection only."""
    import torch
    from looped_delta_ngram.train.qwen38.expert_code import (
        ExpertBankIndex, ExpertCodeConfig, ExpertCodeIndex, select_expert_rows,
    )
    from looped_delta_ngram.train.qwen38.expert_lookup import expert_search_census
    from looped_delta_ngram.train.qwen38.state import ActiveRowBank
    if (any(type(value) is not int or value < 1 for value in (rows, queries, repeats))
            or type(warmup) is not int or warmup < 0 or type(seed) is not int or seed < 0):
        raise ValueError("rows/queries/repeats must be positive; warmup/seed must be nonnegative")
    if pattern not in ("uniform", "identical"):
        raise ValueError("code pattern must be uniform or identical")
    cfg = ExpertCodeConfig(layers, units, top_k, 1, "a" * 64, "b" * 64, "c" * 64)
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("microbenchmark supports explicit CPU or CUDA devices")
    if target.type == "cuda" and target.index is None:
        raise ValueError("CUDA benchmark requires an indexed device such as cuda:0")
    sync = (lambda: torch.cuda.synchronize(target)) if target.type == "cuda" else (lambda: None)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # One owner, one native head; random codes stress postings without model work.
    # Generate in bounded chunks rather than allocating rows*layers*units logits.
    if pattern == "identical":
        codes = torch.arange(top_k, dtype=torch.int64).repeat(rows, layers, 1).to(target)
    else:
        chunks = []
        for count in range(0, rows, 256):
            scores = torch.rand(min(256, rows-count), layers, units, generator=generator)
            chunks.append(scores.topk(top_k, dim=-1).indices.sort(-1).values)
        codes = torch.cat(chunks).to(target)
        del chunks, scores
    owners = torch.zeros(rows, dtype=torch.int64, device=target)
    row_ids = torch.arange(1, rows+1, dtype=torch.int64, device=target)
    native = ActiveRowBank(owners, row_ids, torch.zeros(rows, 1, device=target),
        torch.ones(rows, dtype=torch.int64, device=target), torch.zeros(rows, 1, device=target))
    unigram = ActiveRowBank.empty(1, target)
    view = SimpleNamespace(native_rows=native, unigram_rows=unigram)
    bank = ExpertBankIndex(owners.clone(), row_ids.clone(), codes)
    index = ExpertCodeIndex(cfg, bank, ExpertBankIndex.empty(cfg, device=target))
    codes = index.native.codes
    del bank  # Do not retain the uncompressed constructor input during timing.
    head_width = rows+queries+1
    layout = SimpleNamespace(head_offsets=tuple(head_width*i for i in range(16)),
                             head_vocab_sizes=(head_width,)*16)
    q_rows = torch.arange(rows+1, rows+queries+1, dtype=torch.int64, device=target)
    q_owners = torch.zeros_like(q_rows)
    # Queries reuse planted complete codes, providing an exact expected optimum.
    # Keep query arithmetic in int64; only the main bank must be compact.
    def gather_codes(positions):
        if codes.dtype == torch.uint16:
            return codes.view(torch.int16)[positions].view(torch.uint16).to(torch.int64)
        return codes[positions].to(torch.int64)
    q_codes = gather_codes(torch.arange(queries, device=target) % rows)

    def lookup(current=index):
        return select_expert_rows(current, "native", view, q_owners, q_rows, q_codes, layout=layout)

    def timed(function):
        sync()
        start = time.perf_counter()
        result = function()
        sync()
        return result, time.perf_counter()-start

    baseline_allocated = None
    if target.type == "cuda":
        sync()
        baseline_allocated = torch.cuda.memory_allocated(target)
        torch.cuda.reset_peak_memory_stats(target)
    (selected, fallback), cold_seconds = timed(lookup)
    assert bool(fallback.all())
    chosen_codes = gather_codes(selected-1)
    assert torch.equal(chosen_codes, q_codes), "lookup failed planted exact-overlap queries"
    for _ in range(warmup):
        lookup()
    lookup_times = [timed(lookup)[1] for _ in range(repeats)]
    search_memory = expert_search_census(index.native)
    # Updating one row still exercises the production immutable alignment path.
    changed = ((q_codes[:1] + 1) % units).sort(-1).values
    def align():
        return index.native.align(native, owners[:1], row_ids[:1], changed, cfg)
    updated, update_seconds = timed(align)
    changed_index = replace(index, native=updated)
    _, after_update_seconds = timed(lambda: lookup(changed_index))
    memory = {
        "main_code_dtype": str(codes.dtype),
        "main_code_bytes": codes.numel()*codes.element_size(),
        "index_owner_row_bytes": sum(value.numel()*value.element_size() for value in
            (index.native.owner_ids, index.native.row_ids)),
        "derived_search_index": search_memory,
        "derived_search_index_after_update": expert_search_census(changed_index.native),
        "cuda_allocated_at_measurement_start": baseline_allocated,
        "cuda_peak_allocated": None if target.type == "cpu" else torch.cuda.max_memory_allocated(target),
        "cuda_peak_reserved": None if target.type == "cpu" else torch.cuda.max_memory_reserved(target),
        "cpu_process_peak": None,
        "limits": "code bytes and derived index payload are separate; CUDA peak includes the fixture and simultaneous old/new codes and caches after alignment; CPU process peak is not measured",
    }
    return {
        "schema": "qwen38_expert_address_microbenchmark_v1",
        "scope": "synthetic production address lookup/update only; no model forward or training",
        "device": str(target), "torch_version": torch.__version__, "seed": seed,
        "cpu_threads": torch.get_num_threads(), "pattern": pattern,
        "rows": rows, "queries": queries, "layers": layers, "units": units, "top_k": top_k,
        "owners": 1, "native_heads_used": 1, "warmup": warmup, "repeats": repeats,
        "cold_lookup_seconds_including_lazy_build": cold_seconds,
        "warm_lookup_seconds": lookup_times,
        "warm_lookup_median_seconds": statistics.median(lookup_times),
        "single_row_alignment_seconds": update_seconds,
        "lookup_after_update_seconds_including_rebuild": after_update_seconds,
        "memory": memory, "planted_query_check": "all selected codes match the planted full-overlap query",
        "real_model_measurement_contract": real_model_measurement_contract(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pattern", choices=("uniform", "identical"), default="uniform")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    import torch
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.cpu_threads)
        report = address_microbenchmark(**{key: value for key, value in vars(args).items()
                                           if key not in ("output", "cpu_threads")})
    finally:
        torch.set_num_threads(previous_threads)
    payload = json.dumps(report, indent=2, sort_keys=True)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return report


if __name__ == "__main__":
    main()
