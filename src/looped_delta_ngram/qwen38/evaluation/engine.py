"""Batched, read-only Qwen3.8 decoding with one frozen two-bank snapshot at a time.

The vLLM import is deferred until the prepared fork, process environment and
initial binding are verified. Use one engine per process and activate a new
snapshot only between synchronous calls to generate().
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import sys
from threading import Lock
import time

from ..mean_slot import vllm_fork, vllm_ple
from ..mean_slot.vllm_snapshot import _file_sha256, load_vllm_snapshot
from .compat.vllm import WORKER_ENV, check_runner

_WORKER = "looped_delta_ngram.qwen38.mean_slot.vllm_worker.MeanSlotVLLMWorkerExtension"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _verify_fork(fork):
    package = fork / "vllm"
    path = fork / "fork_manifest.json"
    checked = vllm_fork.verify_vllm_fork(path, package / "__init__.py")
    manifest = json.loads(path.read_bytes())
    # Include the unpatched n-gram implementation, scheduler and native extensions.
    inventory = vllm_fork._source_inventory(package)
    _require(inventory.keys() == manifest["files"].keys(), "vLLM fork inventory differs")
    for name, size in inventory.items():
        item = manifest["files"][name]
        _require(size == item["bytes"] and _file_sha256(package / name) == item["sha256"],
                 f"changed vLLM fork file: {name}")
    return checked


@contextmanager
def _environment(fork, binding):
    _require("vllm" not in sys.modules, "start the snapshot engine before importing vLLM")
    root = Path(vllm_ple.__file__).resolve().parents[3]
    search = [str(fork), str(root)]
    env = {
        **WORKER_ENV,
        vllm_ple.BINDING_ENV: binding["binding_path"],
        vllm_ple.BINDING_SHA_ENV: binding["binding_sha256"],
        "PYTHONPATH": os.pathsep.join(search + ([os.environ["PYTHONPATH"]] if os.getenv("PYTHONPATH") else [])),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    old = {name: os.getenv(name) for name in env}
    try:
        sys.path[:0] = search
        os.environ.update(env)
        yield
    finally:
        for path in search:
            if path in sys.path:
                sys.path.remove(path)
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _load_vllm(fork, checked):
    module = importlib.import_module("vllm")
    _require(vllm_fork.verify_vllm_fork(fork / "fork_manifest.json", module.__file__) == checked,
             "vLLM fork changed during import")
    return module.LLM, module.SamplingParams


def _engine_options(model, tp, max_length, batch_size, gpu_memory_utilization, *, live=False):
    """Mirror the validated online (one source at a time) and fixed-snapshot configurations."""
    return dict(
        model=str(model), tensor_parallel_size=tp, pipeline_parallel_size=1, data_parallel_size=1,
        dtype="bfloat16", quantization=None, language_model_only=True, generation_config="vllm",
        max_model_len=max_length, max_num_seqs=batch_size, max_num_batched_tokens=max(max_length, batch_size),
        seed=17, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True,
        attention_config={"indexer_kv_dtype": "bf16"}, moe_backend="triton",
        engram_config={"cpu_offload": True}, worker_extension_cls=_WORKER,
        enable_prefix_caching=False, enable_chunked_prefill=live, mamba_cache_mode="none",
        speculative_config=None)


def _check_config(config, tp, max_length, batch_size, *, live=False):
    check_runner(config)
    parallel, cache = config.parallel_config, config.cache_config
    model, schedule = config.model_config, config.scheduler_config
    _require((parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size)
             == (tp, 1, 1), "wrong vLLM worker topology")
    _require(cache.enable_prefix_caching is False and cache.mamba_cache_mode == "none"
             and schedule.enable_chunked_prefill is live and config.speculative_config is None,
             "unsafe prefix cache or scheduler configuration")
    _require(model.enforce_eager and model.max_model_len == max_length and schedule.max_num_seqs == batch_size
             and str(model.dtype) == "torch.bfloat16" and model.quantization is None
             and config.engram_config.cpu_offload, "unexpected vLLM precision, capacity or PLE configuration")


def _token_ids(ids, vocab_size):
    return all(type(t) is int and 0 <= t < vocab_size for t in ids)


def _completion(request, prompt, tokenizer, vocab_size, budget, stop_ids, stop_strings):
    _require(request.finished and list(request.prompt_token_ids) == prompt and len(request.outputs) == 1,
             "incomplete or reordered vLLM response")
    output = request.outputs[0]
    ids = list(output.token_ids)
    _require(0 < len(ids) <= budget and _token_ids(ids, vocab_size), "invalid generated tokens")
    reason = output.stop_reason
    eos = marker = None
    if output.finish_reason == "length":
        _require(len(ids) == budget and reason is None, "unexpected early context truncation")
    elif output.finish_reason == "stop":
        if isinstance(reason, str):
            _require(reason in stop_strings, "unexpected textual stop")
            marker = reason
        else:
            _require(ids[-1] in stop_ids and (reason is None or type(reason) is int and reason == ids[-1]),
                     "unexpected stop token")
            eos = ids.pop()
    else:
        raise ValueError(f"unexpected vLLM finish reason: {output.finish_reason!r}")
    _require(not set(stop_ids).intersection(ids), "unconsumed stop token")
    text = tokenizer.decode(ids, skip_special_tokens=True)
    if stop_strings:
        # vLLM picks the first completed stop, then the configured list order.
        hits = [(pos + len(s), i, s) for i, s in enumerate(stop_strings) if (pos := text.find(s)) >= 0]
        _require((min(hits)[2] if hits else None) == marker, "text stop differs from decoded tokens")
        if marker:
            text = text[:text.index(marker)]
    complete = eos is not None or marker is not None
    return dict(text=text, token_ids=ids, completed=complete, truncated=not complete,
                stopped_on_eos=eos is not None, stop_token_id=eos, stop_string=marker,
                generated_tokens=len(ids), prompt_tokens=len(prompt))


class SnapshotEngine:
    """One process, one verified reader. A failed collective invalidates this instance."""

    def __init__(self, *, model: Path, fork: Path, initial: Path, work: Path, tp: int,
                 max_length: int, batch_size: int, gpu_memory_utilization: float,
                 initial_sha256: str | None = None):
        _require(type(tp) is int and 1 <= tp <= 8, "invalid tensor parallel size")
        _require(type(max_length) is int and max_length > 1 and type(batch_size) is int and batch_size > 0,
                 "invalid context or batch size")
        _require(type(gpu_memory_utilization) in (float, int) and 0 < gpu_memory_utilization <= 1,
                 "invalid GPU memory utilization")
        model, fork = Path(model).resolve(), Path(fork).resolve()
        _require(model.is_dir(), "expected a local model directory")
        self._lock = Lock()
        self._tp, self._max_length, self._batch_size = tp, max_length, batch_size
        self._resources = ExitStack()
        self._usable = False
        snapshot = load_vllm_snapshot(initial, expected_sha256=initial_sha256)
        self._layout, self._vocab = snapshot.layout, snapshot.vocab_size
        self._path = Path(initial).resolve()
        self._fork = _verify_fork(fork)
        binding = vllm_ple.write_vllm_binding(
            Path(work) / "vllm_binding.json", layout=self._layout, snapshot_path=self._path,
            snapshot_sha256=snapshot.file_sha256, identity=snapshot.identity,
            allow_idle_replace=True, vocab_size=self._vocab)
        self._binding_sha = binding["binding_sha256"]
        self._worker_sha = _file_sha256(Path(vllm_ple.__file__).with_name("vllm_worker.py"))
        try:
            self._resources.enter_context(_environment(fork, binding))
            loader, self._sampling = _load_vllm(fork, self._fork)
            self._llm = loader(**_engine_options(model, tp, max_length, batch_size, gpu_memory_utilization))
            runtime = self._llm.llm_engine
            self._resources.callback(runtime.engine_core.shutdown)
            _check_config(runtime.vllm_config, tp, max_length, batch_size)
            self._tokenizer = self._llm.get_tokenizer()
            self._await_idle()
            rows = self._rpc("mean_slot_vllm_identity")
            self._active = self._verify_workers(rows, snapshot, 0)
            self._usable = True
        except BaseException:
            self._resources.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._usable = False
            self._resources.close()

    @property
    def active(self):
        _require(self._usable, "engine closed or failed")
        return deepcopy(self._active)

    def _rpc(self, method, *args, timeout=300):
        rows = self._llm.collective_rpc(method, args=args, timeout=timeout)
        _require(len(rows) == self._tp and {r["rank"] for r in rows} == set(range(self._tp)),
                 "missing or duplicate tensor-parallel rank")
        return rows

    def _await_idle(self):
        _require(not self._llm.llm_engine.has_unfinished_requests(), "vLLM has unfinished requests")
        # Synchronous generate may return before workers release their final request.
        deadline = time.monotonic() + 30
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("vLLM workers did not release completed requests")
            rows = self._rpc("mean_slot_live_status", timeout=left)
            _require(all(r["initialized"] is False for r in rows), "unexpected live writer")
            if all(r["quiescent"] is True for r in rows):
                return
            time.sleep(.05)

    def _verify_workers(self, rows, snapshot, generation):
        expected = dict(enabled=True, mode="fixed_snapshot", allow_idle_replace=True,
                        binding_sha256=self._binding_sha, replacement_count=generation,
                        snapshot_file_sha256=snapshot.file_sha256, snapshot_content_sha256=snapshot.content_sha256,
                        snapshot_identity=snapshot.identity, owner_id=0, vocab_size=self._vocab,
                        native_rows=snapshot.native_row_count, unigram_rows=snapshot.unigram_row_count,
                        ple_layer_id=self._layout.ple_layer_id, precision_protocol=vllm_ple.PROTOCOL,
                        native_precision_protocol=vllm_ple.NATIVE_PRECISION_PROTOCOL,
                        base_projection_dtype="torch.bfloat16", delta_projection_dtype="torch.float32",
                        cache_dtype="torch.float32")
        sources = {"worker_extension_source": self._worker_sha,
                   "helper_source": self._fork["helpers"]["ple_helper"],
                   "snapshot_helper_source": self._fork["helpers"]["snapshot_helper"]}
        for row in rows:
            for key, value in expected.items():
                _require(row.get(key) == value, f"rank {row['rank']} differs on {key}")
            for key, digest in sources.items():
                _require(row[key]["sha256"] == digest, f"rank {row['rank']} differs on {key}")
        return expected

    def activate(self, snapshot: Path, *, expected_sha256: str | None = None):
        """Switch worlds only after the previous batch drains. Never retry a partial swap."""
        with self._lock:
            _require(self._usable, "engine closed or failed")
            path = Path(snapshot)
            if path.resolve() == self._path:
                digest = self._active["snapshot_file_sha256"]
                _require((expected_sha256 is None or expected_sha256 == digest) and _file_sha256(path) == digest,
                         "active snapshot SHA256 differs")
                return self.active
            state = load_vllm_snapshot(path, expected_sha256=expected_sha256, expected_layout=self._layout,
                                       expected_vocab_size=self._vocab)
            self._usable = False
            self._await_idle()
            rows = self._rpc("mean_slot_vllm_replace_snapshot", str(path.resolve()), state.file_sha256, state.identity)
            self._active = self._verify_workers(rows, state, self._active["replacement_count"] + 1)
            self._path = path.resolve()
            self._usable = True
            return self.active

    def generate(self, prompts: list[list[int]], *, budget: int, stop_ids: list[int], stop_strings: list[str]):
        """Decode prompt IDs in order with no chat wrapping or answer prefill."""
        with self._lock:
            _require(self._usable, "engine closed or failed")
            _require(type(budget) is int and budget > 0, "invalid generation budget")
            _require(stop_ids and _token_ids(stop_ids, self._vocab) and self._tokenizer.eos_token_id in stop_ids,
                     "invalid EOS token IDs")
            _require(not isinstance(stop_strings, str) and all(isinstance(s, str) and s for s in stop_strings),
                     "invalid textual stops")
            for prompt in prompts:
                _require(prompt and _token_ids(prompt, self._vocab), "invalid prompt IDs")
                _require(len(prompt) + budget <= self._max_length, "prompt and budget exceed context")
            results = []
            self._usable = False
            for offset in range(0, len(prompts), self._batch_size):
                chunk = prompts[offset:offset + self._batch_size]
                params = self._sampling(n=1, temperature=0., top_p=1., top_k=-1, seed=17, max_tokens=budget,
                                        stop_token_ids=list(stop_ids), stop=list(stop_strings) or None,
                                        ignore_eos=False, skip_special_tokens=True, include_stop_str_in_output=False)
                requests = [{"prompt_token_ids": list(p)} for p in chunk]
                outputs = self._llm.generate(requests, params, use_tqdm=False)
                _require(len(outputs) == len(chunk), "vLLM returned a partial batch")
                results.extend(_completion(out, p, self._tokenizer, self._vocab, budget, stop_ids, stop_strings)
                               for out, p in zip(outputs, chunk, strict=True))
            self._usable = True
            return results
