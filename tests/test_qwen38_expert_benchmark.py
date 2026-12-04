"""Expert preflight measurements count real callbacks without changing graphs."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_qwen38_expert import BackendForwardProfiler, address_microbenchmark, main


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("mode", ["direct", "streaming"])
def test_actual_native_update_counts_two_forward_branches_per_frame(mode):
    from looped_delta_ngram.train.qwen38.adjoint import (
        DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
    )
    from looped_delta_ngram.train.qwen38.expert_code import FrozenRouterCodeProvider
    from looped_delta_ngram.train.qwen38.online import BudgetPopulation
    from looped_delta_ngram.train.qwen38.schedule import (
        QueryBlock, Trajectory, UpdatePlan, WriteBlock, run_optimizer_update,
    )
    from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
    from test_qwen38_expert_independent import audit_model, calibrated_provider, config
    from test_qwen38_v75_integration import FixtureTokenizer, bound_stack, fixture_caps

    model, handles, routers, sites = audit_model()
    try:
        with bound_stack(model=model) as (_, addons, adapter, template, capture):
            bridge = MultiTensorAdjointBridge() if mode == "streaming" else None
            policy = replace(template.policy,
                populations=(BudgetPopulation("shared", ("native", "unigram"), 100.),))
            backend = make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=policy, prior_probabilities=template.priors,
                prior_contract_sha256=policy.frequency_contract_sha256, caps_provider=fixture_caps,
                bridge=bridge, expert_provider=calibrated_provider(replace(config(), min_overlap=0), sites, torch.zeros(2, 8)))
            original_source = backend.source_forward
            original_query = backend.query_forward
            operations = (WriteBlock((0, 1, 0)), QueryBlock((2, 2, 2), (-100, 2, 2)))
            plan = UpdatePlan("qa", (Trajectory("world", operations),))
            recipe = StreamingAdjointBackward(bridge) if bridge is not None else DirectBackward()
            optimizer = torch.optim.SGD(addons.parameters(), lr=.0001)
            with BackendForwardProfiler() as profile:
                profile.attach(backend)
                profile.attach(backend)  # Idempotent attachment cannot double-count.
                with profile.measure("full_update"):
                    result = run_optimizer_update(plan, backend, optimizer, backward=recipe)
            assert result.optimizer_step_applied
            metrics = profile.report()["phases"]
            assert metrics["expert_source"]["calls"] == metrics["source_memory"]["calls"] == 1
            assert metrics["expert_query"]["calls"] == metrics["query_memory"]["calls"] == 1
            assert metrics["expert_source"]["processed_tokens"] == metrics["source_memory"]["processed_tokens"] == 4
            assert metrics["expert_query"]["processed_tokens"] == metrics["query_memory"]["processed_tokens"] == 2
            assert all(value["failed_calls"] == 0 and value["elapsed_seconds"] >= 0 for value in metrics.values())
            assert [router.calls for router in routers] == [4, 4]
            assert backend.source_forward is original_source and backend.query_forward is original_query
            assert "_expert_codes" not in backend.__dict__
    finally:
        for handle in handles:
            handle.remove()


def test_profiler_keeps_outputs_and_gradients_restores_after_failure_and_skips_disabled_code():
    class Backend:
        device = "cpu"
        expert_provider = None
        def _expert_codes(self, frame):
            return None
        def source_forward(self, frame, value):
            return value * 2
        def query_forward(self, frame, value):
            raise ValueError("fixture failure")
    backend = Backend()
    frame = SimpleNamespace(input_ids=torch.ones(1, 3, dtype=torch.long), labels=None)
    x = torch.tensor(3., requires_grad=True)
    with pytest.raises(ValueError, match="fixture failure"):
        with BackendForwardProfiler() as profile:
            profile.attach(backend)
            assert backend._expert_codes(frame) is None
            backend.source_forward(frame, x).backward()
            backend.query_forward(frame, x)
    assert x.grad == 2
    assert not backend.__dict__
    metrics = profile.report()["phases"]
    assert set(metrics) == {"source_memory", "query_memory"}
    assert metrics["query_memory"]["failed_calls"] == 1
    with pytest.raises(RuntimeError, match="fresh profiler"):
        with profile:
            pass


@pytest.mark.parametrize("devices", [("cuda",), ("cpu",), ("cuda:0", "cuda:0")])
def test_profiler_rejects_ambiguous_cuda_measurements_without_initializing_cuda(devices):
    with pytest.raises(ValueError, match="indexed CUDA"):
        BackendForwardProfiler(cuda_devices=devices)


def test_address_benchmark_exercises_production_lookup_update_and_declares_scope(tmp_path):
    output = tmp_path / "expert_benchmark.json"
    report = main(["--rows", "19", "--queries", "5", "--layers", "2", "--units", "8", "--top-k", "2",
                   "--repeats", "2", "--warmup", "0", "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert report["scope"].endswith("no model forward or training")
    assert report["memory"]["main_code_dtype"] == "torch.uint16"
    assert report["memory"]["main_code_bytes"] == 19 * 2 * 2 * 2
    assert len(report["warm_lookup_seconds"]) == 2
    assert report["cold_lookup_seconds_including_lazy_build"] >= 0
    assert report["single_row_alignment_seconds"] >= 0
    assert report["lookup_after_update_seconds_including_rebuild"] >= 0
    assert report["memory"]["cuda_peak_allocated"] is None
    assert report["real_model_measurement_contract"]["status"].startswith("requires_real_model_preflight")


@pytest.mark.parametrize("kwargs", [{"rows": 0}, {"warmup": -1}, {"device": "cuda"}])
def test_address_benchmark_rejects_invalid_runs(kwargs):
    with pytest.raises(ValueError):
        address_microbenchmark(**kwargs)
