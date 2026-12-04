"""Unified numeric logs at actual fresh/persistent optimizer boundaries."""
from dataclasses import asdict
import json
import math

import pytest
import torch

from looped_delta_ngram.train.qwen38.long_stream import FrozenLongStreamPlan, LongStreamTrainingSession
from looped_delta_ngram.train.qwen38.runner import TrainingSession, memory_diagnostics, writer_parameter_diagnostics
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, Trajectory, UpdatePlan
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_null_logging import stream
from test_qwen38_v75_integration import bound_stack, FixtureTokenizer, fixture_caps, FREQUENCY_ID


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def assert_numeric(value):
    if isinstance(value, dict):
        for item in value.values():
            assert_numeric(item)
    elif isinstance(value, list):
        for item in value:
            assert_numeric(item)
    else:
        assert type(value) in (int, float)
        assert math.isfinite(value)


@pytest.mark.parametrize("persistent", [False, True])
def test_unified_successful_update_and_startup_records(persistent):
    with bound_stack() as (model, addons, adapter, template, capture):
        def factory(bridge):
            return make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=template.policy, prior_probabilities=template.priors,
                prior_contract_sha256=FREQUENCY_ID, caps_provider=fixture_caps, bridge=bridge, expert_mode="disabled_control")
        kwargs = dict(backend_factory=factory, manifest={"fixture": "unified-numeric-log"},
            backward_mode="streaming", query_batch_size=1, clip_norm=.1, include_cuda_rng=False)
        optimizer = torch.optim.AdamW(addons.parameters(), lr=.001, foreach=False)
        if persistent:
            qa = stream().peek()
            raw = UpdatePlan("raw", (Trajectory("raw", (QueryBlock((0, 1), (-100, 1), "raw"),)),))
            session = LongStreamTrainingSession(addons, optimizer, FrozenLongStreamPlan((qa,) * 4 + (raw,), 1),
                policy=template.policy, history_tokens=0, **kwargs)
        else:
            session = TrainingSession(addons, optimizer, stream(), **kwargs)
        startup = session.initial_diagnostics
        assert startup["parameters"]["native_b_null"] == -1.
        assert startup["parameters"]["unigram_direct_g"] == 0.
        assert startup["parameters"]["native_successor_projection_weight_norm"] == 0.
        first = session.step()
        saved = asdict(first)
        record = saved["memory_diagnostics"]
        assert "writer_parameter_diagnostics" not in saved
        assert "null_routing_statistics" not in saved
        assert set(record) == {"budget_scores", "native_write", "projection", "routing", "parameters"}
        assert len(record["budget_scores"]["blocks"]) == first.write_blocks
        assert record["native_write"]["count_1"]["count"] > 0
        assert record["native_write"]["count_ge_2"]["count"] == 0
        assert "median" not in record["native_write"]["count_ge_2"]
        for bank in ("native", "unigram"):
            observations = record["routing"][bank]
            total = observations["route_selection"]["routing_opportunities"]
            assert observations["read_contribution"]["count"] == total > 0
            assert sum(group["routing_opportunities"] for group in observations["by_write_count"].values()) == total
            assert observations["by_write_count"][">5"]["selection_ratios"] == {}
            assert record["projection"][bank]["mixed"]["count"] > 0
            assert record["projection"][bank]["occ"]["count"] > 0
        assert_numeric(record)
        json.dumps(record, allow_nan=False)
        second = session.step()
        assert asdict(first) == saved
        assert session.initial_diagnostics == startup
        if persistent:
            assert second.memory_diagnostics["native_write"]["count_ge_2"]["count"] > 0
        else:
            assert second.memory_diagnostics["native_write"]["count_ge_2"]["count"] == 0
        assert len(second.memory_diagnostics["budget_scores"]["blocks"]) == second.write_blocks
        assert_numeric(second.memory_diagnostics)
        assert first.writer_parameter_diagnostics == record["parameters"]
        assert first.null_routing_statistics == record["routing"]


def test_explicit_initialization_snapshot_does_not_invent_observations():
    module = torch.nn.Linear(2, 2)
    assert memory_diagnostics(module) == {"parameters": {}}


def test_finite_large_parameter_norm_is_numeric_and_does_not_mutate():
    from test_qwen38_direct_bypass import writer
    module = writer()
    weight = module.native.successor_projection.weight
    with torch.no_grad():
        weight.flatten()[:2] = torch.tensor([3.e20, 4.e20])
    before = weight.detach().clone()
    result = writer_parameter_diagnostics(module)
    assert math.isfinite(result["native_successor_projection_weight_norm"])
    assert result["native_successor_projection_weight_norm"] == pytest.approx(5.e20)
    assert torch.equal(weight, before)
    assert weight.grad is None
