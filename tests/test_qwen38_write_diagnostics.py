"""Observe real grouped writes and full solver populations without graph changes."""
from array import array
import copy
import json
import math

import pytest
import torch

from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState
from looped_delta_ngram.train.qwen38.state import (
    ActiveRowBank, COMPLETE_ROW_EMA, StateCapConfig, StateCapPolicy, _clip_state_delta,
)
from looped_delta_ngram.train.qwen38.write_diagnostics import WriteDiagnostics
from looped_delta_ngram.train.qwen38.writer import BankWriteEvents, TwoBankWriteEvents

SHA = "a" * 64


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def events(native_rows, residuals, native_scores, unigram_rows, values, unigram_scores):
    result = []
    for name, width, rows, targets, scores in (
            ("native", 160, native_rows, residuals, native_scores),
            ("unigram", 2560, unigram_rows, values, unigram_scores)):
        base = torch.zeros(len(rows), width)
        if name == "native":
            base[:, 0] = 2.
        complete = base.clone()
        complete[:, 0] += torch.tensor(targets)
        complete.requires_grad_()
        result.append(BankWriteEvents(name, torch.full((len(rows),), 7, dtype=torch.long),
            torch.tensor(rows, dtype=torch.long), complete,
            torch.tensor(scores, dtype=torch.float32, requires_grad=True), base))
    return TwoBankWriteEvents(torch.tensor([7]), *result)


def run_two_blocks(diagnostics):
    policy = OnlinePolicy(SHA, (BudgetPopulation("shared", ("native", "unigram"), 100.),),
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", 1.)), readout="v75_slots")
    memory = OnlineMemory.empty(policy)
    blocks = [events([1, 1, 2], [2., 6., 1.], [10., 14., -4.], [0, 0, 1], [1., 3., 2.], [2., 6., 8.]),
              events([1, 3], [10., .5], [20., -8.], [0, 2], [5., 1.], [-12., 16.])]
    priors = {(bank, row): .05 for bank, rows in (("native", (1, 2, 3)), ("unigram", (0, 1, 2))) for row in rows}
    for index, block in enumerate(blocks):
        memory = memory.apply_block(block, block_indices={7: index}, prior_probabilities=priors,
            prior_contract_sha256=SHA,
            event_codes={name: torch.ones(len(getattr(block, name).row_ids), 64) for name in ("native", "unigram")},
            diagnostics=diagnostics).state
    return memory, blocks


def assert_stats(actual, values):
    values = torch.tensor(values, dtype=torch.float64)
    assert actual["count"] == len(values)
    assert actual["mean"] == pytest.approx(float(values.mean()), abs=1e-12)
    assert actual["std"] == pytest.approx(float(values.std(correction=0)), abs=1e-12)
    assert actual["min"] == float(values.min()) and actual["max"] == float(values.max())


def test_real_solver_population_uses_grouped_scores_and_retains_untouched_active_rows():
    collector = WriteDiagnostics()
    memory, blocks = run_two_blocks(collector)
    result = collector.snapshot()
    logged = result["budget_scores"]["blocks"]
    assert result["budget_scores"]["count"] == 10
    assert [(item["owner_id"], item["block_index"]) for item in logged] == [(7, 0), (7, 1)]
    # Duplicated writer scores are first averaged by row. The second solve
    # still contains untouched native row 2=-4 and unigram row 1=8.
    assert_stats(logged[0]["populations"]["shared"], [12., -4., 4., 8.])
    assert_stats(logged[1]["populations"]["shared"], [20., -4., -8., -12., 8., 16.])
    assert logged[0]["populations"]["shared"]["min"] < 0  # Raw z, never shifted z_prime.
    assert memory.native.rows.counts.tolist() == [2, 1, 1]
    assert blocks[0].native.targets.shape[0] == 3


def test_ratios_are_aggregate_residuals_with_postwrite_count_and_update_wide_quantiles():
    collector = WriteDiagnostics()
    run_two_blocks(collector)
    snapshot = collector.snapshot()
    first, repeated = snapshot["native_write"]["count_1"], snapshot["native_write"]["count_ge_2"]
    # Native base norm=2 and c=1. First-write ratios across blocks are
    # [mean(2,6)/2, 1/2, .5/2], not individual-event ratios or block medians.
    assert first["count"] == first["finite_count"] == 3
    assert first["median"] == .5 and first["p95"] == pytest.approx(1.85)
    assert first["max"] == 2.
    assert repeated["count"] == repeated["finite_count"] == 1
    assert repeated["median"] == repeated["p95"] == repeated["max"] == 5.
    assert snapshot["projection"]["native"]["mixed"] == {"count": 4, "triggered": 0, "rate": 0.}
    assert snapshot["projection"]["native"]["occ"] == {"count": 4, "triggered": 2, "rate": .5}
    for kind in ("mixed", "occ"):
        assert snapshot["projection"]["unigram"][kind] == {"count": 4, "triggered": 0, "rate": 0.}


def test_observation_keeps_all_state_values_and_score_target_gradients_bitwise():
    observed, blocks = run_two_blocks(WriteDiagnostics())
    reference, other_blocks = run_two_blocks(None)
    for key, tensor in observed.reader_payload().items():
        assert torch.equal(tensor, reference.reader_payload()[key]), key
    left = sum(tensor.square().sum() for tensor in observed.reader_payload().values())
    right = sum(tensor.square().sum() for tensor in reference.reader_payload().values())
    left.backward()
    right.backward()
    for actual_block, expected_block in zip(blocks, other_blocks):
        for bank in ("native", "unigram"):
            for field in ("targets", "scores"):
                actual = getattr(getattr(actual_block, bank), field).grad
                expected = getattr(getattr(expected_block, bank), field).grad
                assert actual is not None and expected is not None
                assert torch.equal(actual, expected), (bank, field)


def test_mixed_ema_and_occurrence_strict_projection_threshold_are_separate():
    collector = WriteDiagnostics()
    owners, rows = torch.tensor([0]), torch.tensor([1])
    base = torch.tensor([[1., 0.]])
    cap = StateCapConfig("native_relative", 1.)
    mixed = ActiveRowBank.empty(2)
    occurrence = RetrievalState.empty("native", 2)
    for block, target in enumerate((torch.tensor([[5., 0.]]), torch.tensor([[2., 0.]]))):
        mixed = mixed.upsert_block(owners, rows, target, base, mode=COMPLETE_ROW_EMA,
            alpha=.5, state_cap=cap, diagnostics=collector)
        occurrence = occurrence.write_block(owners, rows, target, torch.ones(1, 64),
            block_indices={0: block}, mode=COMPLETE_ROW_EMA, alpha=.5,
            base_rows=base, state_cap=cap, diagnostics=collector)
    result = collector.snapshot()
    assert mixed.delta.tolist() == [[1., 0.]]
    assert result["projection"]["native"]["mixed"] == {"count": 2, "triggered": 1, "rate": .5}
    assert result["projection"]["native"]["occ"] == {"count": 2, "triggered": 1, "rate": .5}
    assert result["native_write"]["count_1"]["median"] == 4.
    assert result["native_write"]["count_ge_2"]["median"] == 1.


def test_rounding_only_inward_correction_does_not_count_as_pre_cap_projection():
    radius = 1. + 3. * 2. ** -25
    incoming = torch.tensor([[radius]], dtype=torch.float64, requires_grad=True)
    observed = []
    stored = _clip_state_delta(incoming, torch.zeros_like(incoming), StateCapConfig("absolute", radius),
                               projection_observer=lambda value: observed.append(value.cpu().tolist()))
    assert incoming.float().item() > radius
    assert stored.item() == 1. and observed == [[False]]
    stored.sum().backward()
    assert incoming.grad.item() == 1.


def test_zero_radius_and_padding_do_not_create_fake_finite_ratios():
    collector = WriteDiagnostics()
    state = ActiveRowBank.empty(2)
    state.upsert_block(torch.tensor([0, 0, 0]), torch.tensor([0, 1, 2]),
        torch.tensor([[99., 0.], [0., 0.], [1., 0.]]), torch.zeros(3, 2),
        mode=COMPLETE_ROW_EMA, state_cap=StateCapConfig("native_relative", .1), diagnostics=collector)
    result = collector.snapshot()
    group = result["native_write"]["count_1"]
    assert group["count"] == group["zero_radius_count"] == group["undefined_ratio_count"] == 2
    assert group["zero_radius_nonzero_count"] == 1
    assert group["finite_count"] == 0 and group["median"] is None
    assert result["projection"]["native"]["mixed"] == {"count": 2, "triggered": 1, "rate": .5}
    json.dumps(result, allow_nan=False)


def test_empty_populations_and_scalar_budget_buffer_keep_observations_numeric():
    collector = WriteDiagnostics()
    collector.record_budget(0, 0, "shared", torch.empty(0))
    collector.record_budget(0, 1, "shared", torch.tensor([-1.e308, 1.e308], dtype=torch.float64, requires_grad=True))
    result = collector.snapshot()
    assert result["budget_scores"]["blocks"][0]["populations"]["shared"]["count"] == 0
    actual = result["budget_scores"]["blocks"][1]["populations"]["shared"]
    assert actual == {"count": 2, "mean": 0., "std": 1.e308, "min": -1.e308, "max": 1.e308}
    assert not hasattr(collector, "_scores")
    assert all(type(value) in (int, float) and math.isfinite(value) for value in actual.values())
    json.dumps(result, allow_nan=False)


def test_collector_holds_only_compact_cpu_numbers_and_snapshots_are_independent():
    collector = WriteDiagnostics()
    run_two_blocks(collector)
    def check(value):
        assert not isinstance(value, torch.Tensor)
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)
    check(vars(collector))
    assert all(isinstance(group["values"], array) and group["values"].itemsize == 8
               for group in collector._native.values())
    snapshot = collector.snapshot()
    before = copy.deepcopy(snapshot)
    collector.record_budget(0, 2, "extra", torch.tensor([3.]))
    collector.record_projection("native", "mixed", torch.tensor([True]))
    assert snapshot == before
