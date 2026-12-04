"""Actual donor write counts, four-slot choices and pre-injection read norms."""
from dataclasses import replace
import json

import pytest
import torch

from looped_delta_ngram.train.qwen38.expert_code import FrozenRouterCodeProvider, expert_contextual_read
from looped_delta_ngram.train.qwen38.online import BudgetPopulation
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState, V75NullReadout
from looped_delta_ngram.train.qwen38.routing_diagnostics import QueryRoutingAccumulator, read_contribution_norms
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, QueryInput
from looped_delta_ngram.train.qwen38.state import COMPLETE_ROW_EMA, StateCapConfig
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_expert_independent import calibrated_provider, audit_model, config, layout, native_view
from test_qwen38_v75_integration import FixtureTokenizer, bound_stack, fixture_caps, write


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_four_slots_use_exact_write_groups_and_pooled_norms_including_null_zeros():
    stats = QueryRoutingAccumulator()
    selected = torch.tensor([0, 0, 1, 3, 3, 2, 2])
    counts = torch.tensor([0, 1, 2, 5, 6, 11, 999])
    valid = torch.tensor([True] * 6 + [False])
    norms = torch.tensor([4., 2., 8., 0., 0., 6., 1000.], requires_grad=True)
    with stats.observer("memory") as observe:
        observe("native", selected == 3, counts > 0, valid,
                selected=selected, counts=counts, contribution=norms)
    with stats.observer("common") as observe:
        observe("native", torch.tensor([True]), torch.tensor([True]), torch.tensor([True]),
                selected=torch.tensor([3]), counts=torch.tensor([1]), contribution=torch.tensor([0.]))
    result = stats.snapshot()["native"]
    assert result["route_selection"]["selection_counts"] == {"mixed": 2, "old": 1, "new": 1, "null": 3}
    assert result["route_selection"]["selection_ratios"] == {
        "mixed": 2 / 7, "old": 1 / 7, "new": 1 / 7, "null": 3 / 7}
    assert result["by_write_count"]["0"]["selection_counts"]["mixed"] == 1
    assert result["by_write_count"]["1"]["selection_counts"] == {"mixed": 1, "old": 0, "new": 0, "null": 1}
    assert result["by_write_count"]["2-5"]["selection_ratios"]["old"] == .5
    assert result["by_write_count"][">5"]["selection_ratios"]["new"] == .5
    assert result["by_question_kind"]["memory"]["null_selection_ratio"] == 2 / 6
    assert result["by_question_kind"]["common"]["null_selection_ratio"] == 1.
    assert result["by_question_kind"]["unknown"]["null_selection_ratio"] is None
    assert result["read_contribution"] == {"count": 7, "median": 2., "p95": pytest.approx(7.4)}
    assert norms.grad is None
    json.dumps(stats.snapshot(), allow_nan=False)


def test_empty_padding_legacy_observers_and_backward_replay_do_not_invent_samples():
    stats = QueryRoutingAccumulator()
    empty = torch.tensor([False, False])
    observe = stats.observer("unknown")
    with observe:
        observe("unigram", empty, empty, empty, selected=torch.tensor([0, 3]),
                counts=torch.tensor([0, 7]), contribution=torch.tensor([20., 0.]))
        observe("unigram", ~empty, ~empty, ~empty)  # Duplicate forward bank.
    before = stats.snapshot()
    observe("unigram", ~empty, ~empty, ~empty, selected=torch.tensor([3, 3]))
    assert stats.snapshot() == before
    assert before["unigram"]["read_contribution"] == {"count": 0, "median": None, "p95": None}
    assert all(value is None for value in before["unigram"]["route_selection"]["selection_ratios"].values())
    with stats.observer(None) as legacy:
        legacy("native", torch.tensor([True]), torch.tensor([True]), torch.tensor([True]))
    legacy_result = stats.snapshot()["native"]
    assert legacy_result["overall"]["null_selection_ratio"] == 1.
    assert legacy_result["route_selection"]["routing_opportunities"] == 0
    assert legacy_result["read_contribution"]["count"] == 0
    with pytest.raises(RuntimeError, match="reopened"):
        with observe:
            pass


def test_finite_large_fp32_reads_have_finite_detached_norms_and_json():
    values = torch.tensor([[3e20, 4e20], [0., 0.]], dtype=torch.float32, requires_grad=True)
    norms = read_contribution_norms(values)
    assert torch.isfinite(norms).all() and norms.dtype == torch.float64
    assert not norms.requires_grad and norms.grad_fn is None
    assert norms.tolist() == pytest.approx([5e20, 0.])
    stats = QueryRoutingAccumulator()
    with stats.observer("common") as observe:
        observe("unigram", torch.tensor([False, True]), torch.ones(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool), selected=torch.tensor([0, 3]),
            counts=torch.tensor([1, 1]), contribution=norms)
    json.dumps(stats.snapshot(), allow_nan=False)


def test_write_counts_are_per_owner_block_and_reset_after_pruned_rebirth():
    state = RetrievalState.empty("native", 2)
    owners, rows = torch.tensor([0, 0, 1]), torch.tensor([1, 1, 1])
    for block in range(6):
        state = state.write_block(owners, rows, torch.ones(3, 2), torch.ones(3, 64),
            block_indices={0: block, 1: block}, mode=COMPLETE_ROW_EMA, alpha=.99)
    assert state.write_counts(torch.tensor([1, 0, 0]), torch.tensor([1, 1, 9])).tolist() == [6, 6, 0]
    state = state.prune(torch.tensor([False, True])).write_block(torch.tensor([0]), torch.tensor([1]),
        torch.ones(1, 2), torch.ones(1, 64), block_indices={0: 6}, mode=COMPLETE_ROW_EMA, alpha=.99)
    assert state.write_counts(torch.tensor([0, 1]), torch.tensor([1, 1])).tolist() == [1, 6]


@pytest.mark.parametrize("mask", [.25, .025])
def test_expert_donor_metadata_preserves_actual_mask_cap_values_and_gradients(mask):
    code = [[0, 1], [0, 1]]
    delta = torch.zeros(1, 160)
    delta[0, :2] = torch.tensor([3., 4.])
    delta.requires_grad_()
    masks = torch.tensor([mask], requires_grad=True)
    view, index = native_view([0], [1], [code], delta=delta, masks=masks)
    gate = V75NullReadout(2, hidden_size=2)
    gate.force_mixed = True
    receiver = torch.zeros(1, 160)
    receiver[0, 0] = 1.
    args = (index, "native", view, torch.tensor([0]), torch.tensor([2]),
            torch.ones(1, 2), gate, torch.tensor([code]))
    kwargs = dict(layout=layout(), receiver_base=receiver, native_state_cap=StateCapConfig("native_relative", .5))
    plain = expert_contextual_read(*args, **kwargs)
    observed, donors = expert_contextual_read(*args, **kwargs, return_selected_rows=True)
    assert donors.tolist() == [1]
    assert view.native_retrieval.write_counts(torch.tensor([0]), donors).tolist() == [1]
    assert view.native_retrieval.write_counts(torch.tensor([0]), torch.tensor([2])).tolist() == [0]
    torch.testing.assert_close(observed, plain, rtol=0., atol=0.)
    assert float(observed.detach().norm()) == pytest.approx(.5 if mask == .25 else .125)
    first = torch.autograd.grad(plain[0, 0], (delta, masks), retain_graph=True)
    second = torch.autograd.grad(observed[0, 0], (delta, masks))
    for left, right in zip(first, second):
        torch.testing.assert_close(left, right, rtol=0., atol=0.)


def test_native_binding_logs_nonzero_expert_reads_with_donor_counts_and_null_zeros(monkeypatch):
    model, handles, _, sites = audit_model()
    try:
        with bound_stack(model=model) as (_, addons, adapter, template, capture):
            policy = replace(template.policy, populations=(BudgetPopulation("shared", ("native", "unigram"), 100.),))
            provider = calibrated_provider(replace(config(), min_overlap=0), sites, torch.zeros(2, 8))
            backend = make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=policy, prior_probabilities=template.priors,
                prior_contract_sha256=policy.frequency_contract_sha256,
                caps_provider=fixture_caps, expert_provider=provider)
            with torch.no_grad():
                addons.writer.native.target[-1].bias.fill_(.4)
                addons.writer.unigram.target[-1].bias.fill_(.02)
            state = backend.create_state("world")
            for _ in range(2):
                state, _ = write(backend, state, (0, 0))
            assert backend.null_routing_statistics() == {}  # Source forwards are excluded.
            banks = {name: replace(getattr(state.memory, name),
                     masks=torch.full_like(getattr(state.memory, name).masks, .25))
                     for name in ("native", "unigram")}
            state = replace(state, memory=replace(state.memory, **banks))
            from looped_delta_ngram.train.qwen38 import readout_binding
            original = readout_binding.expert_contextual_read
            reads = {"native": [], "unigram": []}
            def record(*args, **kwargs):
                result = original(*args, **kwargs)
                value, donors = result
                assert not torch.equal(donors, args[4])
                reads[args[1]].extend(value.detach().double().norm(dim=-1).tolist())
                return result
            monkeypatch.setattr(readout_binding, "expert_contextual_read", record)
            item = QueryInput("world", state, QueryBlock((2, 2, 2), (-100, 2, 2), "memory"))
            for gate in (addons.native_readout, addons.unigram_readout):
                gate.force_mixed = True
            first, = backend.query_batch((item,))
            initial = backend.null_routing_statistics()
            for bank, amount in (("native", 32), ("unigram", 2)):
                observed = initial[bank]
                assert observed["by_write_count"]["0"]["routing_opportunities"] == 0
                assert observed["by_write_count"]["2-5"]["routing_opportunities"] == amount
                assert observed["route_selection"]["selection_counts"]["mixed"] == amount
                assert min(reads[bank]) > 0
                assert observed["read_contribution"]["median"] == pytest.approx(
                    float(torch.tensor(reads[bank], dtype=torch.float64).quantile(.5)))
            for gate in (addons.native_readout, addons.unigram_readout):
                gate.force_mixed = False
                with torch.no_grad():
                    gate.b_null.fill_(1000.)
            second, = backend.query_batch((replace(item, block=replace(item.block, question_kind="unknown")),))
            before_backward = backend.null_routing_statistics()
            for bank, amount in (("native", 32), ("unigram", 2)):
                observed = before_backward[bank]
                assert observed["by_question_kind"]["unknown"]["null_selection_ratio"] == 1.
                assert observed["route_selection"]["selection_counts"]["null"] == amount
                norms = torch.tensor(reads[bank], dtype=torch.float64)
                assert observed["read_contribution"] == {"count": 2 * amount,
                    "median": pytest.approx(float(norms.quantile(.5))),
                    "p95": pytest.approx(float(norms.quantile(.95)))}
            (first.loss_sum + second.loss_sum).backward()
            assert backend.null_routing_statistics() == before_backward
    finally:
        for handle in handles:
            handle.remove()
