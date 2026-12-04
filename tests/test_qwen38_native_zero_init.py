"""Exact two-bank no-op initialization through the real V7.5 addon factory.

Synthetic source observations exercise production writer, block aggregation,
EMA, occurrence storage, budget masks and contextual readout on CPU. These
tests do not claim full-backbone or GPU parity.
"""
import gc

import pytest
import torch

from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.source_features import V75SourceFeatures
from looped_delta_ngram.train.qwen38.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.train.qwen38.successor import SourceSuccessorObservation
from looped_delta_ngram.train.qwen38.v75 import V75Qwen38Addons
from looped_delta_ngram.train.qwen38.writer import WriterFeatures


SHA = "a" * 64


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def release_graphs():
    yield
    gc.collect()


def addons(variant="compact_bypass"):
    features = V75SourceFeatures(torch.zeros(16, 16), .2, .3,
        calibration_identity_sha256="b" * 64, capture_identity_sha256="c" * 64)
    return V75Qwen38Addons(features, vocab_size=4, accumulation="float32",
                          writer_variant=variant)


def empty_state(coefficient=.1):
    return OnlineMemory.empty(OnlinePolicy(SHA,
        (BudgetPopulation("shared", ("native", "unigram"), 100.),),
        readout="v75_slots",
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", coefficient))))


def source_fixture():
    generator = torch.Generator().manual_seed(914)
    tokens = torch.tensor([[0, 2, 0, 1, 2, 0, 2], [2, 1, 0, 2, 0, 2, 0]])
    owners = torch.tensor([7, 19])
    mask = torch.ones_like(tokens, dtype=torch.bool)
    # 0 and 2 collide within each native head, so six independent event
    # features share one physical row and one block-level count increment.
    rows = 1 + torch.arange(16)[None, None] * 2 + (tokens % 2)[..., None]
    basis = torch.randn(32, 160, generator=generator) * .137
    basis[:2] = 0.
    basis[2:4] *= 1e-16
    base = basis[rows - 1].clone()
    observation = NativeBaseObservation(base, rows - 1, rows, owners, mask, mask,
        torch.float32, "fixture", "evidence")
    features = WriterFeatures(torch.randn(2, 7, 10240, generator=generator), mask)
    successor = SourceSuccessorObservation(
        torch.randn(2, 7, 2560, generator=generator),
        torch.randn(2, 7, 2560, generator=generator), mask)
    return tokens, observation, features, successor


def emit(module, state, fixture):
    tokens, observation, features, successor = fixture
    return module.writer(features, observation, tokens, state.memory,
        owner_ids=observation.owner_ids, successor=successor,
        unigram_caps=torch.full((tokens.numel(),), 3.))


def apply(module, state, events, fixture, block):
    _, observation, features, _ = fixture
    codes = {name: getattr(module, name + "_readout").encode_events(
        *module.writer.event_code_inputs(features, observation, bank=name))
        for name in ("native", "unigram")}
    priors = {(name, int(row)): .001 for name in ("native", "unigram")
              for row in getattr(events, name).row_ids}
    return state.apply_block(events, block_indices={7: block, 19: block},
        prior_probabilities=priors, prior_contract_sha256=SHA, event_codes=codes).state


@pytest.mark.parametrize("variant", ["compact_bypass", "compact", "wide"])
def test_all_factory_variants_have_exact_noop_two_bank_first_and_repeated_writes(variant):
    module, state, fixture = addons(variant), empty_state(), source_fixture()
    assert torch.count_nonzero(module.writer.native.target[-1].weight) == 0
    assert torch.count_nonzero(module.writer.native.target[-1].bias) == 0
    assert module.writer.native.config.target_parameterization == "base_plus_residual"
    assert torch.count_nonzero(module.writer.unigram.target[-1].weight) == 0
    assert torch.count_nonzero(module.writer.unigram.target[-1].bias) == 0
    with torch.no_grad():
        for block in range(4):
            events = emit(module, state, fixture)
            assert torch.equal(events.native.targets, events.native.base_rows)
            assert torch.count_nonzero(events.unigram.targets) == 0
            state = apply(module, state, events, fixture, block)
            bank, slots = state.native.rows, state.native_retrieval
            assert len(bank) == 64  # two owners, 16 heads, two physical rows
            assert torch.equal(bank.counts, torch.full_like(bank.counts, block + 1))
            assert torch.equal(state.native.masks, torch.ones_like(state.native.masks))
            assert torch.count_nonzero(bank.delta) == 0
            assert torch.count_nonzero(slots.occurrence_values) == 0
            assert torch.equal(state.read_native(bank.owner_ids, bank.row_ids, bank.base_rows),
                               bank.base_rows)
            candidates = slots.candidates(bank.owner_ids, bank.row_ids, bank.delta,
                                           mask=state.native.masks)
            assert bool(candidates.available[:, 1:].all()) == (block > 0)
            # Explicitly select an occurrence once the pending first write is
            # published; gamma-free mixed/occurrence reads both remain zero.
            module.native_readout.bias_mixed.fill_(-10. if block else 10.)
            module.native_readout.bias_occurrence.fill_(10. if block else -10.)
            output, details = module.native_readout(candidates.values, candidates.codes,
                torch.zeros(len(bank), 2560), candidates.hits, candidates.available,
                return_details=True)
            assert "gamma" not in details and not hasattr(module.native_readout, "rho_a")
            assert not hasattr(module.native_readout, "tau") and not details["null_selected"].any()
            assert bool((details["selected"] > 0).all()) == (block > 0)
            assert torch.count_nonzero(output) == 0
            unigram, unigram_slots = state.unigram.rows, state.unigram_retrieval
            assert torch.count_nonzero(unigram.delta) == 0
            assert torch.count_nonzero(unigram_slots.occurrence_values) == 0
            assert torch.count_nonzero(state.read_unigram(unigram.owner_ids, unigram.row_ids)) == 0
            candidates = unigram_slots.candidates(unigram.owner_ids, unigram.row_ids,
                unigram.delta, mask=state.unigram.masks)
            module.unigram_readout.bias_mixed.fill_(-10. if block else 10.)
            module.unigram_readout.bias_occurrence.fill_(10. if block else -10.)
            output, details = module.unigram_readout(candidates.values, candidates.codes,
                torch.zeros(len(unigram), 2560), candidates.hits, candidates.available,
                return_details=True)
            assert "gamma" not in details and not hasattr(module.unigram_readout, "rho_a")
            assert not hasattr(module.unigram_readout, "tau") and not details["null_selected"].any()
            assert torch.count_nonzero(output) == 0
            native_output = torch.randn(len(unigram), 1, 10240)
            fused = module.fusion(native_output, output[None],
                torch.ones(1, len(unigram), dtype=torch.bool))
            assert torch.equal(fused, native_output)


@pytest.mark.parametrize("coefficient", [0., 1., 100.])
def test_zero_small_and_decimal_bases_stay_exactly_unchanged_at_other_state_caps(coefficient):
    module, state, fixture = addons(), empty_state(coefficient), source_fixture()
    with torch.no_grad():
        for block in range(3):
            events = emit(module, state, fixture)
            assert torch.equal(events.native.targets, events.native.base_rows)
            state = apply(module, state, events, fixture, block)
            assert torch.count_nonzero(state.native.rows.delta) == 0
            assert torch.count_nonzero(state.native_retrieval.occurrence_values) == 0


def project_reference(value, base, coefficient):
    radius = coefficient * torch.linalg.vector_norm(base.double())
    norm = torch.linalg.vector_norm(value)
    return value if norm <= radius else value * (radius / norm)


def test_unigram_zero_output_and_scalar_have_live_first_step_with_nonzero_read_gradient():
    module, state = addons(), empty_state()
    tokens, observation, features, successor = source_fixture()
    # A deliberately aligned nonzero loss derivative proves that both routes
    # can learn at zero. It does not promise a nonzero scalar gradient for
    # every batch: an orthogonal derivative or cancellation can make it zero.
    successor = SourceSuccessorObservation(torch.ones_like(successor.input_embeddings),
        torch.ones_like(successor.output_embeddings), successor.source_mask)
    fixture = tokens, observation, features, successor
    events = emit(module, state, fixture)
    state = apply(module, state, events, fixture, 0)
    assert state.unigram.rows.delta.count_nonzero() == 0
    assert state.unigram_retrieval.occurrence_values.count_nonzero() == 0
    state.unigram.rows.delta.sum().backward()
    head = module.writer.unigram
    for parameter in (head.target[-1].weight, head.target[-1].bias, head.direct_coefficient):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.count_nonzero() > 0
    assert head.target[0].weight.grad.count_nonzero() == 0
    assert head.successor_projection.weight.grad.count_nonzero() == 0
    optimizer = torch.optim.SGD(module.writer.parameters(), lr=1e-4)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert head.direct_coefficient.item() != 0.
    later = emit(module, empty_state(), fixture)
    assert later.unigram.targets.count_nonzero() > 0
    later.unigram.targets.sum().backward()
    assert head.target[0].weight.grad.count_nonzero() > 0
    assert head.successor_projection.weight.grad.count_nonzero() > 0


def test_zero_output_is_trainable_then_nonzero_targets_keep_complete_row_score_and_ema():
    module, state, fixture = addons(), empty_state(.5), source_fixture()
    events = emit(module, state, fixture)
    state = apply(module, state, events, fixture, 0)
    assert torch.count_nonzero(state.native.rows.delta) == 0
    assert torch.count_nonzero(state.native_retrieval.occurrence_values) == 0
    # A nonzero loss derivative at a zero residual must learn the output
    # weights. Upstream target layers correctly have zero gradient initially.
    loss = state.native.rows.delta.sum() + state.native_retrieval.occurrence_values.sum()
    loss.backward()
    last = module.writer.native.target[-1]
    assert torch.isfinite(last.weight.grad).all() and last.weight.grad.count_nonzero() > 0
    assert torch.isfinite(last.bias.grad).all() and last.bias.grad.count_nonzero() > 0
    assert module.writer.native.target[0].weight.grad.count_nonzero() == 0
    optimizer = torch.optim.SGD(module.writer.parameters(), lr=.001)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = empty_state(.5)
    with torch.no_grad():
        for block in range(3):
            old = state
            events = emit(module, state, fixture)
            event = events.native
            assert torch.count_nonzero(event.targets - event.base_rows) > 0
            dense = module.writer.native_event_features(fixture[2], fixture[1])
            previous = old.native.rows.lookup(event.owner_ids, event.row_ids)
            complete_old = event.base_rows + previous.delta
            score_input = torch.cat((dense, complete_old, event.targets - complete_old,
                                    previous.counts.float().log1p()[:, None]), -1)
            expected_score = module.writer.native.score(score_input).squeeze(-1)
            torch.testing.assert_close(event.scores, expected_score, rtol=2e-5, atol=2e-7)
            state = apply(module, old, events, fixture, block)
            bank = state.native.rows
            for position, (owner, row) in enumerate(zip(bank.owner_ids, bank.row_ids)):
                selected = (event.owner_ids == owner) & (event.row_ids == row)
                target_mean = event.targets[selected].double().mean(0)
                base = event.base_rows[selected][0]
                residual = target_mean - base.double()
                before = old.native.rows.lookup(owner[None], row[None]).delta[0].double()
                expected = project_reference(.99 * before + .01 * residual, base, .5).float()
                torch.testing.assert_close(bank.delta[position], expected, rtol=2e-6, atol=1e-10)
                occurrence = project_reference(residual, base, .5).float()
                column = 0 if block == 0 else 1
                torch.testing.assert_close(state.native_retrieval.occurrence_values[position, column],
                                           occurrence, rtol=2e-6, atol=1e-10)
            assert torch.equal(bank.counts, torch.full_like(bank.counts, block + 1))
    # After the output has moved away from zero, target hidden projections
    # must receive gradients as well.
    events = emit(module, empty_state(.5), fixture)
    (events.native.targets - events.native.base_rows).sum().backward()
    upstream = module.writer.native.target[0].weight.grad
    assert torch.isfinite(upstream).all() and upstream.count_nonzero() > 0
