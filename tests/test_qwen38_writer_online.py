"""Writer/EMA/budget/native-row CPU integration, not full Qwen3.8 training."""
import copy

import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.writer import (
    BankWriteEvents, BankWriterConfig, SourceContextFeatures, TwoBankWriteEvents, TwoBankWriter,
    WriterFeatures,
)


SHA = "a" * 64


def policy(budget=100., *, separate=False):
    populations = ((BudgetPopulation("native", ("native",), budget),
                    BudgetPopulation("unigram", ("unigram",), budget)) if separate else (
                    BudgetPopulation("shared", ("native", "unigram"), budget),))
    return OnlinePolicy(SHA, populations)


def config(cap="none"):
    return BankWriterConfig(hidden_dim=8, score_hidden_dim=6, target_output_std=.03,
                            score_output_std=.02, score_output_bias=.1, cap_mode=cap)


def model(native_cap="none", unigram_cap="none"):
    features = SourceContextFeatures(input_dim=4, right_window=2)
    writer = TwoBankWriter(feature_dim=features.feature_dim, native_head_dim=3, vocab_size=20,
                           native=config(native_cap), unigram=config(unigram_cap))
    return features, writer


def observation(tokens, owners=None, write=None):
    tokens = torch.tensor(tokens, dtype=torch.long)
    b, t = tokens.shape
    owners = torch.arange(b) if owners is None else torch.tensor(owners)
    valid = tokens >= 0
    write = valid.clone() if write is None else torch.tensor(write, dtype=torch.bool)
    rows = 1 + torch.arange(16)[None, None] * 100 + tokens.clamp_min(0)[..., None]
    rows = torch.where(valid[..., None], rows, torch.zeros_like(rows))
    # T0 is a function of physical address, not owner or event position.
    base = (rows[..., None].float() * .001).expand(b, t, 16, 160).clone()
    return tokens, NativeBaseObservation(base, (rows - 1).clamp_min(0), rows,
        owners, valid, write, torch.bfloat16, "fixture", "query")


def priors(events, state=None, probability=.05):
    result = {}
    for bank in (events.native, events.unigram):
        result.update({(bank.bank, row): probability for row in bank.row_ids.tolist()})
    if state is not None:
        for name in ("native", "unigram"):
            result.update({(name, row): probability for row in getattr(state, name).rows.row_ids.tolist()})
    return result


def write(writer, feature_model, state, tokens, *, owners=None, write_mask=None):
    token_ids, obs = observation(tokens, owners, write_mask)
    hidden = torch.randn(*token_ids.shape, 4, requires_grad=True)
    features = feature_model(hidden, obs.write_mask)
    events = writer(features, obs, token_ids, state.memory, owner_ids=obs.owner_ids)
    return events, hidden, features, obs


def test_source_features_detach_backbone_but_train_pool_and_use_only_declared_context():
    features = SourceContextFeatures(input_dim=2, right_window=2)
    hidden = torch.tensor([[[1., 2.], [100., 200.], [3., 8.], [float("nan"), 0.]]], requires_grad=True)
    mask = torch.tensor([[True, False, True, False]])
    result = features(hidden, mask)
    torch.testing.assert_close(result.values[0, 0], torch.tensor([1., 2., 3., 8., 2., 5.]))
    assert not result.values[0, 1].any() and not result.values[0, 3].any()
    result.values.square().sum().backward()
    assert hidden.grad is None
    assert features.pool_score.weight.grad is not None and bool(features.pool_score.weight.grad.count_nonzero())
    empty = features(torch.full((1, 3, 2), float("nan")), torch.zeros(1, 3, dtype=torch.bool))
    assert not empty.values.any() and torch.isfinite(empty.values).all()


def test_writer_factorized_native_projection_and_gradients_match_dense_oracle():
    torch.manual_seed(5)
    feature_model, writer = model()
    reference = copy.deepcopy(writer)
    tokens, obs = observation([[0, 1, 0], [2, 3, -1]])
    x = torch.randn(2, 3, 12, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    memory = Qwen38TrainingMemory.empty()
    actual = writer(WriterFeatures(x, obs.valid_mask), obs, tokens, memory, owner_ids=obs.owner_ids)
    b, t, h = obs.write_mask[..., None].expand(2, 3, 16).nonzero().unbind(1)
    dense = torch.cat((other[b, t], reference.head_embedding(h)), -1)
    expected_target = reference.native.target(dense)
    base = obs.base_rows[b, t, h]
    expected_score = reference.native.score(torch.cat((dense, base, expected_target - base,
                                                       base.new_zeros(len(b), 1)), -1)).squeeze(-1)
    torch.testing.assert_close(actual.native.targets, expected_target, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(actual.native.scores, expected_score, rtol=2e-5, atol=2e-7)
    (actual.native.targets.square().mean() + actual.native.scores.square().sum()).backward()
    (expected_target.square().mean() + expected_score.square().sum()).backward()
    torch.testing.assert_close(x.grad, other.grad, rtol=2e-4, atol=2e-7)
    for name, p in writer.named_parameters():
        if name.startswith("unigram"):
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, dict(reference.named_parameters())[name].grad,
                                       rtol=2e-4, atol=2e-7)


@pytest.mark.parametrize("separate", [False, True])
def test_complete_writer_to_two_bank_ema_masks_and_queries_preserves_owner_isolation(separate):
    torch.manual_seed(3)
    feature_model, writer = model()
    old = OnlineMemory.empty(policy(separate=separate))
    events, hidden, _, obs = write(writer, feature_model, old, [[0, 1, 0], [2, 0, 2]], owners=[10, 50])
    result = old.apply_block(events, block_indices={10: 0, 50: 0},
        prior_probabilities=priors(events), prior_contract_sha256=SHA)
    state = result.state
    assert not len(old.native.rows) and not old.controllers
    assert set(state.native.rows.owner_ids.tolist()) == {10, 50}
    for name in ("native", "unigram"):
        bank, e = getattr(state, name), getattr(events, name)
        assert bool((bank.rows.counts == 1).all())
        for i, (owner, row) in enumerate(zip(bank.rows.owner_ids, bank.rows.row_ids)):
            selected = (e.owner_ids == owner) & (e.row_ids == row)
            target, base = e.targets[selected].mean(0), e.base_rows[selected][0]
            expected = .01 * (target - base) if name == "native" else target
            torch.testing.assert_close(bank.rows.delta[i], expected)
            torch.testing.assert_close(bank.scores[i], e.scores[selected].mean())
    owner = torch.tensor([10, 50, 99])
    row = torch.tensor([0, 0, 0])
    values = state.read_unigram(owner, row)
    assert not values[-1].any()
    assert not torch.equal(values[0], values[1])
    values.square().sum().backward()
    assert hidden.grad is None
    assert writer.unigram.target[-1].weight.grad is not None
    assert feature_model.pool_score.weight.grad is not None
    for (owner, _), controller in state.controllers.items():
        assert controller.ledger.block_count == 1
        assert all(n == 1 for n in controller.ledger.counts.values())


def minimal_events(owners, *, native_rows=None, token_rows=None, value=1., scores=None):
    owners = torch.tensor(owners, dtype=torch.long)
    native_rows = torch.ones(len(owners), dtype=torch.long) if native_rows is None else torch.tensor(native_rows)
    token_rows = torch.zeros(len(owners), dtype=torch.long) if token_rows is None else torch.tensor(token_rows)
    scores = torch.zeros(len(owners), requires_grad=True) if scores is None else scores
    native = BankWriteEvents("native", owners, native_rows,
        torch.full((len(owners), 160), value, requires_grad=True), scores,
        torch.full((len(owners), 160), .5))
    token = BankWriteEvents("unigram", owners, token_rows,
        torch.full((len(owners), 2560), value, requires_grad=True), scores + .3,
        torch.zeros(len(owners), 2560))
    return TwoBankWriteEvents(owners.unique(), native, token)


def test_binding_budget_retains_score_to_q_gradient_and_never_rescales_raw_delta():
    state = OnlineMemory.empty(policy(.5))
    events = minimal_events([0, 0], native_rows=[1, 2], token_rows=[0, 1],
                            scores=torch.tensor([.2, .8], requires_grad=True))
    result = state.apply_block(events, block_indices={0: 0}, prior_probabilities=priors(events, probability=.2),
                               prior_contract_sha256=SHA)
    state = result.state
    application = result.budgets[(0, "shared")]
    assert application.projection.bound and application.projection.q.requires_grad
    assert float(application.projection.weighted_sum.detach()) <= .5
    for bank in (state.native, state.unigram):
        assert bool((bank.masks > 0).all())
    if len(state.native.rows):
        torch.testing.assert_close(state.native.rows.delta, torch.full_like(state.native.rows.delta, .005))
    if len(state.unigram.rows):
        torch.testing.assert_close(state.unigram.rows.delta, torch.ones_like(state.unigram.rows.delta))
    # A loss over both returned masks makes cross-row q derivatives observable.
    (application.mask * torch.tensor([.1, .4, -.3, .7])).sum().backward()
    assert events.native.scores.grad is not None and bool(events.native.scores.grad.count_nonzero())


@pytest.mark.parametrize("separate", [False, True])
def test_zero_budget_prunes_every_bank_but_counts_survive_rebirth(separate):
    state = OnlineMemory.empty(policy(0., separate=separate))
    for index in range(3):
        events = minimal_events([7])
        result = state.apply_block(events, block_indices={7: index}, prior_probabilities=priors(events),
                                   prior_contract_sha256=SHA)
        state = result.state
        assert not len(state.native.rows) and not len(state.unigram.rows)
        for controller in state.controllers.values():
            assert controller.ledger.block_count == index + 1
            assert set(controller.ledger.counts.values()) == {index + 1}
    assert state.read_unigram(torch.tensor([7]), torch.tensor([0])).count_nonzero() == 0
    base = torch.ones(1, 160)
    torch.testing.assert_close(state.read_native(torch.tensor([7]), torch.tensor([1]), base), base)


def test_untouched_owner_preserves_rows_scores_masks_and_its_independent_clock():
    state = OnlineMemory.empty(policy(.13))
    both = minimal_events([7, 90], value=2.)
    state = state.apply_block(both, block_indices={7: 0, 90: 0},
        prior_probabilities=priors(both), prior_contract_sha256=SHA).state
    previous = state
    first = minimal_events([7], value=4.)
    state = state.apply_block(first, block_indices={7: 1},
        prior_probabilities=priors(first, state), prior_contract_sha256=SHA).state
    assert state.controllers[(90, "shared")] is previous.controllers[(90, "shared")]
    assert state.controllers[(90, "shared")].ledger.block_count == 1
    assert state.controllers[(7, "shared")].ledger.block_count == 2
    for name in ("native", "unigram"):
        before, after = getattr(previous, name), getattr(state, name)
        old_mask, new_mask = before.rows.owner_ids == 90, after.rows.owner_ids == 90
        for a, b in ((before.rows.delta, after.rows.delta), (before.scores, after.scores), (before.masks, after.masks)):
            torch.testing.assert_close(a[old_mask], b[new_mask], rtol=0, atol=0)


def test_empty_write_advances_clock_and_rebudgets_complete_existing_population():
    state = OnlineMemory.empty(policy(.03))
    first = minimal_events([0])
    state = state.apply_block(first, block_indices={0: 0}, prior_probabilities=priors(first),
                              prior_contract_sha256=SHA).state
    def empty(bank, width):
        return BankWriteEvents(bank, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
            torch.empty(0, width), torch.empty(0), torch.empty(0, width))
    events = TwoBankWriteEvents(torch.tensor([0]), empty("native", 160), empty("unigram", 2560))
    result = state.apply_block(events, block_indices={0: 1}, prior_probabilities=priors(events, state),
                               prior_contract_sha256=SHA)
    assert result.state.controllers[(0, "shared")].ledger.block_count == 2
    assert set(result.state.controllers[(0, "shared")].ledger.counts.values()) == {1}
    assert len(result.budgets[(0, "shared")].addresses) == len(state.native.rows) + len(state.unigram.rows)


@pytest.mark.parametrize("native_mode", ["complete_target", "residual_target"])
def test_explicit_target_cap_placement_and_first_native_ema(native_mode):
    torch.manual_seed(9)
    features, writer = model(native_mode, "complete_target")
    state = OnlineMemory.empty(policy())
    tokens, obs = observation([[0, 1]])
    encoded = features(torch.randn(1, 2, 4), obs.valid_mask)
    events = writer(encoded, obs, tokens, state.memory, owner_ids=obs.owner_ids,
        native_caps=torch.full((32,), .2), unigram_caps=torch.full((2,), .3))
    offset = events.native.targets if native_mode == "complete_target" else events.native.targets - events.native.base_rows
    assert bool((offset.norm(dim=-1) <= .200001).all())
    assert bool((events.unigram.targets.norm(dim=-1) <= .300001).all())
    actual = state.apply_block(events, block_indices={0: 0}, prior_probabilities=priors(events),
                               prior_contract_sha256=SHA).state
    # Native update always consumes complete targets, including residual-capped parameterization.
    for i, row in enumerate(actual.native.rows.row_ids):
        selected = events.native.row_ids == row
        expected = .01 * (events.native.targets[selected].mean(0) - events.native.base_rows[selected][0])
        torch.testing.assert_close(actual.native.rows.delta[i], expected, atol=2e-9, rtol=2e-5)


def test_score_has_no_direct_old_state_gradient_but_keeps_target_path():
    features, writer = model()
    tokens, obs = observation([[0]])
    memory = Qwen38TrainingMemory.empty()
    owners, rows = torch.zeros(16, dtype=torch.long), obs.physical_rows.flatten()
    earlier = torch.randn(16, 160, requires_grad=True)
    memory = memory.write_native(owners, rows, earlier, obs.base_rows.reshape(-1, 160))
    events = writer(features(torch.randn(1, 1, 4), obs.valid_mask), obs, tokens, memory,
                    owner_ids=obs.owner_ids)
    events.native.targets.retain_grad()
    events.native.scores.sum().backward()
    assert earlier.grad is None
    assert events.native.targets.grad is not None and bool(events.native.targets.grad.count_nonzero())


def test_owner_swap_and_extraneous_read_positions_are_rejected():
    features, writer = model()
    tokens, obs = observation([[0], [1]], owners=[10, 20])
    x = features(torch.randn(2, 1, 4), obs.valid_mask)
    with pytest.raises(ValueError, match="bound owner order"):
        writer(x, obs, tokens, Qwen38TrainingMemory.empty(), owner_ids=obs.owner_ids.flip(0))
    with pytest.raises(ValueError, match="source context"):
        writer(WriterFeatures(x.values, torch.zeros_like(x.context_mask)), obs, tokens,
            Qwen38TrainingMemory.empty(), owner_ids=obs.owner_ids)


@pytest.mark.parametrize("bad", ["clock", "owners", "hash", "prior"])
def test_failed_write_is_transactional(bad):
    state = OnlineMemory.empty(policy())
    events = minimal_events([0])
    kwargs = dict(block_indices={0: 0}, prior_probabilities=priors(events), prior_contract_sha256=SHA)
    if bad == "clock": kwargs["block_indices"] = {0: 1}
    if bad == "owners": kwargs["block_indices"] = {1: 0}
    if bad == "hash": kwargs["prior_contract_sha256"] = "b" * 64
    if bad == "prior": kwargs["prior_probabilities"] = {}
    with pytest.raises(ValueError):
        state.apply_block(events, **kwargs)
    assert not state.controllers and not len(state.native.rows) and not len(state.unigram.rows)


def test_budget_partition_must_be_explicit_and_cover_each_bank_once():
    with pytest.raises(ValueError, match="partition"):
        OnlinePolicy(SHA, (BudgetPopulation("missing", ("native",), 1.),))
    with pytest.raises(ValueError, match="partition"):
        OnlinePolicy(SHA, (BudgetPopulation("a", ("native", "unigram"), 1.),
                           BudgetPopulation("b", ("native",), 1.)))
    with pytest.raises(ValueError, match="cap_mode"):
        config("implicit")


def test_writer_storage_is_fp32_even_when_process_default_is_fp64():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        features, writer = model()
        assert all(p.dtype == torch.float32 for module in (features, writer) for p in module.parameters())
    finally:
        torch.set_default_dtype(previous)


def test_reader_view_requires_all_differentiable_fields_without_replacing_write_history():
    state = OnlineMemory.empty(policy())
    events = minimal_events([0])
    state = state.apply_block(events, block_indices={0: 0}, prior_probabilities=priors(events),
                               prior_contract_sha256=SHA).state
    payload = {name: tensor.detach().clone().requires_grad_(tensor.requires_grad)
               for name, tensor in state.reader_payload().items()}
    view = state.reader_view(payload)
    assert view.native_rows.delta is payload["native_delta"]
    assert view.unigram_masks is payload["unigram_mask"]
    assert state.native.rows.delta is not view.native_rows.delta
    assert not hasattr(view, "apply_block")
    del payload["native_mask"]
    with pytest.raises(ValueError, match="both differentiable masks"):
        state.reader_view(payload)
