"""Explicit post-EMA hard state caps, independent of writer target caps."""
from dataclasses import FrozenInstanceError, asdict

import pytest
import torch

from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy, ScoredBank
from looped_delta_ngram.train.qwen38.state import (
    ActiveRowBank, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA, StateCapConfig, StateCapPolicy,
)
from looped_delta_ngram.train.qwen38.writer import BankWriteEvents, TwoBankWriteEvents
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState, V75ReadoutGate


SHA = "a" * 64


@pytest.mark.parametrize("bank", ["native", "unigram"])
def test_occurrence_routing_cannot_bypass_enabled_state_cap(bank):
    native = bank == "native"
    state = RetrievalState.empty(bank, 2)
    owners, rows = torch.tensor([0, 0]), torch.tensor([1, 1])
    bases = torch.tensor([[3., 4.], [3., 4.]])
    cap = StateCapConfig("native_relative", .1) if native else StateCapConfig("absolute", .5)
    target = torch.tensor([[300., 400.], [306., 408.]], requires_grad=True)
    for block in range(2):
        state = state.write_block(owners, rows, target, torch.ones(2, 64),
            block_indices={0: block}, mode=COMPLETE_ROW_EMA if native else ZERO_BASE_BIAS_CORRECTED_EMA,
            alpha=.99, base_rows=bases if native else None, state_cap=cap)
    assert bool((state.occurrence_values.double().norm(dim=-1) <= .5).all())
    candidates = state.candidates(owners[:1], rows[:1], torch.zeros(1, 2), mask=torch.ones(1))
    gate = V75ReadoutGate(2, hidden_size=2)
    with torch.no_grad():
        gate.bias_mixed.fill_(-10.)
        gate.bias_occurrence.fill_(10.)
    read, details = gate(candidates.values, candidates.codes, torch.ones(1, 2),
                        candidates.hits, candidates.available, return_details=True)
    assert details["selected"].item() in (1, 2)
    assert read.double().norm() <= .5
    read[:, 0].sum().backward()
    assert torch.isfinite(target.grad).all() and target.grad.abs().sum() > 0


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def update(target, base, cap, *, mode=COMPLETE_ROW_EMA, alpha=.99, bank=None, rows=None):
    bank = ActiveRowBank.empty(target.shape[1]) if bank is None else bank
    owner = torch.zeros(len(target), dtype=torch.long)
    rows = torch.ones(len(target), dtype=torch.long) if rows is None else rows
    return bank.upsert_block(owner, rows, target, base, mode=mode, alpha=alpha, state_cap=cap)


def test_native_hard_state_cap_is_after_first_point_zero_one_update_and_preserves_direction():
    base = torch.tensor([[3., 4.]], requires_grad=True)
    target = torch.tensor([[303., 404.]], requires_grad=True)
    state = update(target, base, StateCapConfig("native_relative", .1))
    # Uncapped first delta is [3,4]; projecting the state gives radius .5.
    # Capping the target residual at .5 instead would give only .005 here.
    torch.testing.assert_close(state.delta, torch.tensor([[.3, .4]]), rtol=2e-7, atol=5e-8)
    radius = .1 * torch.linalg.vector_norm(base.detach().double())
    assert torch.linalg.vector_norm(state.delta.double()) <= radius
    assert torch.linalg.vector_norm(state.delta.double()) > .499999
    assert state.counts.tolist() == [1] and torch.equal(state.base_rows, base.detach())
    state.delta[:, 0].sum().backward()
    assert base.grad is None and torch.isfinite(target.grad).all()


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_binding_clip_has_tangential_gradient_not_detached_scale(mode):
    if mode == COMPLETE_ROW_EMA:
        base, target, cap, ema_weight = torch.tensor([[3., 4.]]), torch.tensor([[303., 404.]]), StateCapConfig("native_relative", .4), .01
    else:
        base, target, cap, ema_weight = torch.zeros(1, 2), torch.tensor([[3., 4.]]), StateCapConfig("absolute", 2.), 1.
    target.requires_grad_()
    state = update(target, base, cap, mode=mode)
    state.delta[0, 0].backward()
    # D(radial projection) = radius/norm * (I - uu^T), followed by EMA.
    expected = ema_weight * .4 * torch.tensor([[.64, -.48]])
    torch.testing.assert_close(target.grad, expected, rtol=3e-6, atol=1e-9)
    assert abs(float((target.grad * torch.tensor([[3., 4.]])).sum())) < 1e-7
    assert torch.count_nonzero(target.grad) == 2


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_colliding_events_are_averaged_then_ema_then_clipped_once(mode):
    base = torch.tensor([[1., 0.], [1., 0.]]) if mode == COMPLETE_ROW_EMA else torch.zeros(2, 2)
    target = (base + torch.tensor([[200., 0.], [0., 0.]]) if mode == COMPLETE_ROW_EMA
              else torch.tensor([[2., 0.], [0., 0.]]))
    cap = StateCapConfig("native_relative" if mode == COMPLETE_ROW_EMA else "absolute", .75)
    state = update(target, base, cap, mode=mode)
    assert state.counts.tolist() == [1]
    torch.testing.assert_close(state.delta, torch.tensor([[.75, 0.]]), rtol=0, atol=0)
    # A per-event projection before averaging would incorrectly return .375.
    assert state.delta[0, 0] != .375


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_below_cap_and_boundary_fixed_points_do_not_shrink_over_one_hundred_writes(mode):
    base = torch.tensor([[1., 0.]]) if mode == COMPLETE_ROW_EMA else torch.zeros(1, 2)
    cap = StateCapConfig("native_relative" if mode == COMPLETE_ROW_EMA else "absolute", .75)
    for initial in (.25, .75):
        first_target = base + torch.tensor([[100 * initial, 0.]]) if mode == COMPLETE_ROW_EMA else torch.tensor([[initial, 0.]])
        state = update(first_target, base, cap, mode=mode)
        original = state.delta.detach().clone()
        for _ in range(99):
            target = base + original if mode == COMPLETE_ROW_EMA else original
            state = update(target, base, cap, mode=mode, bank=state)
            assert torch.equal(state.delta, original)
        assert state.counts.tolist() == [100]


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_hundred_large_writes_remain_bounded_without_changing_ema_count(mode):
    base = torch.tensor([[1., 0.]]) if mode == COMPLETE_ROW_EMA else torch.zeros(1, 2)
    target = base + torch.tensor([[400., 300.]])
    cap = StateCapConfig("native_relative" if mode == COMPLETE_ROW_EMA else "absolute", .2)
    state = ActiveRowBank.empty(2)
    for count in range(1, 101):
        state = update(target, base, cap, mode=mode, bank=state)
        assert state.counts.tolist() == [count]
        assert torch.linalg.vector_norm(state.delta.double()) <= .2
        assert torch.linalg.vector_norm(state.delta.double()) > .199999
    torch.testing.assert_close(state.delta, torch.tensor([[.16, .12]]), rtol=3e-7, atol=1e-8)


def test_untouched_rows_and_owners_keep_exact_values_and_counts():
    ids, rows = torch.tensor([0, 1]), torch.tensor([1, 1])
    cap = StateCapConfig("native_relative", .5)
    base = torch.tensor([[1., 0.], [2., 0.]])
    state = ActiveRowBank.empty(2).upsert_block(ids, rows, base + torch.tensor([[0., 10.], [0., 20.]]),
        base, mode=COMPLETE_ROW_EMA, state_cap=cap)
    previous = state
    state = state.upsert_block(ids[:1], rows[:1], torch.tensor([[1001., 2000.]]),
        base[:1], mode=COMPLETE_ROW_EMA, state_cap=cap)
    assert torch.equal(state.delta[1], previous.delta[1])
    assert torch.equal(state.base_rows, previous.base_rows) and state.counts.tolist() == [2, 1]
    assert torch.equal(previous.counts, torch.tensor([1, 1]))


@pytest.mark.parametrize("target_value", [0., 10.])
def test_zero_native_base_or_explicit_zero_radius_gives_zero_finite_gradient(target_value):
    for mode, cap in ((COMPLETE_ROW_EMA, StateCapConfig("native_relative", 1.)),
                      (ZERO_BASE_BIAS_CORRECTED_EMA, StateCapConfig("absolute", 0.))):
        target = torch.full((1, 2), target_value, requires_grad=True)
        state = update(target, torch.zeros_like(target), cap, mode=mode)
        assert not state.delta.any() and state.counts.tolist() == [1]
        state.delta.sum().backward()
        assert torch.equal(target.grad, torch.zeros_like(target))


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_large_finite_collisions_and_norms_do_not_overflow_projection_or_gradient(mode):
    target = torch.full((2, 2), 3e38, requires_grad=True)
    base = torch.full((2, 2), -3e38) if mode == COMPLETE_ROW_EMA else torch.zeros(2, 2)
    cap = StateCapConfig("native_relative", 1e-4) if mode == COMPLETE_ROW_EMA else StateCapConfig("absolute", 10.)
    state = update(target, base, cap, mode=mode)
    radius = 1e-4 * torch.linalg.vector_norm(base[0].double()) if mode == COMPLETE_ROW_EMA else torch.tensor(10.)
    assert torch.isfinite(state.delta).all() and torch.linalg.vector_norm(state.delta.double()) <= radius
    state.delta[0, 0].backward()
    assert torch.isfinite(target.grad).all()
    assert state.counts.tolist() == [1]


@pytest.mark.parametrize("limit", [1e-45, 1e-40, 1e-20, .1, 1e20])
def test_fp32_rounding_cannot_cross_the_hard_sphere(limit):
    target = torch.tensor([[3e30, -4e30, 5e30]], requires_grad=True)
    state = update(target, torch.zeros_like(target), StateCapConfig("absolute", limit),
                   mode=ZERO_BASE_BIAS_CORRECTED_EMA)
    assert torch.linalg.vector_norm(state.delta.double()) <= limit
    state.delta.sum().backward()
    assert torch.isfinite(target.grad).all()


def test_huge_relative_factor_is_inactive_without_nan_backward():
    base = torch.tensor([[3e38, 0.]])
    target = torch.tensor([[3e38, 1.]], requires_grad=True)
    state = update(target, base, StateCapConfig("native_relative", 1e308))
    torch.testing.assert_close(state.delta, torch.tensor([[0., .01]]))
    state.delta.sum().backward()
    torch.testing.assert_close(target.grad, torch.full_like(target, .01))


def test_unrepresentable_fp32_result_fails_instead_of_silently_saturating():
    with pytest.raises(ValueError, match="finite FP32"):
        update(torch.tensor([[3e38]]), torch.tensor([[-3e38]]),
               StateCapConfig("native_relative", 3.), alpha=0.)


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_default_none_matches_original_formula_values_and_gradients_exactly(mode):
    base = torch.tensor([[.3, -.2], [.3, -.2]]) if mode == COMPLETE_ROW_EMA else torch.zeros(2, 2)
    targets = torch.tensor([[.2, .7], [-.6, .5]], requires_grad=True)
    alternative = targets.detach().clone().requires_grad_()
    first = update(targets, base, None, mode=mode)
    second = update(alternative, base, StateCapConfig(), mode=mode)
    assert torch.equal(first.delta, second.delta)
    means = targets.mean(0, keepdim=True)
    expected = .01 * (means - base[:1]) if mode == COMPLETE_ROW_EMA else means
    torch.testing.assert_close(first.delta, expected, rtol=0, atol=0)
    first.delta.square().sum().backward(); second.delta.square().sum().backward()
    assert torch.equal(targets.grad, alternative.grad)


def caps():
    return StateCapPolicy(native=StateCapConfig("native_relative", .25),
                          unigram=StateCapConfig("absolute", 1.))


def test_memory_keeps_independent_native_relative_and_unigram_absolute_policies():
    settings = caps()
    state = Qwen38TrainingMemory.empty(state_caps=settings)
    owners, rows = torch.tensor([0]), torch.tensor([1])
    base = torch.zeros(1, 160); base[:, 0] = 2.
    native_target = base.clone(); native_target[:, :2] += torch.tensor([300., 400.])
    unigram_target = torch.zeros(1, 2560); unigram_target[:, :2] = torch.tensor([3., 4.])
    state = state.write_native(owners, rows, native_target, base).write_unigram(owners, rows, unigram_target)
    assert state.state_caps is settings
    assert torch.linalg.vector_norm(state.native.delta.double()) <= .5
    assert torch.linalg.vector_norm(state.unigram.delta.double()) <= 1.
    assert state.unigram.delta.abs().sum() > 0 and not state.unigram.base_rows.any()
    # Target limits can be applied independently upstream: an already bounded
    # target remains a valid input and the state cap does not redefine it.
    bounded_target = .1 * unigram_target
    small = Qwen38TrainingMemory.empty(state_caps=settings).write_unigram(owners, rows, bounded_target)
    assert torch.equal(small.unigram.delta, bounded_target)
    native_only = Qwen38TrainingMemory.empty(state_caps=StateCapPolicy(native=settings.native))
    native_only = native_only.write_unigram(owners, rows, unigram_target)
    assert torch.equal(native_only.unigram.delta, unigram_target)


def online_policy(budget=100.):
    return OnlinePolicy(SHA, (BudgetPopulation("shared", ("native", "unigram"), budget),), state_caps=caps())


def events():
    owners, rows = torch.tensor([0, 0]), torch.tensor([1, 2])
    scores = torch.tensor([.2, .8], requires_grad=True)
    base = torch.zeros(2, 160); base[:, 0] = 2.
    target = base.clone(); target[:, :2] += torch.tensor([300., 400.])
    token = torch.zeros(2, 2560); token[:, :2] = torch.tensor([3., 4.])
    return TwoBankWriteEvents(torch.tensor([0]),
        BankWriteEvents("native", owners, rows, target.requires_grad_(), scores, base),
        BankWriteEvents("unigram", owners, rows, token.requires_grad_(), scores + .3, torch.zeros_like(token)))


def apply(state, batch, index):
    return state.apply_block(batch, block_indices={0: index},
        prior_probabilities={(bank, row): .2 for bank in ("native", "unigram") for row in (1, 2)},
        prior_contract_sha256=SHA)


def test_online_state_caps_precede_masks_and_preserve_target_and_score_gradients():
    batch = events()
    result = apply(OnlineMemory.empty(online_policy(.5)), batch, 0)
    state = result.state
    assert state.policy.state_caps == caps() and state.memory.state_caps == caps()
    assert result.budgets[(0, "shared")].projection.bound
    for name, radius in (("native", .5), ("unigram", 1.)):
        bank = getattr(state, name)
        norms = torch.linalg.vector_norm(bank.rows.delta.double(), dim=1)
        assert bool((norms <= radius).all()) and bool((norms > radius * .99999).all())
        assert bool(((bank.masks > 0) & (bank.masks < 1)).any())
    owners, rows = torch.tensor([0, 0]), torch.tensor([1, 2])
    native = state.read_native(owners, rows, batch.native.base_rows)
    token = state.read_unigram(owners, rows)
    loss = ((native[:, 0] - native[:, 1]) * torch.tensor([1., 2.])).sum()
    loss = loss + ((token[:, 0] - token[:, 1]) * torch.tensor([3., 1.])).sum()
    loss.backward()
    for gradient in (batch.native.targets.grad, batch.unigram.targets.grad, batch.native.scores.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert asdict(state.policy)["state_caps"] == {
        "native": {"mode": "native_relative", "limit": .25},
        "unigram": {"mode": "absolute", "limit": 1.}}


def test_caps_apply_before_zero_mask_pruning_and_rebirth_resets_ema_not_exposure(monkeypatch):
    captured = []
    original = ScoredBank.prune

    def inspect(self, keep):
        captured.append((self.rows.width, self.rows.delta.detach().clone(), self.rows.counts.clone()))
        return original(self, keep)

    monkeypatch.setattr(ScoredBank, "prune", inspect)
    state = OnlineMemory.empty(online_policy(0.))
    for index in range(3):
        state = apply(state, events(), index).state
        assert not len(state.native.rows) and not len(state.unigram.rows)
        assert state.controllers[(0, "shared")].ledger.block_count == index + 1
        assert set(state.controllers[(0, "shared")].ledger.counts.values()) == {index + 1}
    assert len(captured) == 6
    for width, delta, count in captured:
        assert bool((torch.linalg.vector_norm(delta.double(), dim=1) <= (.5 if width == 160 else 1.)).all())
        assert count.tolist() == [1, 1]


@pytest.mark.parametrize("factory", [
    lambda: StateCapConfig("soft", 1), lambda: StateCapConfig("none", 1),
    lambda: StateCapConfig("absolute"), lambda: StateCapConfig("absolute", True),
    lambda: StateCapConfig("absolute", -1), lambda: StateCapConfig("absolute", float("nan")),
    lambda: StateCapConfig("native_relative", float("inf")),
    lambda: StateCapPolicy(native=StateCapConfig("absolute", 1)),
    lambda: StateCapPolicy(unigram=StateCapConfig("native_relative", 1)),
    lambda: StateCapPolicy(native=None), lambda: OnlinePolicy(SHA, (BudgetPopulation("all", ("native", "unigram"), 1),), state_caps={}),
])
def test_cap_policy_is_explicit_finite_and_bank_specific(factory):
    with pytest.raises(ValueError):
        factory()


def test_cap_policy_is_immutable_and_relative_cap_cannot_silently_zero_unigram():
    settings = caps()
    with pytest.raises(FrozenInstanceError):
        settings.native.limit = .1
    with pytest.raises(ValueError, match="zero-base"):
        update(torch.ones(1, 2), torch.zeros(1, 2), StateCapConfig("native_relative", 1),
               mode=ZERO_BASE_BIAS_CORRECTED_EMA)
